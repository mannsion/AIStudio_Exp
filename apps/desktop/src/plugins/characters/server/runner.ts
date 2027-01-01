import { uuidv7 } from '~/lib/ids'
import { cleanStorePath } from '~/server/storage/file-store'
import type { StageContext, StageExecutor, StepHandle } from '../contracts/runner'
import {
  STAGE_LABELS, STAGES, UPSTREAM,
  type Character, type CharactersChanged, type Json, type LiveState, type Run, type RunFile, type RunStatus, type StageId, type Step,
} from '../contracts/types'
import { blockedBy, findRun, interrupted } from '../domain/character'
import { mediaType } from '../domain/files'
import { checkParams } from '../domain/params'
// the generation stages' settings register themselves with domain/params before any run is checked
import './gen/params'
import { CharacterMissingError, type CharactersStore } from './store'

/**
 * The work queues of Characters: one per character, one run at a time and the rest waiting in order; characters run side by side.
 * A run is a stage's executor (contracts/runner.ts) working through a `StageContext`: the runner records the run (queued, running,
 * done, failed or cancelled), its steps as they start, move and end, its files as they are written, its measurements and checks,
 * and tells open pages the live state (`characters.live`, at most ten times a second, the last state always) and record changes
 * (`characters.changed`). `through` queues every stage from `stage` to it, each in order; a run that fails (an exception, a
 * service down) cancels the runs behind it that read it (directly or through those between), saying why, and the rest go on; a cancelled run
 * ends the whole chain. Checks are measurements: a run whose checks missed ends done and the chain goes on. A run that succeeds, alone or
 * in a chain, becomes its stage's picked run, so what runs next reads it; the earlier runs stay and can be picked back, and a run
 * that fails or is cancelled never moves the pick. The stages below that read the old pick show as out of date (`isStale`); nothing
 * is deleted or run again by itself.
 * Cancelling aborts the run's signal (the stage cancels its Conductor job on it). After a restart, a run the record says is working
 * or waiting is marked failed the first time the character is read; nothing is retried by itself. Nothing here times out.
 */

export const RESTART_ERROR = 'Interrupted by a restart'
const LOG_LINES = 200
const LIVE_MS = 100

type Item = { run: Run; chain: string | null; executor?: StageExecutor }
type Active = { item: Item; run: Run; controller: AbortController }

type Queue = {
  key: string
  workspaceId: string
  store: CharactersStore
  characterId: string
  items: Item[]
  active: Active | null
  pumping: Promise<void> | null
  preview: LiveState['preview']
  previewSeq: number
  liveTimer: ReturnType<typeof setTimeout> | null
  liveAt: number
  waiters: (() => void)[]
}

export type Workspace = { workspaceId: string; store: CharactersStore }

export type RunnerDeps = {
  executor: (stage: StageId) => Promise<StageExecutor>
  publishLive: (workspaceId: string, state: LiveState) => void
  publishChanged: (workspaceId: string, change: CharactersChanged) => void
  now?: () => number
  newId?: () => string
  liveMs?: number
}

export type Runner = ReturnType<typeof createRunner>

const isAbort = (error: unknown) => (error as { name?: string })?.name === 'AbortError'
const messageOf = (error: unknown) => ((error instanceof Error ? error.message : String(error)).trim().slice(0, 2000)) || 'The run failed without saying why.'
const clone = <T>(value: T): T => structuredClone(value)

const withRun = (character: Character, run: Run): Character => {
  const state = character.stages[run.stage]
  if (!state.runs.some((item) => item.id === run.id)) return character
  return { ...character, stages: { ...character.stages, [run.stage]: { ...state, runs: state.runs.map((item) => item.id === run.id ? run : item) } } }
}

export function fileRoute(characterId: string, stage: StageId, runId: string, path: string) {
  return `/api/characters/${encodeURIComponent(characterId)}/files/${stage}/${encodeURIComponent(runId)}/${path.split('/').map(encodeURIComponent).join('/')}`
}

export function createRunner(deps: RunnerDeps, queues: Map<string, Queue> = new Map(), recovered: Set<string> = new Set()) {
  const now = () => (deps.now ?? Date.now)()
  const newId = () => (deps.newId ?? uuidv7)()
  const liveMs = deps.liveMs ?? LIVE_MS

  const keyOf = (storeKey: string, characterId: string) => `${storeKey}\n${characterId}`

  function queueOf(workspace: Workspace, characterId: string): Queue {
    const key = keyOf(workspace.store.key, characterId)
    let queue = queues.get(key)
    if (!queue) {
      queue = {
        key, workspaceId: workspace.workspaceId, store: workspace.store, characterId, items: [], active: null, pumping: null,
        preview: null, previewSeq: 0, liveTimer: null, liveAt: 0, waiters: [],
      }
      queues.set(key, queue)
    }
    return queue
  }

  function liveOf(queue: Queue | undefined, characterId: string): LiveState {
    if (!queue) return { characterId, run: null, queued: [], preview: null }
    return {
      characterId,
      run: queue.active ? clone(queue.active.run) : null,
      queued: queue.items.map((item) => ({ runId: item.run.id, stage: item.run.stage })),
      preview: queue.active ? queue.preview : null,
    }
  }

  /** Tells open pages the live state: at once when the last was long enough ago, else once the interval has passed (with the state then). */
  function announce(queue: Queue) {
    if (queue.liveTimer) return
    const wait = Math.max(0, queue.liveAt + liveMs - now())
    queue.liveTimer = setTimeout(() => {
      queue.liveTimer = null
      queue.liveAt = now()
      try { deps.publishLive(queue.workspaceId, liveOf(queue, queue.characterId)) } catch { /* the hub is fire and forget */ }
    }, wait)
  }

  const changed = (workspaceId: string, characterId: string, removed = false) => {
    try { deps.publishChanged(workspaceId, { characterId, removed }) } catch { /* fire and forget */ }
  }

  function idle(queue: Queue) {
    if (queue.active || queue.items.length || queue.pumping) return
    for (const resolve of queue.waiters.splice(0)) resolve()
  }

  /** Marks queued runs cancelled in the record, saying why. */
  async function dropQueued(queue: Queue, items: Item[], reason: string) {
    if (!items.length) return
    const at = now()
    const ids = new Set(items.map((item) => item.run.id))
    await queue.store.update(queue.characterId, (character) => {
      let next = character
      for (const item of items) {
        const run = findRun(next, item.run.stage, item.run.id)
        if (run && run.status === 'queued') next = withRun(next, { ...run, status: 'cancelled', endedAt: at, error: reason })
      }
      return next
    }).catch(() => {})
    void queue.store.journal(queue.characterId, { by: 'system', action: 'run.dropped', target: [...ids].join(','), result: reason }).catch(() => {})
    changed(queue.workspaceId, queue.characterId)
  }

  async function execute(queue: Queue, item: Item) {
    const { store, characterId } = queue
    const character = await store.read(characterId).catch(() => null)
    const recorded = character && findRun(character, item.run.stage, item.run.id)
    if (!character || !recorded || recorded.status !== 'queued') return
    const stage = item.run.stage
    const from: Run['from'] = {}
    for (const above of UPSTREAM[stage]) {
      const picked = character.stages[above].picked
      if (picked) from[above] = picked
    }
    const controller = new AbortController()
    const run: Run = { ...clone(recorded), status: 'running', startedAt: now(), from }
    const active: Active = { item, run, controller }
    queue.active = active
    queue.preview = null

    // the record follows the run: every write takes the run as it is when the write happens, so the last one is the newest
    let saving: Promise<unknown> = Promise.resolve()
    const persist = () => {
      saving = store.update(characterId, (current) => withRun(current, clone(active.run))).catch((error) => {
        if (error instanceof CharacterMissingError) controller.abort()
      })
      return saving
    }
    await persist()
    changed(queue.workspaceId, characterId)
    announce(queue)
    void store.journal(characterId, { by: run.by === 'bit' ? 'agent' : 'user', action: 'run.started', target: run.id, args: { stage } }).catch(() => {})

    const touch = () => announce(queue)
    const steps: Step[] = run.steps
    const context: StageContext = {
      character,
      run: active.run,
      params: run.params,
      workspaceId: queue.workspaceId,
      by: run.by,
      signal: controller.signal,
      upstream(above) {
        if (!UPSTREAM[stage].includes(above)) throw new Error(`The ${STAGE_LABELS[stage]} stage does not read the ${STAGE_LABELS[above]} stage.`)
        const picked = character.stages[above].runs.find((item) => item.id === character.stages[above].picked)
        if (!picked) throw new Error(`The ${STAGE_LABELS[above]} stage has no picked run. Run it first.`)
        return {
          run: picked,
          async read(path) {
            const bytes = await store.readRunFile(characterId, above, picked.id, path)
            if (!bytes) throw new Error(`The picked ${STAGE_LABELS[above]} run's file ${path} is missing.`)
            return bytes
          },
          file(role) {
            const found = picked.files.findLast((file) => file.role === role)
            if (!found) throw new Error(`The picked ${STAGE_LABELS[above]} run has no ${role} file.`)
            return found
          },
        }
      },
      madeFrom(above, ...path) {
        let found: Run | undefined = context.upstream(above).run
        for (const earlier of path) {
          const runId: string | undefined = found?.from[earlier]
          found = runId ? character.stages[earlier].runs.find((item) => item.id === runId) : undefined
          if (!found) return null
        }
        const reached = found!, stageOf = path.at(-1)!
        return {
          run: reached,
          async read(file) {
            const bytes = await store.readRunFile(characterId, stageOf, reached.id, file)
            if (!bytes) throw new Error(`The ${STAGE_LABELS[stageOf]} run's file ${file} is missing.`)
            return bytes
          },
        }
      },
      async workspaceFile(path, maxBytes) {
        const bytes = await store.source.read(cleanStorePath(path), maxBytes)
        if (!bytes) throw new Error(`The workspace has no file ${path}.`)
        return bytes
      },
      async write(file, bytes) {
        controller.signal.throwIfAborted()
        await store.writeRunFile(characterId, stage, run.id, file.path, bytes, mediaType(file.path))
        const written: RunFile = { ...file, bytes: bytes.byteLength }
        active.run.files = [...active.run.files.filter((item) => item.path !== file.path), written]
        await persist()
        changed(queue.workspaceId, characterId)
        touch()
        return written
      },
      async writeLive(path, bytes) {
        await store.writeRunFile(characterId, stage, run.id, `live/${path}`, bytes, mediaType(path))
      },
      step(label, lane): StepHandle {
        const step: Step = {
          id: newId(), label, lane, status: 'running', startedAt: now(), endedAt: null, progress: null, note: '', jobId: null, log: [], error: null,
        }
        steps.push(step)
        void persist()
        touch()
        return {
          progress(fraction, note) {
            if (step.status !== 'running') return
            step.progress = fraction === null ? null : Math.max(step.progress ?? 0, Math.min(1, Math.max(0, fraction)))
            if (note !== undefined) step.note = note
            touch()
          },
          log(line) {
            step.log.push(line.slice(0, 1000))
            if (step.log.length > LOG_LINES) step.log.splice(0, step.log.length - LOG_LINES)
            touch()
          },
          job(id) {
            step.jobId = id
            void persist()
            touch()
          },
          preview(file) {
            queue.preview = {
              kind: file.kind, url: fileRoute(characterId, stage, run.id, file.path), label: file.label, layer: file.layer ?? null, seq: ++queue.previewSeq,
            }
            touch()
          },
          done(note) {
            if (step.status !== 'running') return
            step.status = 'done'
            step.endedAt = now()
            if (step.progress !== null) step.progress = 1
            if (note !== undefined) step.note = note
            void persist()
            touch()
          },
        }
      },
    }

    let status: RunStatus = 'done'
    let error: string | null = null
    try {
      const executor = item.executor ?? await deps.executor(stage)
      const result = await executor(context)
      controller.signal.throwIfAborted()
      run.metrics = result.metrics
      run.gates = result.gates
    } catch (caught) {
      if (controller.signal.aborted || isAbort(caught)) { status = 'cancelled'; error = 'Cancelled.' }
      else { status = 'failed'; error = messageOf(caught) }
    }
    const at = now()
    for (const step of steps) {
      if (step.status !== 'running' && step.status !== 'queued') continue
      step.status = status === 'done' ? 'done' : status
      step.endedAt = at
      if (status !== 'done') step.error = error
    }
    run.status = status
    run.endedAt = at
    run.error = error
    await saving
    await store.removeRunPath(characterId, stage, run.id, 'live').catch(() => 0)
    const final = clone(run)
    let movedFrom: string | null | undefined
    await store.update(characterId, (current) => {
      const next = withRun(current, final)
      if (status !== 'done') return next
      const state = next.stages[stage]
      if (state.picked === final.id) return next
      movedFrom = state.picked
      return { ...next, stages: { ...next.stages, [stage]: { ...state, picked: final.id } } }
    }).catch(() => {})
    if (queue.liveTimer) {
      clearTimeout(queue.liveTimer)
      queue.liveTimer = null
      queue.liveAt = now()
      try { deps.publishLive(queue.workspaceId, liveOf(queue, queue.characterId)) } catch { /* the hub is fire and forget */ }
    }
    queue.active = null
    queue.preview = null
    void store.journal(characterId, { by: 'system', action: 'run.ended', target: run.id, args: { stage, status }, result: error }).catch(() => {})
    if (movedFrom !== undefined) {
      void store.journal(characterId, {
        by: 'system', action: 'run.picked', target: final.id,
        args: { stage, from: movedFrom }, result: movedFrom ? `The pick moved to the new run from run ${movedFrom}.` : 'The new run is the first pick.',
      }).catch(() => {})
    }
    changed(queue.workspaceId, characterId)
    if (status !== 'done' && item.chain !== null) {
      // a stop ends the whole chain; a failure only the stages that read the failed one, directly or through those between
      const chained = queue.items.filter((other) => other.chain === item.chain)
      const blocked = blockedBy(stage, chained.map((other) => other.run.stage))
      const behind = status === 'cancelled' ? chained : chained.filter((other) => blocked.has(other.run.stage))
      queue.items = queue.items.filter((other) => !behind.includes(other))
      const why = status === 'cancelled' ? 'was cancelled' : 'failed'
      await dropQueued(queue, behind, `Not run: ${STAGE_LABELS[stage]} ${why}${status === 'failed' && error ? `: ${error}` : '.'}`)
    }
    announce(queue)
  }

  /** The runs this process is working on or holding for the character. */
  function known(storeKey: string, characterId: string): Set<string> {
    const queue = queues.get(keyOf(storeKey, characterId))
    return new Set(queue ? [...queue.active ? [queue.active.run.id] : [], ...queue.items.map((item) => item.run.id)] : [])
  }

  function pump(queue: Queue) {
    if (queue.pumping) return
    queue.pumping = (async () => {
      while (queue.items.length) {
        const item = queue.items.shift()!
        try {
          await execute(queue, item)
        } catch {
          queue.active = null
        }
      }
    })().finally(() => {
      queue.pumping = null
      announce(queue)
      idle(queue)
      if (!queue.items.length && !queue.active) queues.delete(queue.key)
    })
  }

  function stopQueue(queue: Queue): Promise<void> {
    const dropped = queue.items.splice(0)
    const done = dropQueued(queue, dropped, 'Cancelled.')
    queue.active?.controller.abort()
    announce(queue)
    const finished = queue.active || queue.pumping ? new Promise<void>((resolve) => queue.waiters.push(resolve)) : Promise.resolve()
    return Promise.all([done, finished]).then(() => {})
  }

  return {
    /**
     * Queues `stage` (its params checked here) and, with `through`, every stage after it up to `through`, each with its picked run's
     * settings (or the defaults). The runs are recorded as queued at once; their ids come back in order. With `motions` (a chain that
     * ends at the rig), each motion's settings are checked here and its run is queued after the rig, in the order given, as part of
     * the same chain: a stop ends them with the rest, and they are not run when the rig, or a stage it reads, failed.
     */
    async enqueue(workspace: Workspace, characterId: string, stage: StageId, options: {
      params?: Record<string, Json>; through?: StageId; by?: Run['by']; executor?: StageExecutor; motions?: Record<string, Json>[]
    } = {}): Promise<{ runIds: string[] }> {
      const first = STAGES.indexOf(stage)
      const last = options.through ? STAGES.indexOf(options.through) : first
      if (last < first) throw new Error(`${STAGE_LABELS[options.through!]} comes before ${STAGE_LABELS[stage]}.`)
      if (options.executor && last !== first) throw new Error('A brought-in file is one run.')
      if (last > first && STAGES.slice(first, last + 1).includes('motion')) throw new Error('Motion is made on its own, with words or a video: it is never part of a chain.')
      const motions: Record<string, Json>[] = []
      if (options.motions?.length) {
        if (options.executor || STAGES[last] !== 'rig') throw new Error('Motions are queued after a chain that ends at the rig.')
        options.motions.forEach((motion, index) => {
          const checked = checkParams('motion', motion)
          if (!checked.ok) throw new Error(`Motion ${index + 1}: ${checked.errors.join(' ')}`)
          motions.push(checked.params)
        })
      }
      const character = await workspace.store.get(characterId)
      const by = options.by ?? 'user'
      const at = now()
      const runs: Run[] = []
      for (const one of STAGES.slice(first, last + 1)) {
        let params: Record<string, Json>
        if (options.executor) params = options.params ?? {}
        else if (one === stage) {
          const checked = checkParams(one, options.params ?? {})
          if (!checked.ok) throw new Error(checked.errors.join(' '))
          params = checked.params
        } else {
          const picked = character.stages[one].runs.find((run) => run.id === character.stages[one].picked)
          const checked = checkParams(one, (picked?.params ?? {}) as Record<string, Json>)
          const fallback = checkParams(one, {})
          params = checked.ok ? checked.params : fallback.ok ? fallback.params : {}
        }
        runs.push({
          id: newId(), stage: one, status: 'queued', by, createdAt: at, startedAt: null, endedAt: null, params, from: {},
          steps: [], files: [], metrics: [], gates: [], error: null,
        })
      }
      for (const params of motions) {
        runs.push({
          id: newId(), stage: 'motion', status: 'queued', by, createdAt: at, startedAt: null, endedAt: null, params, from: {},
          steps: [], files: [], metrics: [], gates: [], error: null,
        })
      }
      await workspace.store.update(characterId, (current) => {
        const stages = { ...current.stages }
        for (const run of runs) stages[run.stage] = { ...stages[run.stage], runs: [...stages[run.stage].runs, run] }
        return { ...current, stages }
      })
      const queue = queueOf(workspace, characterId)
      const chain = runs.length > 1 ? newId() : null
      for (const run of runs) queue.items.push({ run, chain, executor: options.executor })
      void workspace.store.journal(characterId, {
        by: by === 'bit' ? 'agent' : 'user', action: 'run.queued', target: runs.map((run) => run.id).join(','),
        args: { stage, ...options.through ? { through: options.through } : {}, ...motions.length ? { motions: motions.length } : {} },
      }).catch(() => {})
      changed(workspace.workspaceId, characterId)
      announce(queue)
      pump(queue)
      return { runIds: runs.map((run) => run.id) }
    },

    /** Cancels one run (working or waiting), or everything of the character. True when there was something to cancel. */
    async cancel(workspace: Workspace, characterId: string, runId?: string): Promise<boolean> {
      const queue = queues.get(keyOf(workspace.store.key, characterId))
      if (!queue) return false
      if (runId === undefined) {
        const had = Boolean(queue.active || queue.items.length)
        await stopQueue(queue)
        return had
      }
      if (queue.active?.run.id === runId) {
        queue.active.controller.abort()
        announce(queue)
        return true
      }
      const item = queue.items.find((one) => one.run.id === runId)
      if (!item) return false
      // a chain's later runs read this one: they go with it
      const removed = queue.items.filter((one) => one === item || (item.chain !== null && one.chain === item.chain && STAGES.indexOf(one.run.stage) > STAGES.indexOf(item.run.stage)))
      queue.items = queue.items.filter((one) => !removed.includes(one))
      await dropQueued(queue, [item], 'Cancelled.')
      await dropQueued(queue, removed.filter((one) => one !== item), `Not run: ${STAGE_LABELS[item.run.stage]} was cancelled.`)
      announce(queue)
      idle(queue)
      return true
    },

    /** Stops everything of the character and waits until its work has ended (before it is deleted). */
    stop(storeKey: string, characterId: string): Promise<void> {
      const queue = queues.get(keyOf(storeKey, characterId))
      return queue ? stopQueue(queue) : Promise.resolve()
    },

    /** Stops everything in a workspace (it is closing or changing). */
    stopWorkspace(workspaceId?: string): Promise<void> {
      return Promise.all([...queues.values()].filter((queue) => workspaceId === undefined || queue.workspaceId === workspaceId).map(stopQueue)).then(() => {})
    },

    live: (storeKey: string, characterId: string): LiveState => liveOf(queues.get(keyOf(storeKey, characterId)), characterId),

    known,

    /**
     * The first read of a character in this process: a run its record says is working or waiting that no queue here holds was left
     * by a process that is gone, and is marked failed. Returns the character as it is then.
     */
    async recover(workspace: Workspace, character: Character): Promise<Character> {
      const key = keyOf(workspace.store.key, character.id)
      if (recovered.has(key)) return character
      recovered.add(key)
      if (interrupted(character, known(workspace.store.key, character.id), RESTART_ERROR, now()) === character) return character
      const saved = await workspace.store.update(character.id, (current) => interrupted(current, known(workspace.store.key, character.id), RESTART_ERROR, now()))
      void workspace.store.journal(character.id, { by: 'system', action: 'run.interrupted', result: RESTART_ERROR }).catch(() => {})
      changed(workspace.workspaceId, character.id)
      return saved
    },

    /** Forgets that a character was read (it was deleted). */
    forget(storeKey: string, characterId: string) {
      recovered.delete(keyOf(storeKey, characterId))
    },
  }
}
