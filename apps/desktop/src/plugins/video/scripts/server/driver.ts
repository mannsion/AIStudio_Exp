import { AsyncLocalStorage } from 'node:async_hooks'
import { processSingleton } from '~/server/process-singleton'
import { SCRIPTS_AGENT } from '../contracts/targets'
import type { Actor, ScriptsItem } from '../contracts/types'
import { driveClosing, driveFlags, driveNext, driveRequest, type DriveStep } from '../domain/drive'
import type { ScriptsJobs } from './jobs'
import type { ScriptsService } from './service'
import type { ScriptsStore } from './store'

/**
 * The drive in code: once a drive starts (Make it, or Bit's `drive`), this loop makes every step `driveNext` gives to the code — the
 * drawings a shot needs, its scene drawing, its take, the film — through the same service the page and Bit use, and waits for running
 * work on its completion, never with a model turn. A step that is Bit's (the story, the next scene of a drive that keeps going, a fix
 * the code cannot make) is sent to him as a request in his conversation, from "Make it", and the drive goes on once his turn ends. Every
 * piece of work is an item on the page with its live progress and a line in the journal; the drive ends when it is cleared (Take the
 * wheel, Stop, hand_over), when a turn of Bit's it waits on was stopped (quietly, a journal line), when it is done, or halts with the
 * reason (something the user stopped, a turn that failed, a step that does not move). Only a drive that ends by itself, done or halted
 * on a failure, asks Bit for a closing turn; a stop never does.
 */

export type ScriptsDriver = {
  /** Starts driving a script (nothing when it already drives). */
  start(sessionId: string): void
  /** Stops driving it at once. */
  stop(sessionId: string): void
  driving(sessionId: string): boolean
}

export type ScriptsDriverDeps = {
  service: Pick<ScriptsService, 'view' | 'change' | 'draw' | 'dressLook' | 'composeFrame' | 'render' | 'stitch' | 'note'>
  jobs: Pick<ScriptsJobs, 'running' | 'whenDone'>
  store: Pick<ScriptsStore, 'updateItem'>
  /** Bit: whether his session has a turn running or waiting, and one request to him, answered when his turn has ended. */
  agent: {
    busy(sessionId: string): Promise<boolean>
    /**
     * `from`: who the request says it is from in his conversation, a lower-case id the chat shows as a name (`make-it`, else `drive`
     * for the closing turn). `stopped`: his turn was stopped (by anyone, anywhere) or the request was taken out of the queue.
     */
    ask(sessionId: string, message: string, signal: AbortSignal, from?: string): Promise<{ status: 'done' | 'failed' | 'stopped' | 'working' | 'queued'; reply: string | null }>
  }
  now: () => number
  /** Resolves after `ms`, or at once when `signal` aborts. */
  sleep: (ms: number, signal: AbortSignal) => Promise<void>
  /** Runs the loop outside the agent turn that started it, so its work is no child of that turn. */
  detach?: (run: () => Promise<void>) => Promise<void>
}

/** Who the drive's requests say they are from in Bit's conversation: an id the chat shows as words ("Make it", "Drive"). */
export const SENDER = 'make-it'
export const CLOSING_SENDER = 'drive'

/** How many times Bit is asked for the same step before the drive halts. */
export const BIT_TRIES = 2
/** How many times in a row one code step is made without anything moving before the drive halts. */
const SAME_TRIES = 3
/** How long after a drive starts its first request to Bit waits (the page sends him the user's own request with it). */
const START_GRACE_MS = 3000
/** How often the loop looks again while Bit works or while running work is not the jobs' own (a film, a finishing run). */
const POLL_MS = 2000
/** An item still marked queued or running with no work behind it this long is left over (AIStudio restarted): it is marked failed. */
const ORPHAN_MS = 30_000
/** How long one request to Bit is waited for before the loop looks again. */
const BIT_WAIT_MS = 30 * 60_000

const ACTOR: Actor = { by: 'agent', turn: null }
const message = (error: unknown) => (error instanceof Error ? error.message : String(error)).trim() || 'It failed with no reason given.'

/** How a drive's loop ended: by itself (Bit gets one closing turn), or quietly (stopped, cleared, or something the user stopped). */
type Ending = { close: { goal: string; halted: string | null } } | null

export function createScriptsDriver(deps: ScriptsDriverDeps, drives: Map<string, AbortController> = new Map()): ScriptsDriver {
  /** Bit's one closing turn once a drive ends by itself (done or halted): he ticks his plan and tells the user what was made or why it stopped. */
  const close = async (sessionId: string, goal: string, outcome: { halted: string | null }) => {
    const view = await deps.service.view(sessionId).catch(() => null)
    const flags = view ? driveFlags(view.session, view.items, continuedBy.get(sessionId) ?? []) : continuedBy.get(sessionId) ?? []
    continuedBy.delete(sessionId)
    await deps.agent.ask(sessionId, driveClosing(goal, outcome, flags), new AbortController().signal, CLOSING_SENDER).catch(() => undefined)
  }
  /** The shots each drive set to continue the take before, in words, for its closing turn. */
  const continuedBy = new Map<string, string[]>()
  const goals = new Map<string, string>()
  /** Halts the drive on a failure: Bit gets his closing turn once the loop has let go of the script (unless it was stopped meanwhile). */
  const halt = async (sessionId: string, reason: string, signal: AbortSignal): Promise<Ending> => {
    await deps.service.change(sessionId, { type: 'drive.halt', reason }, ACTOR).catch(() => undefined)
    return signal.aborted ? null : { close: { goal: goals.get(sessionId) ?? '', halted: reason } }
  }
  /** A turn of Bit's the drive waited on was stopped: the drive ends quietly, cleared, with a line in the journal; nobody talks again. */
  const quietly = async (sessionId: string): Promise<Ending> => {
    const view = await deps.service.view(sessionId).catch(() => null)
    if (view?.session.drive) await deps.service.change(sessionId, { type: 'drive.clear' }, ACTOR).catch(() => undefined)
    await deps.service.note(sessionId, 'Bit\'s turn was stopped, so the drive ended there.', ACTOR).catch(() => undefined)
    continuedBy.delete(sessionId)
    return null
  }

  /** Waits until any running work of the script ends (on its completion), or at most POLL_MS for work that is not the jobs' own. */
  async function waitForWork(sessionId: string, items: readonly ScriptsItem[], live: ReadonlySet<string>, signal: AbortSignal): Promise<void> {
    const busy = items.filter((item) => item.state === 'queued' || item.state === 'running' || live.has(item.id))
    const tracked = busy.filter((item) => deps.jobs.running(item.id))
    // left over from before a restart: nothing makes it, so it is marked failed (the drive makes it again)
    const orphans = busy.filter((item) => !tracked.includes(item) && !live.has(item.id) && deps.now() - item.updatedAt > ORPHAN_MS)
    for (const item of orphans) {
      await deps.store.updateItem(sessionId, item.id, (current) => current.state === 'queued' || current.state === 'running' ? { ...current, state: 'failed', error: 'Nothing was making it any more (AIStudio restarted).' } : current).catch(() => undefined)
    }
    if (orphans.length) return
    const stopped = new Promise<void>((resolve) => signal.addEventListener('abort', () => resolve(), { once: true }))
    // a film or a finishing run is not the jobs' own, nor work just queued: those are looked at again shortly
    const others = busy.length > tracked.length ? [deps.sleep(POLL_MS, signal)] : []
    await Promise.race([...tracked.map((item) => deps.jobs.whenDone(item.id)), ...others, stopped])
  }

  async function run(sessionId: string, signal: AbortSignal): Promise<Ending> {
    /** Bit's requests by step, the code steps made in a row, and since when failed work counts (Bit's last fix). */
    const asked = new Map<string, number>()
    let last: { key: string; times: number } | null = null
    let failedSince: number | null = null
    while (!signal.aborted) {
      const view = await deps.service.view(sessionId).catch(() => null)
      const drive = view?.session.drive
      if (!view || !drive || drive.halted || signal.aborted) return null
      const live = new Set(view.jobs.filter((job) => job.running).map((job) => job.ownerId))
      const running = (id: string) => deps.jobs.running(id) || live.has(id)
      const step: DriveStep | null = driveNext(view.session, view.items, running, { adult: view.adultContent === true, failedSince: failedSince ?? drive.startedAt })
      // done as far as it was asked: the drive ends by itself
      goals.set(sessionId, drive.goal)
      if (!step) {
        await deps.service.change(sessionId, { type: 'drive.clear' }, ACTOR).catch(() => undefined)
        return { close: { goal: drive.goal, halted: null } }
      }

      const act = step.act
      if (act.kind === 'wait') {
        last = null
        await waitForWork(sessionId, view.items, live, signal)
        continue
      }
      if (act.kind === 'halt') {
        // something the user stopped: never made again behind their back, and Bit says nothing about it
        await deps.service.change(sessionId, { type: 'drive.halt', reason: act.reason }, ACTOR).catch(() => undefined)
        await deps.service.note(sessionId, `The drive halted: ${act.reason}`, ACTOR).catch(() => undefined)
        continuedBy.delete(sessionId)
        return null
      }
      if (act.kind === 'bit') {
        last = null
        const times = asked.get(step.step) ?? 0
        if (times >= BIT_TRIES) return await halt(sessionId, `Bit was asked ${times} times to ${step.step}, and it is still not done.`, signal)
        // Bit works already (the user's own request, or his turn on the step): the drive looks again once he is done
        if (await deps.agent.busy(sessionId).catch(() => false)) { await deps.sleep(POLL_MS, signal); continue }
        const wait = drive.startedAt + START_GRACE_MS - deps.now()
        if (times === 0 && wait > 0) { await deps.sleep(wait, signal); continue }
        asked.set(step.step, times + 1)
        // the request for more shots is counted on the drive, so it is made at most MORE_SHOTS_TRIES times
        if (act.more) await deps.service.change(sessionId, { type: 'drive.more' }, ACTOR).catch(() => undefined)
        const answer = await deps.agent.ask(sessionId, driveRequest(view.session, step), signal, SENDER).catch((error) => ({ status: 'failed' as const, reply: message(error) }))
        if (signal.aborted) return null
        // his turn was stopped (the chat's Stop, the AI queue, anywhere): the drive ends quietly, never a halt
        if (answer.status === 'stopped') return await quietly(sessionId)
        if (answer.status === 'failed') {
          await deps.sleep(1000, signal)
          const after = await deps.service.view(sessionId).catch(() => null)
          if (!signal.aborted && after?.session.drive && !after.session.drive.halted) return await halt(sessionId, `Bit could not ${step.step}: ${answer.reply ?? 'his turn did not finish'}`, signal)
          return null
        }
        // a fix: the work it was about gets its tries again
        if (/^fix /.test(step.step)) failedSince = deps.now()
        continue
      }

      const key = JSON.stringify(act)
      const before = last as { key: string; times: number } | null
      last = before?.key === key ? { key, times: before.times + 1 } : { key, times: 1 }
      if (last.times > SAME_TRIES) return await halt(sessionId, `The drive tried to ${step.step} ${SAME_TRIES} times and nothing came of it.`, signal)
      try {
        if (act.kind === 'draw') await deps.service.draw(sessionId, { entity: act.entity, appearance: act.appearance, view: act.view, side: act.side }, ACTOR)
        else if (act.kind === 'continue') {
          // the drive's own change, said in the journal in words, and remembered for the closing turn
          await deps.service.change(sessionId, { type: 'shot.update', id: act.shot, patch: { continues: true } }, ACTOR)
          await deps.service.note(sessionId, act.reason, ACTOR)
          continuedBy.set(sessionId, [...continuedBy.get(sessionId) ?? [], act.reason])
        } else if (act.kind === 'choose') {
          // the drive's own choice of the better take, said in the journal in words
          await deps.service.change(sessionId, { type: 'shot.choose', id: act.shot, take: act.take }, ACTOR)
          await deps.service.note(sessionId, act.reason, ACTOR)
        } else if (act.kind === 'look') await deps.service.dressLook(sessionId, { shot: act.shot, set: act.set }, ACTOR)
        else if (act.kind === 'frame') await deps.service.composeFrame(sessionId, { shot: act.shot, role: act.role, instruction: act.instruction }, ACTOR)
        else if (act.kind === 'render') await deps.service.render(sessionId, { shots: [act.shot] }, ACTOR)
        else await deps.service.stitch(sessionId, undefined, ACTOR)
      } catch (error) {
        if (signal.aborted) return null
        // a refusal the code cannot get past (a shot not ready, a picture that would invent someone): Bit is asked to fix it
        const fix = `fix why the drive could not ${step.step}: ${message(error)}`
        const times = asked.get(fix) ?? 0
        if (times >= BIT_TRIES || await deps.agent.busy(sessionId).catch(() => false)) {
          if (times >= BIT_TRIES) return await halt(sessionId, `The drive could not ${step.step}: ${message(error)}`, signal)
          await deps.sleep(POLL_MS, signal)
          continue
        }
        asked.set(fix, times + 1)
        const answer = await deps.agent.ask(sessionId, driveRequest(view.session, { ...step, step: fix, act: { kind: 'bit' } }), signal, SENDER).catch((cause) => ({ status: 'failed' as const, reply: message(cause) }))
        if (signal.aborted) return null
        if (answer.status === 'stopped') return await quietly(sessionId)
        if (answer.status === 'failed') return await halt(sessionId, `The drive could not ${step.step}: ${message(error)}`, signal)
        last = null
      }
    }
    return null
  }

  return {
    start(sessionId) {
      if (drives.has(sessionId)) return
      const controller = new AbortController()
      drives.set(sessionId, controller)
      const loop = async () => {
        let ending: Ending = null
        try {
          ending = await run(sessionId, controller.signal)
        } catch (error) {
          if (!controller.signal.aborted) ending = await halt(sessionId, `The drive stopped: ${message(error)}`, controller.signal)
        } finally {
          if (drives.get(sessionId) === controller) drives.delete(sessionId)
        }
        // the closing turn runs once the loop has let go, so "Go on" can start the drive again meanwhile
        if (ending) await close(sessionId, ending.close.goal, { halted: ending.close.halted })
      }
      void (deps.detach ? deps.detach(loop) : loop())
    },
    stop(sessionId) {
      const controller = drives.get(sessionId)
      if (!controller) return
      drives.delete(sessionId)
      controller.abort()
    },
    driving: (sessionId) => drives.has(sessionId),
  }
}

/** The agent turn context (`~/server/agents/turn-context.ts`), the same process-wide store, so the loop can leave it. */
const turns = processSingleton('agents.turn-context', () => new AsyncLocalStorage<string>())

const sleep = (ms: number, signal: AbortSignal) => new Promise<void>((resolve) => {
  if (signal.aborted) return resolve()
  const timer = setTimeout(done, Math.max(0, ms))
  function done() { clearTimeout(timer); signal.removeEventListener('abort', done); resolve() }
  signal.addEventListener('abort', done, { once: true })
})

/** The words a request taken out of the queue before it ran is failed with (server/agents/sessions.ts). */
const CANCELLED_BEFORE = /^Cancelled before it ran/i

/** Whether the request `messageId` in a script's conversation ended because its turn was stopped, or was taken out of the queue. */
async function wasStopped(sessionId: string, messageId: string): Promise<boolean> {
  const { scriptsConversations } = await import('./conversation-store')
  const doc = await scriptsConversations.get(sessionId).catch(() => null)
  const request = doc?.messages.find((one) => one.id === messageId)
  return request?.turn?.phase === 'cancelled' || (request?.status === 'failed' && CANCELLED_BEFORE.test(request.error ?? ''))
}

/** The drive on the real service, jobs and store, asking Bit through his agent session. */
async function realDeps(): Promise<ScriptsDriverDeps> {
  const [{ scriptsService }, { scriptsJobs }, { scriptsStore }] = await Promise.all([import('./instance'), import('./jobs'), import('./store')])
  const sessions = async () => (await import('~/server/agents/sessions')).agentSessions
  return {
    service: scriptsService, jobs: scriptsJobs, store: scriptsStore, now: Date.now, sleep,
    agent: {
      async busy(sessionId) {
        const state = await (await sessions()).get(SCRIPTS_AGENT, sessionId)
        return Boolean(state.turn?.running || state.queued.length)
      },
      async ask(sessionId, text, signal, from) {
        // a drive that stops (Bit clearing or handing over the drive in this very turn included) stops waiting for him, never his
        // turn: it finishes and his reply is saved. Stop all stops his turn itself
        const asked = (await sessions()).delegate({ profileId: SCRIPTS_AGENT, subjectId: sessionId, message: text, from: from ?? SENDER, signal: new AbortController().signal, waitMs: BIT_WAIT_MS })
          .then(async (result) => ({ status: await wasStopped(sessionId, result.messageId) ? 'stopped' as const : result.status, reply: result.reply }))
        const stopped = new Promise<{ status: 'failed'; reply: string }>((resolve) => {
          if (signal.aborted) resolve({ status: 'failed', reply: 'The drive stopped.' })
          else signal.addEventListener('abort', () => resolve({ status: 'failed', reply: 'The drive stopped.' }), { once: true })
        })
        return await Promise.race([asked, stopped])
      },
    },
    // the tab session (its workspace) stays; only the turn that started the drive is left
    detach: (run) => turns.exit(run),
  }
}

const running = processSingleton('scripts.drives', () => new Map<string, AbortController>())
let real: ScriptsDriver | null = null

/** The one driver of the process; its drives survive a hot reload (the map is the process's). */
export const scriptsDriver: ScriptsDriver = {
  start(sessionId) {
    void realDeps().then((deps) => { real ??= createScriptsDriver(deps, running); real.start(sessionId) })
  },
  stop(sessionId) {
    const controller = running.get(sessionId)
    running.delete(sessionId)
    controller?.abort()
  },
  driving: (sessionId) => running.has(sessionId),
}
