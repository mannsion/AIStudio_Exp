import * as v from 'valibot'
import type { HubEvent } from '~/lib/events/contract'
import { engineRegistry } from '~/lib/engines'
import { subscribe } from '~/server/events/bus'
import { agentFocus } from '~/server/agents/focus'
import { pictureForModel } from '~/server/agents/model-picture'
import { defineTool, errorText, once, useConfiguredTool, type AgentTool, type AgentToolResult, type JsonValue } from '~/server/agents/tools'
import type { Toolset, ToolsetContext } from '~/server/agents/toolsets/types'
import { CHARACTERS_TOOLSET, LIBRARY_SUBJECT } from '../../contracts/targets'
import { CHARACTERS_CHANGED, CHARACTERS_LIVE, CHARACTER_STAGES, STAGE_LABELS, STAGES, pickedRun, stageBadge, type Brief, type Character, type LiveState, type StageId } from '../../contracts/types'
import { characterPage } from '../../client/paths'
import { BADGE_LABELS, withLive } from '../../domain/view'
import { checkParams } from '../../domain/params'
import { asksToStop } from '../../domain/words'
import { frontOf, pickCharacter, recentCharacter } from './front'
import { charactersService } from './profile'
import {
  characterRecord, isWorking, lookFile, motionsWaiting, outOfDate, runNamed, runNumber, runRecord, settingsOf, settingsWords, stageNamed, waitKey, workingWords,
} from './words'

/**
 * Bit's tools in Characters (agent doc toolsets/characters): flat tools with plain values, each calling the same service the studio's
 * buttons and the New character dialog call (server/service.ts), and each answering with what changed and the stage's state.
 * `make_character` makes a new character and queues every stage; the others work on one character, named in the call or else the one in
 * front (server/agent/front.ts: the open studio's, else the last made or spoken of; none, or several, is answered with the list). Runs
 * are the runner's: a tool that starts one answers at once with its number, the run goes on in the studio where it is watched, and `wait`
 * follows it, at most `policies.characters.waitMs` per call. Bit judges nothing measurable: a run's numbers and checks are the ops',
 * reported as they are.
 */
const DOC = `toolsets/${CHARACTERS_TOOLSET}`
/** How often a wait reads the live state again when no event came (the hub is fire and forget). */
const WAIT_TICK_MS = 2000
/** The most runs `runs` lists, newest first. */
const RUNS_LISTED = 12

/** The part of the Characters service these tools use (the tests give it a fake). */
type CharactersService = Awaited<ReturnType<typeof charactersService>>
export type ToolsService = Pick<CharactersService, 'list' | 'create' | 'get' | 'live' | 'run' | 'setBrief' | 'cancel' | 'pick' | 'removeRun' | 'store'>

/** The last stage a new character is run through when Bit names none: the whole chain that makes it, to the rig (Motion is made afterwards). */
const LAST_STAGE: StageId = CHARACTER_STAGES[CHARACTER_STAGES.length - 1]!

/** The character a call works on, by name or id; left out, the one in front. */
const characterInput = v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120)))
const stageInput = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(40))
const runInput = v.union([v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(80)), v.number()])
/** One motion of make_character: the Motion stage's own settings by their names (words, seconds, from, loop, inPlace, seed); the stage's check judges the values. */
const MOTIONS_MAX = 6
const motionInput = v.strictObject({
  words: v.pipe(v.string(), v.trim()),
  seconds: v.optional(v.number()),
  from: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(40))),
  mocap: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(40))),
  loop: v.optional(v.boolean()),
  inPlace: v.optional(v.boolean()),
  physicsPolish: v.optional(v.boolean()),
  seed: v.optional(v.union([v.pipe(v.string(), v.trim(), v.maxLength(40)), v.number()])),
})
const settingsInput = v.record(v.pipe(v.string(), v.maxLength(80)), v.union([v.string(), v.number(), v.boolean()]))

/** A stage's state in an answer. */
const stateOf = (character: Character, stage: StageId) => ({ stage, label: STAGE_LABELS[stage], state: BADGE_LABELS[stageBadge(character, stage)].toLowerCase() })

/** Resolves when the character's live state or record changes, or after `ms`, or when `signal` aborts. */
function nextChange(workspaceId: string | null, characterId: string, ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    let done = false
    let unsubscribe = () => {}
    const finish = () => {
      if (done) return
      done = true
      clearTimeout(timer)
      signal.removeEventListener('abort', finish)
      unsubscribe()
      resolve()
    }
    const timer = setTimeout(finish, ms)
    signal.addEventListener('abort', finish, { once: true })
    if (workspaceId) {
      unsubscribe = subscribe(`workspace:${workspaceId}`, undefined, (event: HubEvent) => {
        if ((event.topic === CHARACTERS_LIVE || event.topic === CHARACTERS_CHANGED) && (event.payload as { characterId?: string }).characterId === characterId) finish()
      }).unsubscribe
    }
  })
}

/** Registers the tools of a toolset: described by its agent doc, idempotent per call; a refusal (an Error) comes back as `{ ok: false, error }`, a stopped turn stays stopped. */
export function toolRegistrar(context: ToolsetContext, toolsetId: string, describe: (name: string) => string) {
  return <T extends v.GenericSchema>(definition: Omit<AgentTool<T>, 'description'>) => useConfiguredTool(context, toolsetId, defineTool<T>({
    ...definition, description: describe(definition.name),
    run: (call) => once(context, call.toolCallId, async (): Promise<AgentToolResult> => {
      try { return await definition.run(call) } catch (error) {
        context.signal.throwIfAborted()
        return { output: { ok: false, error: errorText(error) } }
      }
    }),
  }))
}

/** The characters each request has made or started work on, followed by `pending` until their work ends. */
const followed = new Map<string, Set<string>>()

export function createCharactersToolset(service: () => Promise<ToolsService> = charactersService): Toolset {
  const followKey = (context: ToolsetContext) => `${context.sessionId}\n${context.messageId}`

  function register(context: ToolsetContext) {
    const workspaceId = context.subject.id
    const waitMs = context.policies.characters.waitMs
    const values = { settings: settingsWords(), wait_seconds: String(Math.round(waitMs / 1000)), stages: CHARACTER_STAGES.map((stage) => `${stage} (${STAGE_LABELS[stage]})`).join(', ') }
    const describe = (name: string) => context.docs.render(DOC, `Tool: ${name}`, values)
    const record = (kind: string, label: string, detail: string | null, targetId: string) => context.record({ kind, label, status: 'done', detail, imageId: null, targetId })
    const tool = toolRegistrar(context, CHARACTERS_TOOLSET, describe)
    const follow = (characterId: string) => {
      const key = followKey(context)
      followed.set(key, (followed.get(key) ?? new Set<string>()).add(characterId))
    }
    /** The character a call works on: the one named, else the one in front; remembered as the last spoken of. */
    const resolve = async (ref: string | undefined): Promise<string> => {
      const list = await (await service()).list()
      const picked = pickCharacter(list, ref, frontOf(list, agentFocus(LIBRARY_SUBJECT, workspaceId), recentCharacter.get(workspaceId)))
      recentCharacter.set(workspaceId, picked.id)
      return picked.id
    }
    /** The character as the studio shows it now (the live run laid over the record), with its live state. */
    const load = async (characterId: string): Promise<{ character: Character; live: LiveState }> => {
      const characters = await service()
      const [character, live] = await Promise.all([characters.get(characterId), characters.live(characterId)])
      return { character: withLive(character, live), live }
    }
    /** An answer says which character it is about, so a chain that was started on one is never read as another's. */
    const ok = (character: Character, output: Record<string, JsonValue>): AgentToolResult => ({ output: { ok: true, character: character.name, ...output } })

    tool({
      name: 'make_character',
      input: v.strictObject({
        name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120)),
        description: v.pipe(v.string(), v.trim(), v.maxLength(8000)),
        style: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(400))),
        height_cm: v.optional(v.pipe(v.number(), v.minValue(30), v.maxValue(400))),
        engine: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(80))),
        start: v.optional(v.boolean()),
        through: v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(40))),
        motions: v.optional(v.pipe(v.array(motionInput), v.maxLength(MOTIONS_MAX, `At most ${MOTIONS_MAX} motions in one call.`))),
      }),
      run: async ({ data }) => {
        const characters = await service()
        // one name, one character: a second "Sukki" would be the same request made twice
        const same = (await characters.list()).find((item) => item.name.trim().toLowerCase() === data.name.toLowerCase())
        if (same) throw new Error(`There is already a character named "${same.name}" (${characterPage(same.id)}). Pick another name for a new character.`)
        if (!data.description.trim()) throw new Error('Describe the character.')
        if (data.engine) {
          const engines = engineRegistry(context.catalog).image.map((engine) => engine.id)
          if (!engines.includes(data.engine)) throw new Error(`There is no image engine "${data.engine}". The engines are ${engines.join(', ')}; leave it out for the workspace's default.`)
        }
        const through = data.through ? stageNamed(data.through) : LAST_STAGE
        if (!CHARACTER_STAGES.includes(through)) throw new Error('A new character is made through the rig. Motion is made afterwards, from words, with run_stage.')
        // the motions are checked by the Motion stage's own rules before anything is made, and queued after the rig
        const motions = (data.motions ?? []).map((motion, index) => {
          const params = settingsOf('motion', motion)
          const checked = checkParams('motion', params)
          if (!checked.ok) throw new Error(`Motion ${index + 1}: ${checked.errors.join(' ')}`)
          return params
        })
        if (motions.length && (through !== LAST_STAGE || data.start === false)) throw new Error('Motions follow the rig: leave out start=false and through (or through="rig"), or add the motions later with run_stage(stage="motion").')
        const brief: Partial<Brief> = {
          description: data.description.trim(), ...data.style !== undefined ? { style: data.style.trim() } : {}, ...data.height_cm !== undefined ? { heightCm: data.height_cm } : {}, ...data.engine ? { engine: data.engine } : {},
        }
        const made = await characters.create({ name: data.name, brief }, 'bit')
        // the new character is the one Bit speaks of next, and the one a pending note keeps his turn on
        recentCharacter.set(workspaceId, made.id)
        follow(made.id)
        record('make-character', `Made ${made.name}`, null, made.id)
        const told: Record<string, JsonValue> = {
          character: made.name, id: made.id, studio: characterPage(made.id), brief: { description: made.brief.description, style: made.brief.style, height_cm: made.brief.heightCm },
        }
        if (data.start === false) return { output: { ok: true, ...told, started: [], next: 'The character is made and nothing runs. Tell the user it is in the list; its studio has the Run buttons.' } }
        try {
          const { runIds } = await characters.run(made.id, 'design', undefined, through, 'bit', motions.length ? motions : undefined)
          const queued = STAGES.slice(0, STAGES.indexOf(through) + 1)
          record('run-stage', `Started ${STAGE_LABELS.design}${through === 'design' ? '' : ` through ${STAGE_LABELS[through]}`}${motions.length ? ` and ${motions.length} ${motions.length === 1 ? 'motion' : 'motions'}` : ''}`, `${runIds.length} runs`, made.id)
          return {
            output: {
              ok: true, ...told, started: queued.map((stage) => STAGE_LABELS[stage]),
              ...motions.length ? { motions: motions.map((motion, index) => ({ run: index + 1, words: motion.words ?? '', seconds: motion.seconds ?? null, from: motion.from ?? 'kimodo' })) } : {},
              next: motions.length
                ? `The stages run in the character's studio, then the ${motions.length === 1 ? 'motion' : 'motions'} in the order given. Follow them all with wait and look, naming the character (character="${made.name}") in each call, until the last motion is done.`
                : `The stages run in the character's studio. Follow them with wait and look, naming the character (character="${made.name}") in each call.`,
            },
          }
        } catch (error) {
          context.signal.throwIfAborted()
          // the character exists: say so, with why its stages did not start
          return { output: { ok: false, ...told, started: [], error: `The character was made but its stages did not start: ${error instanceof Error ? error.message : String(error)}` } }
        }
      },
    })

    tool({
      name: 'read_character', input: v.strictObject({ character: characterInput }),
      run: async ({ data }) => {
        const { character, live } = await load(await resolve(data.character))
        return ok(character, characterRecord(character, live))
      },
    })

    tool({
      name: 'set_brief',
      input: v.strictObject({
        character: characterInput,
        description: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(8000))),
        style: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(400))),
        height_cm: v.optional(v.pipe(v.number(), v.minValue(30), v.maxValue(400))),
        engine: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(80))),
      }),
      run: async ({ data }) => {
        const characterId = await resolve(data.character)
        const patch: Partial<Brief> = {}
        if (data.description !== undefined) {
          if (!data.description.trim()) throw new Error('Describe the character.')
          patch.description = data.description.trim()
        }
        if (data.style !== undefined) patch.style = data.style.trim()
        if (data.height_cm !== undefined) patch.heightCm = data.height_cm
        if (data.engine !== undefined) {
          const engines = engineRegistry(context.catalog).image.map((engine) => engine.id)
          if (data.engine && !engines.includes(data.engine)) throw new Error(`There is no image engine "${data.engine}". The engines are ${engines.join(', ')}; an empty engine is the workspace's default.`)
          patch.engine = data.engine
        }
        if (!Object.keys(patch).length) throw new Error('Say what to change: description, style, height_cm or engine.')
        const saved = await (await service()).setBrief(characterId, patch, 'bit')
        record('set-brief', 'Changed the brief', Object.keys(data).filter((key) => key !== 'character').join(', '), characterId)
        return ok(saved, {
          changed: Object.keys(data).filter((key) => key !== 'character'), brief: characterRecord(saved, null).brief as JsonValue, design: stateOf(saved, 'design'),
          note: 'Runs already made keep the brief they were made from; the next design run draws from this one.',
        })
      },
    })

    tool({
      name: 'run_stage', input: v.strictObject({ character: characterInput, stage: stageInput, settings: v.optional(settingsInput), through: v.optional(stageInput) }),
      run: async ({ data }) => {
        const stage = stageNamed(data.stage)
        const through = data.through ? stageNamed(data.through) : undefined
        const characterId = await resolve(data.character)
        const { character } = await load(characterId)
        const params = settingsOf(stage, data.settings)
        if (stage === 'design' && !character.brief.description.trim() && !(typeof params.prompt === 'string' && params.prompt.trim())) throw new Error('The design is drawn from the brief, and it has no description yet: set_brief(description="...") first.')
        const { runIds } = await (await service()).run(characterId, stage, params, through, 'bit')
        const after = await load(characterId)
        const queued = STAGES.slice(STAGES.indexOf(stage), STAGES.indexOf(through ?? stage) + 1)
        follow(characterId)
        record('run-stage', `Started ${STAGE_LABELS[stage]}${through && through !== stage ? ` through ${STAGE_LABELS[through]}` : ''}`, null, characterId)
        return ok(after.character, {
          started: queued.map((one, index) => {
            const run = after.character.stages[one].runs.find((item) => item.id === runIds[index])
            return { ...stateOf(after.character, one), run: run ? runNumber(after.character, run) : null, settings: run ? runRecord(after.character, run, false).settings ?? {} : {} }
          }),
          working: workingWords(after.live) ?? 'starting',
          next: 'It runs in the studio, where the user watches it. wait() follows it; tell the user what it will do meanwhile.',
        })
      },
    })

    tool({
      name: 'wait', input: v.strictObject({ character: characterInput, seconds: v.optional(v.pipe(v.number(), v.minValue(1))) }),
      run: async ({ data }) => {
        const characterId = await resolve(data.character)
        const start = await load(characterId)
        if (!isWorking(start.live)) return ok(start.character, { working: false, note: 'Nothing is waiting or working.', stages: STAGES.map((stage) => stateOf(start.character, stage)) })
        const ms = Math.min((data.seconds ?? waitMs / 1000) * 1000, waitMs)
        const watched = start.live.run?.id ?? null
        const key = waitKey(start.live)
        const activity = context.record({ kind: 'wait', label: 'Watching the work', status: 'running', detail: workingWords(start.live), imageId: null, targetId: characterId })
        const started = Date.now()
        let now = start
        try {
          for (const deadline = started + ms; ;) {
            const left = deadline - Date.now()
            if (left <= 0 || context.signal.aborted) break
            await nextChange(workspaceId, characterId, Math.min(left, WAIT_TICK_MS), context.signal)
            now = await load(characterId)
            if (waitKey(now.live) !== key || !isWorking(now.live)) break
            context.update(activity, { detail: workingWords(now.live) })
          }
        } finally {
          context.update(activity, { status: context.signal.aborted ? 'cancelled' : 'done', detail: workingWords(now.live) ?? 'finished' })
        }
        context.signal.throwIfAborted()
        // the run that was working when the wait began, when it has ended: its result with its numbers and checks
        const ended = watched && now.live.run?.id !== watched
          ? STAGES.flatMap((stage) => now.character.stages[stage].runs).find((run) => run.id === watched) ?? null
          : null
        return ok(now.character, {
          waited_seconds: Math.round((Date.now() - started) / 1000),
          working: workingWords(now.live) ?? false,
          ...ended ? { finished: { ...stateOf(now.character, ended.stage), ...runRecord(now.character, ended) } } : {},
          next: isWorking(now.live) ? 'Still working: wait() again, or tell the user how it is going.' : 'Nothing runs now. look() at what it made and read its checks before you say how it went.',
        })
      },
    })

    tool({
      name: 'stop', input: v.strictObject({ character: characterInput, stage: v.optional(stageInput), run: v.optional(runInput) }),
      run: async ({ data }) => {
        const characters = await service()
        const characterId = await resolve(data.character)
        // a character is made in one pass: only the user's own words stop its work, never Bit's judgement of a run
        if (!asksToStop(context.request)) throw new Error('The user did not ask for anything to be stopped. Work that is running is left to finish; follow it with wait.')
        const { character, live } = await load(characterId)
        if (data.run !== undefined && !data.stage) throw new Error('A run is named within its stage: stop(stage="skin", run=2), or stop() for everything.')
        if (data.stage) {
          const stage = stageNamed(data.stage)
          const runs = character.stages[stage].runs.filter((run) => run.status === 'running' || run.status === 'queued')
          const target = data.run !== undefined ? runNamed(character, stage, data.run) : runs.at(-1)
          if (!target || (target.status !== 'running' && target.status !== 'queued')) throw new Error(`Nothing of the ${STAGE_LABELS[stage].toLowerCase()} stage is waiting or working.`)
          await characters.cancel(characterId, target.id)
          record('stop', `Stopped ${STAGE_LABELS[stage]}`, null, characterId)
          const after = await load(characterId)
          return ok(after.character, { stopped: { ...stateOf(after.character, stage), run: runNumber(after.character, target) }, working: workingWords(after.live) ?? false })
        }
        if (!isWorking(live)) throw new Error('Nothing is waiting or working.')
        await characters.cancel(characterId)
        record('stop', 'Stopped all the work', null, characterId)
        const after = await load(characterId)
        return ok(after.character, { stopped: 'everything waiting and working', stages: STAGES.map((stage) => stateOf(after.character, stage)) })
      },
    })

    tool({
      name: 'pick_run', input: v.strictObject({ character: characterInput, stage: stageInput, run: runInput }),
      run: async ({ data }) => {
        const stage = stageNamed(data.stage)
        const characterId = await resolve(data.character)
        const { character } = await load(characterId)
        const run = runNamed(character, stage, data.run)
        const saved = withLive(await (await service()).pick(characterId, stage, run.id, 'bit'), (await load(characterId)).live)
        record('pick-run', `Picked run ${runNumber(saved, run)} of ${STAGE_LABELS[stage]}`, null, characterId)
        const stale = outOfDate(saved)
        return ok(saved, { picked: { ...stateOf(saved, stage), ...runRecord(saved, pickedRun(saved, stage) ?? run, false) }, ...stale.length ? { out_of_date: stale } : {} })
      },
    })

    tool({
      name: 'look', input: v.strictObject({ character: characterInput, stage: stageInput, run: v.optional(runInput), view: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(40))) }),
      run: async ({ data }) => {
        const stage = stageNamed(data.stage)
        const characterId = await resolve(data.character)
        const { character } = await load(characterId)
        const run = data.run !== undefined ? runNamed(character, stage, data.run) : pickedRun(character, stage) ?? character.stages[stage].runs.at(-1)
        if (!run) throw new Error(`The ${STAGE_LABELS[stage].toLowerCase()} stage has no runs yet.`)
        const file = lookFile(run, data.view)
        const about = { character: character.name, ...stateOf(character, stage), run: runNumber(character, run), picture: file.label, file: file.path, missed_checks: run.gates.filter((gate) => !gate.ok).map((gate) => gate.label) }
        record('look', `Looked at ${STAGE_LABELS[stage]}`, file.label, characterId)
        if (!context.images) return ok(character, { ...about, note: 'This model cannot see pictures: this is what the picture is, not the picture. Read the run\'s numbers and checks instead.' })
        const bytes = await (await service()).store().readRunFile(characterId, stage, run.id, file.path)
        if (!bytes) throw new Error(`The picture ${file.path} of this run is missing from the workspace.`)
        return { output: { ok: true, ...about }, images: [pictureForModel(bytes, context.policies.agents.modelPictures)] }
      },
    })

    tool({
      name: 'runs', input: v.strictObject({ character: characterInput, stage: stageInput }),
      run: async ({ data }) => {
        const stage = stageNamed(data.stage)
        const { character } = await load(await resolve(data.character))
        const runs = character.stages[stage].runs
        const listed = runs.slice(-RUNS_LISTED).reverse()
        return ok(character, {
          ...stateOf(character, stage), count: runs.length,
          runs: listed.map((run) => runRecord(character, run)),
          ...runs.length > listed.length ? { note: `The ${listed.length} newest of ${runs.length}; older ones are runs 1 to ${runs.length - listed.length}.` } : {},
        })
      },
    })

    tool({
      name: 'delete_run', input: v.strictObject({ character: characterInput, stage: stageInput, run: runInput }),
      run: async ({ data }) => {
        const stage = stageNamed(data.stage)
        const characterId = await resolve(data.character)
        const { character } = await load(characterId)
        const run = runNamed(character, stage, data.run)
        const number = runNumber(character, run)
        // the domain's rules refuse a working run and a pick another stage's pick was made from (domain/character.ts removalBlock)
        const saved = await (await service()).removeRun(characterId, stage, run.id, 'bit')
        record('delete-run', `Deleted run ${number} of ${STAGE_LABELS[stage]}`, null, characterId)
        const picked = pickedRun(saved, stage)
        return ok(saved, { deleted: { ...stateOf(saved, stage), run: number }, runs_left: saved.stages[stage].runs.length, ...picked ? { picked_now: runNumber(saved, picked) } : {}, note: 'Runs after it are numbered one lower now.' })
      },
    })
  }

  return {
    id: CHARACTERS_TOOLSET,
    register,
    instructions: (context) => context.docs.render(DOC, 'Instructions', { images: context.images, wait_seconds: String(Math.round(context.policies.characters.waitMs / 1000)) }),
    // a request that made a character or started stages is not over while they work: the note keeps Bit following them (the doc's Pending section)
    pending: async (context) => {
      const ids = followed.get(followKey(context))
      if (!ids?.size) return null
      const characters = await service()
      for (const id of ids) {
        const [character, live] = await Promise.all([characters.get(id).catch(() => null), characters.live(id).catch(() => null)])
        if (character && isWorking(live)) return context.docs.render(DOC, 'Pending', { character: character.name, work: [workingWords(live), motionsWaiting(character)].filter(Boolean).join(' · ') })
      }
      return null
    },
    finish: async (context) => { followed.delete(followKey(context)) },
  }
}

/** Bit's one toolset in Characters (the catalog decides which of its tools are offered). */
export const charactersToolset = createCharactersToolset()
