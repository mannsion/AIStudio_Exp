import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import type { AgentFocus } from '~/lib/agents/focus'
import { type DrawingView, type FilmSettings, type FinishOp, KIND_VIEWS, type Actor, type ScriptFlow, type ScriptsChange, type ScriptsItem, type ScriptsSession, type ScriptsSummary, type ScriptsView } from '../contracts/types'
import { CHANGE_TYPES } from '../domain/changes'

/**
 * Server functions for Video › Scripts (src/plugins/video/scripts/server/): one per operation of the one `ScriptsService` the
 * agent's tools share, each validating its input and calling it as the user. The page binds them to the open script and the area
 * in front (`scriptsCalls`, ./calls.ts). This file is also the plugin's cleanup (`cancelScriptsWork`).
 */
const service = async () => (await import('~/plugins/video/scripts/server/instance')).scriptsService

// ---- Input schemas -----------------------------------------------------------------------------------

/** Ids name folders and files: letters, digits, dashes, underscores only. */
const id = v.pipe(v.string(), v.regex(/^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$/, 'Not an id.'))
const word = (max: number) => v.pipe(v.string(), v.maxLength(max))
const words = word(20_000)
const area = v.optional(v.nullable(word(40)))
const views = [...new Set(Object.values(KIND_VIEWS).flat())] as [DrawingView, ...DrawingView[]]

/** The page is always the user (the agent reaches the service through its own tools); the area in front is the journal's. */
export type ActorInput = { by: 'user'; area?: string | null }
const actor = v.optional(v.strictObject({ by: v.literal('user'), area }))
const actorOf = (input: ActorInput | undefined): Actor => ({ by: 'user', area: input?.area ?? null })

type Base = { sessionId: string; actor?: ActorInput }

/** Parses `value` with `schema`: the schema checks the shape, `T` is the contract type the service takes. */
function check<T>(schema: v.GenericSchema, value: unknown): T {
  return v.parse(schema, value) as T
}

/** A validator for `Base & …`: the script id and actor first, then the call's own fields. */
function input<T extends Base>(entries: Record<string, v.GenericSchema>): (value: T) => T {
  const schema = v.strictObject({ sessionId: id, actor, ...entries })
  return (value) => check<T>(schema, value)
}

/** A change names a known type; the rest of its shape is checked where it is applied (domain/changes.ts). */
const change = v.looseObject({ type: v.picklist(Object.keys(CHANGE_TYPES) as [ScriptsChange['type'], ...ScriptsChange['type'][]]) })
const drawingFields = {
  entity: id, appearance: id, view: v.picklist(views), side: v.nullable(word(200)), instruction: v.optional(v.nullable(words)),
}
const focusSchema = v.looseObject({})

// ---- Server functions ----------------------------------------------------------------------------------

/** The installed MiniMax H3 checkpoints (with their task) and LoRAs, for the video engine's choices in /config . */
export const getScriptsVideoOptions = createServerFn({ method: 'GET' }).handler(async () => {
  const options = await (await import('~/server/video/h3-options')).h3Options()
  return { checkpoints: options.checkpoints.filter((one) => one.installed).map(({ name, title, task }) => ({ name, title, task })), loras: options.loras.map(({ name, title, trigger, nsfw }) => ({ name, title, trigger, nsfw: nsfw === true })) }
})

export const listScripts = createServerFn({ method: 'GET' }).handler(async (): Promise<ScriptsSummary[]> => (await service()).list())

export const getScriptsView = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => check<{ sessionId: string }>(v.strictObject({ sessionId: id }), value))
  .handler(async ({ data }): Promise<ScriptsView | null> => (await service()).view(data.sessionId))

/** A new script's choices: a name, its flow, take preset and canvas (the service checks the preset against the catalog and the canvas against H3). */
type CreateInput = { name: string; flow?: ScriptFlow; preset?: string; canvas?: { width: number; height: number }; actor?: ActorInput }
const pixels = v.pipe(v.number(), v.integer(), v.minValue(32), v.maxValue(8192))
export const createScripts = createServerFn({ method: 'POST' })
  .validator((value: CreateInput) => check<CreateInput>(v.strictObject({
    name: word(200), flow: v.optional(v.picklist(['shots', 'continuous'])), preset: v.optional(v.pipe(v.string(), v.minLength(1), v.maxLength(80))),
    canvas: v.optional(v.strictObject({ width: pixels, height: pixels })), actor,
  }), value))
  .handler(async ({ data }): Promise<ScriptsSession> => (await service()).create({ name: data.name, flow: data.flow, preset: data.preset, canvas: data.canvas }, actorOf(data.actor)))

/** What a new script can start on: the take presets with their steps, and the preset and canvas it starts on when none is chosen. */
export const getNewScriptsChoices = createServerFn({ method: 'GET' }).handler(async () => (await service()).newChoices())

/** Stops everything of one script: the drive, Bit's turn and every request waiting, and all its queued and running work. */
export const stopScriptsAll = createServerFn({ method: 'POST' })
  .validator(input<Base>({}))
  .handler(async ({ data }): Promise<{ stopped: number; drive: boolean }> => (await service()).stopAll(data.sessionId, actorOf(data.actor)))

export const removeScripts = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => check<{ sessionId: string }>(v.strictObject({ sessionId: id }), value))
  .handler(async ({ data }): Promise<void> => { await (await service()).remove(data.sessionId) })

export const changeScripts = createServerFn({ method: 'POST' })
  .validator(input<Base & { change: ScriptsChange }>({ change }))
  .handler(async ({ data }): Promise<ScriptsSession> => (await service()).change(data.sessionId, data.change, actorOf(data.actor)))

export const changeScriptsBatch = createServerFn({ method: 'POST' })
  .validator(input<Base & { changes: ScriptsChange[] }>({ changes: v.pipe(v.array(change), v.maxLength(500)) }))
  .handler(async ({ data }): Promise<ScriptsSession> => (await service()).changes(data.sessionId, data.changes, actorOf(data.actor)))

export const drawScripts = createServerFn({ method: 'POST' })
  .validator(input<Base & { entity: string; appearance: string; view: DrawingView; side: string | null; instruction?: string | null; redraw?: boolean }>({ ...drawingFields, redraw: v.optional(v.boolean()) }))
  .handler(async ({ data }): Promise<ScriptsItem> => {
    const { sessionId, actor: by, ...drawing } = data
    return (await service()).draw(sessionId, drawing, actorOf(by))
  })

export const editScriptsDrawing = createServerFn({ method: 'POST' })
  .validator(input<Base & { item: string; instruction: string }>({ item: id, instruction: words }))
  .handler(async ({ data }): Promise<ScriptsItem> => (await service()).editDrawing(data.sessionId, { item: data.item, instruction: data.instruction }, actorOf(data.actor)))

export const drawScriptsSheet = createServerFn({ method: 'POST' })
  .validator(input<Base & { entity: string; appearance?: string | null }>({ entity: id, appearance: v.optional(v.nullable(id)) }))
  .handler(async ({ data }): Promise<ScriptsItem[]> => (await service()).drawSheet(data.sessionId, { entity: data.entity, appearance: data.appearance ?? null }, actorOf(data.actor)))

export const composeScriptsFrame = createServerFn({ method: 'POST' })
  .validator(input<Base & { shot: string; role: 'first' | 'last'; instruction?: string | null; entities?: string[] | null }>({
    shot: id, role: v.picklist(['first', 'last'] as const), instruction: v.optional(v.nullable(words)), entities: v.optional(v.nullable(v.pipe(v.array(id), v.maxLength(16)))),
  }))
  .handler(async ({ data }): Promise<ScriptsItem> => (await service()).composeFrame(data.sessionId, { shot: data.shot, role: data.role, instruction: data.instruction ?? null, entities: data.entities ?? null }, actorOf(data.actor)))

export const renderScripts = createServerFn({ method: 'POST' })
  .validator(input<Base & { shots: string[]; takes?: number }>({
    shots: v.pipe(v.array(id), v.minLength(1), v.maxLength(64)), takes: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(8))),
  }))
  .handler(async ({ data }): Promise<ScriptsItem[]> => (await service()).render(data.sessionId, { shots: data.shots, ...(data.takes === undefined ? {} : { takes: data.takes }) }, actorOf(data.actor)))

export const finishScriptsTake = createServerFn({ method: 'POST' })
  .validator(input<Base & { take: string; op: FinishOp }>({ take: id, op: v.picklist(['fps48', 'fps60', 'upscale', 'sound', 'faces'] as const) }))
  .handler(async ({ data }): Promise<ScriptsItem> => (await service()).finish(data.sessionId, { take: data.take, op: data.op }, actorOf(data.actor)))

const join = v.picklist(['cut', 'dissolve', 'dip'] as const)
export const stitchScripts = createServerFn({ method: 'POST' })
  .validator(input<Base & { film?: Partial<FilmSettings> }>({
    film: v.optional(v.strictObject({ within: v.optional(join), between: v.optional(join), overlapFrames: v.optional(v.pipe(v.number(), v.integer(), v.minValue(2), v.maxValue(96))) })),
  }))
  .handler(async ({ data }): Promise<ScriptsItem> => (await service()).stitch(data.sessionId, data.film, actorOf(data.actor)))

export const cancelScriptsItem = createServerFn({ method: 'POST' })
  .validator(input<Base & { itemId: string }>({ itemId: id }))
  .handler(async ({ data }): Promise<void> => { await (await service()).cancel(data.sessionId, data.itemId) })

export const removeScriptsItem = createServerFn({ method: 'POST' })
  .validator(input<Base & { itemId: string }>({ itemId: id }))
  .handler(async ({ data }): Promise<void> => { await (await service()).removeItem(data.sessionId, data.itemId) })

export const setScriptsFocus = createServerFn({ method: 'POST' })
  .validator(input<Base & { focus: AgentFocus }>({ focus: focusSchema }))
  .handler(async ({ data }): Promise<void> => { (await service()).setFocus(data.sessionId, data.focus) })

/** Stops the running work of every script of the workspace (also the plugin's cleanup when it is disabled). */
export const cancelScriptsWork = createServerFn({ method: 'POST' })
  .handler(async (): Promise<{ cancelled: number }> => {
    const { scriptsJobs } = await import('~/plugins/video/scripts/server/jobs')
    const cancelled = scriptsJobs.list().filter((job) => job.running).length
    const { activeWorkspace } = await import('~/server/workspaces/session')
    const active = activeWorkspace()
    if (active) await scriptsJobs.cancelAll('Stopped.', active.storeId)
    return { cancelled }
  })
