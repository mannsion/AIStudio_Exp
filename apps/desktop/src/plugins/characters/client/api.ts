import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import type { AgentFocus } from '~/lib/agents/focus'
import { withTabSession } from '~/lib/session/tab-session'
import { STAGES, type Brief, type CharactersApi, type FileRef, type Json, type StageId } from '../contracts/types'

/**
 * The Characters plugin's server functions, bound one to one to `CharactersApi` (contracts/types.ts). Each validates its input and
 * calls the one service (server/service.ts); a stage's params are checked there against domain/params.
 */
const service = async () => (await import('~/plugins/characters/server/service')).charactersService

const idSchema = v.pipe(v.string(), v.regex(/^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$/))
const stageSchema = v.picklist(STAGES)
const nameSchema = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120))
const briefSchema = v.strictObject({
  description: v.optional(v.pipe(v.string(), v.maxLength(8000))),
  heightCm: v.optional(v.pipe(v.number(), v.minValue(30), v.maxValue(400))),
  // every character is an adult: a brief that says otherwise is refused
  adult: v.optional(v.literal(true)),
  style: v.optional(v.pipe(v.string(), v.maxLength(400))),
  engine: v.optional(v.pipe(v.string(), v.maxLength(80))),
  plan: v.optional(v.literal('human')),
})
const paramsSchema = v.record(v.pipe(v.string(), v.maxLength(80)), v.custom<Json>(() => true))

export const listCharacters = createServerFn({ method: 'GET' }).handler(async () => (await service()).list())

export const getCharacter = createServerFn({ method: 'POST' })
  .validator((value: { id: string }) => v.parse(v.strictObject({ id: idSchema }), value))
  .handler(async ({ data }) => (await service()).get(data.id))

export const createCharacter = createServerFn({ method: 'POST' })
  .validator((value: { name: string; brief: Partial<Brief> }) => v.parse(v.strictObject({ name: nameSchema, brief: briefSchema }), value))
  .handler(async ({ data }) => (await service()).create(data))

export const renameCharacter = createServerFn({ method: 'POST' })
  .validator((value: { id: string; name: string }) => v.parse(v.strictObject({ id: idSchema, name: nameSchema }), value))
  .handler(async ({ data }) => (await service()).rename(data.id, data.name))

export const removeCharacter = createServerFn({ method: 'POST' })
  .validator((value: { id: string }) => v.parse(v.strictObject({ id: idSchema }), value))
  .handler(async ({ data }) => { await (await service()).remove(data.id) })

export const setCharacterBrief = createServerFn({ method: 'POST' })
  .validator((value: { id: string; patch: Partial<Brief> }) => v.parse(v.strictObject({ id: idSchema, patch: briefSchema }), value))
  .handler(async ({ data }) => (await service()).setBrief(data.id, data.patch))

export const runCharacterStage = createServerFn({ method: 'POST' })
  .validator((value: { id: string; stage: StageId; params?: Record<string, Json>; through?: StageId }) =>
    v.parse(v.strictObject({ id: idSchema, stage: stageSchema, params: v.optional(paramsSchema), through: v.optional(stageSchema) }), value))
  .handler(async ({ data }) => (await service()).run(data.id, data.stage, data.params, data.through))

/** Stopping work stays available past the setup gate (the manifest's cleanup). */
export const cancelCharacterWork = createServerFn({ method: 'POST' })
  .validator((value: { id: string; runId?: string }) => v.parse(v.strictObject({ id: idSchema, runId: v.optional(idSchema) }), value))
  .handler(async ({ data }) => { await (await service()).cancel(data.id, data.runId) })

/** Stops everything the open workspace's characters run (the plugin's cleanup when it is turned off). */
export const stopAllCharacterWork = createServerFn({ method: 'POST' }).handler(async () => { await (await service()).stopAll() })

export const pickCharacterRun = createServerFn({ method: 'POST' })
  .validator((value: { id: string; stage: StageId; runId: string }) => v.parse(v.strictObject({ id: idSchema, stage: stageSchema, runId: idSchema }), value))
  .handler(async ({ data }) => (await service()).pick(data.id, data.stage, data.runId))

export const removeCharacterRun = createServerFn({ method: 'POST' })
  .validator((value: { id: string; stage: StageId; runId: string }) => v.parse(v.strictObject({ id: idSchema, stage: stageSchema, runId: idSchema }), value))
  .handler(async ({ data }) => (await service()).removeRun(data.id, data.stage, data.runId))

export const getCharacterLive = createServerFn({ method: 'POST' })
  .validator((value: { id: string }) => v.parse(v.strictObject({ id: idSchema }), value))
  .handler(async ({ data }) => (await service()).live(data.id))

/** Where the user is, for Bit's one conversation (the subject is the workspace): the Characters page, or one character's studio. Kept in memory on the server, read at every step of a turn. */
export const setCharactersFocus = createServerFn({ method: 'POST' })
  .validator((value: { workspaceId: string; focus: AgentFocus }) => v.parse(v.strictObject({ workspaceId: v.pipe(v.string(), v.uuid()), focus: v.looseObject({}) }), value) as { workspaceId: string; focus: AgentFocus })
  .handler(async ({ data }): Promise<void> => { (await import('~/server/agents/focus')).setAgentFocus('characters-library', data.workspaceId, data.focus) })

export const charactersApi: CharactersApi = {
  list: () => listCharacters(),
  get: (id) => getCharacter({ data: { id } }),
  create: (input) => createCharacter({ data: { name: input.name, brief: input.brief } }),
  rename: (id, name) => renameCharacter({ data: { id, name } }),
  remove: (id) => removeCharacter({ data: { id } }),
  setBrief: (id, patch) => setCharacterBrief({ data: { id, patch } }),
  run: (id, stage, params, through) => runCharacterStage({ data: { id, stage, ...params ? { params } : {}, ...through ? { through } : {} } }),
  cancel: (id, runId) => cancelCharacterWork({ data: { id, ...runId ? { runId } : {} } }),
  pick: (id, stage, runId) => pickCharacterRun({ data: { id, stage, runId } }),
  removeRun: (id, stage, runId) => removeCharacterRun({ data: { id, stage, runId } }),
  live: (id) => getCharacterLive({ data: { id } }),
}

const segment = encodeURIComponent

/** A run's file as a URL the browser loads by itself (viewer, `<img>`), carrying this tab's session. */
export function fileUrl(ref: FileRef): string {
  const path = ref.path.split('/').map(segment).join('/')
  return withTabSession(`/api/characters/${segment(ref.characterId)}/files/${ref.stage}/${segment(ref.runId)}/${path}`)
}

/** Brings a sculpt (a GLB) in as a new sculpt run; its mold is made from it at once, visibly, as the run's next step. */
export async function importSculpt(characterId: string, file: File): Promise<{ runId: string }> {
  const response = await fetch(withTabSession(`/api/characters/${segment(characterId)}/sculpt`), {
    method: 'POST', headers: { 'content-type': file.type || 'model/gltf-binary', 'x-file-name': encodeURIComponent(file.name.slice(0, 120)) }, body: file,
  })
  if (!response.ok) throw new Error((await response.text().catch(() => '')).trim() || `The sculpt could not be brought in (${response.status}).`)
  return await response.json() as { runId: string }
}
