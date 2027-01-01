import { publish } from '~/server/events/bus'
import { processSingleton } from '~/server/process-singleton'
import { activeFileStore, activeWorkspace, beforeWorkspaceChange } from '~/server/workspaces/session'
import type { StageExecutor } from '../contracts/runner'
import { CHARACTERS_CHANGED, CHARACTERS_LIVE, STAGE_LABELS, type Brief, type Character, type CharacterSummary, type CharactersApi, type Json, type LiveState, type NewCharacter, type StageId } from '../contracts/types'
import { newCharacter, pickBlock, removalBlock, withBrief, withoutRun } from '../domain/character'
import { createRunner, type Runner, type Workspace } from './runner'
import { stageExecutor } from './stages/index'
import { createCharactersStore, newId, validId } from './store'

/**
 * The Characters service: what the server functions, the file routes and (later) Bit's tools call. It works on the workspace open
 * for the calling tab; work captures that workspace, so it carries on when the tab opens another, and is stopped before the
 * workspace closes or changes.
 */

const runnerQueues = processSingleton('characters.runner.queues', () => new Map())
const runnerRecovered = processSingleton('characters.runner.recovered', () => new Set<string>())

export const charactersRunner: Runner = createRunner({
  executor: stageExecutor,
  publishLive: (workspaceId, state) => { publish(`workspace:${workspaceId}`, CHARACTERS_LIVE, state) },
  publishChanged: (workspaceId, change) => { publish(`workspace:${workspaceId}`, CHARACTERS_CHANGED, change) },
}, runnerQueues, runnerRecovered)

// Work writes into the open workspace: stop it before it changes or locks (one registration per process).
const registered = processSingleton('characters.before-change', () => ({ done: false }))
if (!registered.done) {
  registered.done = true
  beforeWorkspaceChange((storeId) => charactersRunner.stopWorkspace(storeId))
}

function workspace(): Workspace {
  const active = activeWorkspace()
  if (!active) throw new Error('No workspace is open.')
  return { workspaceId: active.storeId, store: createCharactersStore(activeFileStore()) }
}

async function read(space: Workspace, id: string): Promise<Character> {
  return await charactersRunner.recover(space, await space.store.get(validId(id)))
}

/** Who the journal says acted: the user, or Bit (the agent). */
const who = (by: 'user' | 'bit') => by === 'bit' ? 'agent' as const : 'user' as const

const changed = (space: Workspace, characterId: string, removed = false) => publish(`workspace:${space.workspaceId}`, CHARACTERS_CHANGED, { characterId, removed })

export const charactersService = {
  async list(): Promise<CharacterSummary[]> {
    return await workspace().store.list()
  },

  get: (id: string) => read(workspace(), id),

  async create(input: NewCharacter, by: 'user' | 'bit' = 'user'): Promise<Character> {
    const space = workspace()
    const name = input.name.trim().slice(0, 120)
    if (!name) throw new Error('Give the character a name.')
    const character = await space.store.create(newCharacter(newId(), name, input.brief, Date.now()))
    await space.store.journal(character.id, { by: who(by), action: 'character.created', args: { name } }).catch(() => {})
    changed(space, character.id)
    return character
  },

  async rename(id: string, name: string): Promise<Character> {
    const space = workspace()
    const clean = name.trim().slice(0, 120)
    if (!clean) throw new Error('Give the character a name.')
    const saved = await space.store.update(validId(id), (current) => current.name === clean ? current : { ...current, name: clean })
    await space.store.journal(id, { by: 'user', action: 'character.renamed', args: { name: clean } }).catch(() => {})
    changed(space, id)
    return saved
  },

  /** Stops its work, waits until it has ended, then deletes its folder. */
  async remove(id: string): Promise<void> {
    const space = workspace()
    validId(id)
    await charactersRunner.stop(space.store.key, id)
    await space.store.remove(id)
    charactersRunner.forget(space.store.key, id)
    changed(space, id, true)
  },

  async setBrief(id: string, patch: Partial<Brief>, by: 'user' | 'bit' = 'user'): Promise<Character> {
    const space = workspace()
    const saved = await space.store.update(validId(id), (current) => ({ ...current, brief: withBrief(current.brief, patch) }))
    await space.store.journal(id, { by: who(by), action: 'character.brief', args: patch as Record<string, Json> }).catch(() => {})
    changed(space, id)
    return saved
  },

  async run(id: string, stage: StageId, params?: Record<string, Json>, through?: StageId, by: 'user' | 'bit' = 'user', motions?: Record<string, Json>[]): Promise<{ runIds: string[] }> {
    const space = workspace()
    await read(space, id)
    return await charactersRunner.enqueue(space, id, stage, { params, through, by, motions })
  },

  /** A run of `stage` whose work is `executor` (a brought-in file): queued like any other, shown like any other. */
  async runWith(id: string, stage: StageId, executor: StageExecutor, params: Record<string, Json> = {}): Promise<{ runId: string }> {
    const space = workspace()
    await read(space, id)
    const { runIds } = await charactersRunner.enqueue(space, id, stage, { params, executor })
    return { runId: runIds[0] }
  },

  async cancel(id: string, runId?: string): Promise<void> {
    await charactersRunner.cancel(workspace(), validId(id), runId)
  },

  async pick(id: string, stage: StageId, runId: string, by: 'user' | 'bit' = 'user'): Promise<Character> {
    const space = workspace()
    const saved = await space.store.update(validId(id), (current) => {
      const blocked = pickBlock(current, stage, runId)
      if (blocked) throw new Error(blocked)
      return current.stages[stage].picked === runId ? current : { ...current, stages: { ...current.stages, [stage]: { ...current.stages[stage], picked: runId } } }
    })
    await space.store.journal(id, { by: who(by), action: 'run.picked', target: runId, args: { stage } }).catch(() => {})
    changed(space, id)
    return saved
  },

  async removeRun(id: string, stage: StageId, runId: string, by: 'user' | 'bit' = 'user'): Promise<Character> {
    const space = workspace()
    const saved = await space.store.update(validId(id), (current) => {
      const blocked = removalBlock(current, stage, runId)
      if (blocked) throw new Error(blocked)
      return withoutRun(current, stage, runId)
    })
    await space.store.removeRunFolder(id, stage, validId(runId, 'run'))
    await space.store.journal(id, { by: who(by), action: 'run.removed', target: runId, args: { stage: STAGE_LABELS[stage] } }).catch(() => {})
    changed(space, id)
    return saved
  },

  async live(id: string): Promise<LiveState> {
    return charactersRunner.live(workspace().store.key, validId(id))
  },

  /** Stops everything the open workspace runs (the plugin's cleanup when it is turned off). */
  async stopAll(): Promise<void> {
    const active = activeWorkspace()
    if (active) await charactersRunner.stopWorkspace(active.storeId)
  },

  /** The open workspace's store, for the file routes. */
  store: () => workspace().store,
} satisfies CharactersApi & Record<string, unknown>
