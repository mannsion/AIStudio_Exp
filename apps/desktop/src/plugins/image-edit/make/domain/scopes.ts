import type { ImageInferenceConfig } from '~/lib/image-inference/config'
import {
  builtInOn, carryOver as carryEngineBound, inferenceConfigOf as pictureInferenceConfig, resolveSetup, sameValue, SETUP_BUILT_IN, SETUP_FIELDS as PICTURE_FIELDS, withSetupField,
  type PictureSetupValues, type SetupFieldId, type SetupLevel, type SetupLevelRef,
} from '~/lib/picture-setup'
import type {
  ImageFolder, ImageLibrary, InheritedRule, ResolvedScopeConfig, ScopeConfig, ScopeRef, ScopeRules, ScopeSetup, SessionRule, SetupField,
} from '~/plugins/image-edit/make/contracts/types'

/**
 * Scopes: how a session's image setup and rules come together. The workspace's picture levels come first (for all engines,
 * then the engine's own: the user's presets per engine), then every folder the session sits in (outermost first), then the
 * session. Each level sets some setup fields and rules; a field a level leaves out comes from the level above, and one no
 * level sets is the engine's built-in value (`BUILT_IN`). The engine is a field like the others: the nearest level that sets
 * it decides, and a level that picks another engine starts the engine-bound fields over (the picture-setup core). Rules add up
 * from the outermost folder down, each level able to turn off rules it inherits for itself and everything below it. Pure,
 * shared by the server (runs, the agents) and the UI.
 */

/** The fields a Make scope keeps: every picture-setup field but the preset, which the model's family decides. */
export const SETUP_FIELDS: readonly SetupField[] = PICTURE_FIELDS.map((field) => field.id).filter((id): id is SetupField => id !== 'preset')

/** A scope's fields of picture-setup values, copied. */
function scopeValuesOf(values: PictureSetupValues): ResolvedScopeConfig {
  const out: Record<string, unknown> = {}
  for (const field of SETUP_FIELDS) out[field] = structuredClone(values[field])
  return out as ResolvedScopeConfig
}

/** Which level each field came from; a field no level sets has none. */
function sourcesOf(from: Partial<Record<SetupFieldId, SetupLevelRef | null>>): Partial<Record<SetupField, SetupLevelRef>> {
  const sources: Partial<Record<SetupField, SetupLevelRef>> = {}
  for (const field of SETUP_FIELDS) {
    const ref = from[field]
    if (ref) sources[field] = ref
  }
  return sources
}

/** A field no level sets: no LoRAs, the engine's standard VAE, the preset's clip skip and steps, the engine's default second pass and face pass, edits with the generation setup, Auto size, the agent's full cards with LoRAs at its choice, no workflow parameters. */
export const BUILT_IN: ResolvedScopeConfig = scopeValuesOf(SETUP_BUILT_IN)

export function emptyLibrary(): ImageLibrary {
  return { schemaVersion: 1, kind: 'image-library', revision: 0, folders: [] }
}

/** One level of a scope's chain: what it sets, its rules and the inherited rules it turns off. */
export type ScopeLevel = { ref: ScopeRef; config: ScopeConfig; rules: SessionRule[]; hiddenRules: string[] }

/** A folder and the folders it is in, outermost first (empty for null); stops at a missing parent or a loop. */
export function folderPath(library: ImageLibrary, folderId: string | null): ImageFolder[] {
  const path: ImageFolder[] = []
  let current = folderId ? library.folders.find((folder) => folder.id === folderId) : undefined
  while (current && !path.includes(current)) {
    path.unshift(current)
    const parent: string | null = current.parent
    current = parent ? library.folders.find((folder) => folder.id === parent) : undefined
  }
  return path
}

/** Every folder inside this one, at any depth (not itself). */
export function folderDescendants(library: ImageLibrary, folderId: string): ImageFolder[] {
  const found: ImageFolder[] = []
  const queue = [folderId]
  while (queue.length) {
    const parent = queue.shift()!
    for (const folder of library.folders) {
      if (folder.parent === parent && folder.id !== folderId && !found.includes(folder)) { found.push(folder); queue.push(folder.id) }
    }
  }
  return found
}

/** The folders directly at `parent` (null: the root), by name. */
export function childFolders(library: ImageLibrary, parent: string | null): ImageFolder[] {
  return library.folders.filter((folder) => folder.parent === parent).sort((a, b) => a.name.localeCompare(b.name))
}

/** Whether a folder may move into `parent` (null: the root): the parent exists and is neither the folder itself nor inside it. Null when it may, else why not. */
export function folderMoveProblem(library: ImageLibrary, folderId: string, parent: string | null): string | null {
  const folder = library.folders.find((item) => item.id === folderId)
  if (!folder) return 'That folder no longer exists.'
  if (!parent) return null
  const target = library.folders.find((item) => item.id === parent)
  if (!target) return 'The folder to move it into no longer exists.'
  if (target.id === folder.id || folderDescendants(library, folder.id).some((item) => item.id === target.id)) return 'A folder cannot move into itself or into a folder inside it.'
  return null
}

/** The levels above a scope in `folder` (null: the root), top first: every folder from the outermost down to `folder` itself. A folder's own levels above it are `levelsAbove(library, folder.parent)`. */
export function levelsAbove(library: ImageLibrary, folder: string | null): ScopeLevel[] {
  return folderPath(library, folder).map((item): ScopeLevel => ({ ref: { kind: 'folder', id: item.id, label: item.name }, config: item.config, rules: item.rules, hiddenRules: item.hiddenRules }))
}

/** A scope as a picture-setup level: the same ref, and the fields its config sets (undefined left out, null kept). */
export const setupLevelOf = (level: Pick<ScopeLevel, 'ref' | 'config'>): SetupLevel => ({ ref: { ...level.ref }, set: level.config })

/** The levels' setup merged top to bottom over the built-in values, and the level each field came from. (A level that sets nothing passes nothing down.) */
export function mergeLevels(levels: readonly Pick<ScopeLevel, 'ref' | 'config'>[]): { value: ResolvedScopeConfig; sources: Partial<Record<SetupField, SetupLevelRef>> } {
  const resolved = resolveSetup(levels.map(setupLevelOf))
  return { value: scopeValuesOf(resolved.values), sources: sourcesOf(resolved.from) }
}

/** The engine in effect over these levels: the last one that sets it, else `fallback`. */
export function engineOf(levels: readonly SetupLevel[], fallback: string): string {
  let engine = fallback
  for (const level of levels) if (level.set?.engine !== undefined) engine = level.set.engine
  return engine
}

/**
 * The levels as they apply on `engine`: a level whose own engine (its own, else the one it inherits from the levels above,
 * starting at `from`; null: the target's) is another keeps only what no engine owns, since its engine-bound fields belong to
 * that engine. No level carries an `engine` afterwards.
 */
function levelsOn(levels: readonly SetupLevel[], engine: string, from: string | null): SetupLevel[] {
  let running = from
  return levels.map((level) => {
    const set = level.set
    if (!set) return level
    if (set.engine !== undefined) running = set.engine
    const bare = withSetupField(set, 'engine', undefined)
    return running === null || running === engine ? { ...level, set: bare } : { ...level, set: carryEngineBound(bare) }
  })
}

/**
 * A scope's setup on an engine (`input.engine`, else its own, else the one it inherits): what the levels above give it, what
 * it sets itself, and the result. `workspace` are the workspace's picture levels for that engine (`workspacePictureLevels`);
 * they sit above the folders, and the engine's built-in values are under all of them. `inherited.engine` is the engine the
 * levels above choose (`inheritedEngine`) and `sources.engine` the level that chose it.
 */
export function scopeSetup(input: { above: readonly ScopeLevel[]; own: ScopeConfig; workspace: readonly SetupLevel[]; inheritedEngine: string; engine?: string }): ScopeSetup {
  const { above, own, workspace, inheritedEngine } = input
  const engine = input.engine ?? own.engine ?? inheritedEngine
  const builtIn = builtInOn(engine)
  const folders = above.map(setupLevelOf)
  const chain: SetupLevel[] = [...levelsOn(workspace, engine, null), ...levelsOn(folders, engine, inheritedEngine)]
  const inherited = resolveSetup(chain, builtIn)
  // the scope's own level: its ref is never read, only what it sets; resolved on another engine than its own (engineInference,
  // a switch being worked out), its engine-bound fields belong to its own engine and stay behind
  const { engine: _engine, ...ownWithoutEngine } = own
  const ownSet = (own.engine ?? inheritedEngine) === engine ? ownWithoutEngine : carryEngineBound(ownWithoutEngine) ?? {}
  const effective = resolveSetup([...chain, { ref: { kind: 'session', id: '', label: '' }, set: ownSet }], builtIn)
  const sources = sourcesOf(inherited.from)
  const chooser = [...workspace, ...folders].reverse().find((level) => level.set?.engine !== undefined)
  if (chooser) sources.engine = chooser.ref
  else delete sources.engine
  return {
    engine,
    inheritedEngine,
    chain: chain.map((level) => level.ref),
    own,
    inherited: { ...scopeValuesOf(inherited.values), engine: inheritedEngine },
    sources,
    effective: { ...scopeValuesOf(effective.values), engine },
  }
}

/**
 * What a scope keeps as its own from a complete draft (the /config dialog's, or an agent's change): the engine when it differs
 * from the one it inherits, and the fields that differ from what it inherits (resolve the setup with `engine: draft.engine`
 * first). A field equal to the inherited value is inherited, so it follows later changes above it.
 */
export function ownOverrides(draft: ResolvedScopeConfig, setup: Pick<ScopeSetup, 'inherited' | 'inheritedEngine'>): ScopeConfig {
  const own: Partial<Record<SetupField, unknown>> = {}
  for (const field of SETUP_FIELDS) {
    if (field === 'engine') {
      if (draft.engine !== setup.inheritedEngine) own.engine = draft.engine
      continue
    }
    if (!sameValue(draft[field], setup.inherited[field])) own[field] = structuredClone(draft[field])
  }
  // a draft's LoRA strengths are already settled: mark them so a typed 1 is kept
  if (own.loras) (own as Record<string, unknown>).loraStrengthFollows = true
  return own as ScopeConfig
}

/** Whether two setups are the same. */
export const sameSetup = (a: Partial<ResolvedScopeConfig>, b: Partial<ResolvedScopeConfig>) => sameValue(a, b)

/**
 * A scope's rules: walking down from the outermost folder, each level drops the inherited rules it turns off and puts its
 * own before the rest (the nearer level's rules first). The scope's own `hidden` ids mark inherited rules it turned off;
 * what applies is its own rules, then the inherited ones it kept.
 */
export function scopeRules(above: readonly ScopeLevel[], own: readonly SessionRule[], hidden: readonly string[]): ScopeRules {
  let carried: (SessionRule & { from: ScopeRef })[] = []
  for (const level of above) {
    const off = new Set(level.hiddenRules)
    carried = [...level.rules.map((rule) => ({ ...rule, from: level.ref })), ...carried.filter((rule) => !off.has(rule.id))]
  }
  const off = new Set(hidden)
  const inherited: InheritedRule[] = carried.map((rule) => ({ ...rule, hidden: off.has(rule.id) }))
  return {
    own: [...own],
    inherited,
    hidden: [...off].filter((id) => carried.some((rule) => rule.id === id)),
    effective: [...own.map((rule) => ({ ...rule, from: null })), ...inherited.filter((rule) => !rule.hidden).map(({ hidden: _hidden, ...rule }) => rule)],
  }
}

/** The config a session's runs use: its resolved setup (`model` replaces an empty model, e.g. the engine's default), agent fields included (`inferenceConfigOf` of the picture-setup core). The preset is the model family's, never a scope's. */
export function inferenceConfigOf(resolved: ResolvedScopeConfig, model?: string): ImageInferenceConfig {
  return pictureInferenceConfig({ ...resolved, preset: null, loraStrengthFollows: true, model: model ?? resolved.model } as PictureSetupValues)
}
