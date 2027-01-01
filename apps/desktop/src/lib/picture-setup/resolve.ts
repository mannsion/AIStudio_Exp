import { ENGINE_BOUND, SETUP_BUILT_IN, SETUP_FIELDS } from './fields'
import type { PictureSetup, PictureSetupValues, ResolvedSetup, SetupFieldId, SetupLevel, SetupLevelRef } from './types'

/**
 * Resolving a chain of setup levels (top first): each field takes the last level that sets it, else the app's built-in value.
 * A level that picks another engine than the one above starts every engine-bound field over at that level (what the levels
 * above chose belongs to their engine), before its own fields apply. Workflow parameters inherit one by one. Pure: the server
 * (runs, the agents' guides) and the editors use the same function.
 */

const FIELD_IDS = SETUP_FIELDS.map((field) => field.id)

/** A value as canonical JSON (object keys sorted), so equal values compare equal whatever order their keys were written in. */
export function canonical(value: unknown): string {
  return JSON.stringify(value ?? null, (_key, item) => item && typeof item === 'object' && !Array.isArray(item)
    ? Object.fromEntries(Object.entries(item as Record<string, unknown>).sort(([a], [b]) => a.localeCompare(b)))
    : item)
}
export const sameValue = (a: unknown, b: unknown) => canonical(a) === canonical(b)

export function resolveSetup(levels: readonly SetupLevel[], builtIn: PictureSetupValues = SETUP_BUILT_IN): ResolvedSetup {
  const values: PictureSetupValues = structuredClone(builtIn)
  const from = Object.fromEntries(FIELD_IDS.map((id) => [id, null])) as Record<SetupFieldId, SetupLevelRef | null>
  const paramsFrom: Record<string, SetupLevelRef | null> = Object.fromEntries(Object.keys(values.params).map((name) => [name, null]))
  for (const level of levels) {
    const set = level.set
    if (!set) continue
    if (set.engine !== undefined) {
      if (set.engine !== values.engine) {
        // another engine: what the levels above chose for theirs starts over here
        for (const id of ENGINE_BOUND) {
          (values as Record<SetupFieldId, unknown>)[id] = structuredClone(builtIn[id])
          from[id] = level.ref
        }
        for (const name of Object.keys(paramsFrom)) paramsFrom[name] = level.ref
        values.params = structuredClone(builtIn.params)
      }
      values.engine = set.engine
      from.engine = level.ref
    }
    for (const id of FIELD_IDS) {
      if (id === 'engine' || id === 'params' || set[id] === undefined) continue
      (values as Record<SetupFieldId, unknown>)[id] = structuredClone(set[id])
      from[id] = level.ref
    }
    if (set.params) {
      for (const [name, value] of Object.entries(set.params)) {
        values.params[name] = structuredClone(value)
        paramsFrom[name] = level.ref
      }
      from.params = level.ref
    }
  }
  return { values, from, paramsFrom }
}

/** A chain resolved down to (not including) the level `ref`: what that level inherits. */
export function inheritedAt(levels: readonly SetupLevel[], ref: Pick<SetupLevelRef, 'kind' | 'id'>, builtIn?: PictureSetupValues): ResolvedSetup {
  const at = levels.findIndex((level) => level.ref.kind === ref.kind && level.ref.id === ref.id)
  return resolveSetup(at < 0 ? levels : levels.slice(0, at), builtIn)
}

/**
 * What a level keeps of a full setup it was edited to: only what differs from what it inherits. A level on another engine than
 * the one it inherits keeps the engine and every engine-bound field that is not the built-in value (so the engine's own choices
 * stay explicit).
 */
export function ownSetup(inherited: PictureSetupValues, chosen: PictureSetupValues, builtIn: PictureSetupValues = SETUP_BUILT_IN): PictureSetup | null {
  const own: PictureSetup = {}
  const engineChanged = chosen.engine !== inherited.engine
  for (const id of FIELD_IDS) {
    if (id === 'params') continue
    const base = engineChanged && ENGINE_BOUND.has(id) ? builtIn[id] : inherited[id]
    if (id === 'engine' ? engineChanged : !sameValue(chosen[id], base)) (own as Record<SetupFieldId, unknown>)[id] = structuredClone(chosen[id])
  }
  const params: Record<string, PictureSetupValues['params'][string]> = {}
  const baseParams = engineChanged ? builtIn.params : inherited.params
  for (const [name, value] of Object.entries(chosen.params)) if (!sameValue(value, baseParams[name])) params[name] = structuredClone(value)
  if (Object.keys(params).length) own.params = params
  return Object.keys(own).length ? own : null
}

/** A level with one field set to `value`, or taken back to inherit (`undefined`); null when nothing is left. */
export function withSetupField<F extends SetupFieldId>(level: PictureSetup | null | undefined, field: F, value: PictureSetupValues[F] | undefined): PictureSetup | null {
  const next: PictureSetup = { ...level ?? {} }
  if (value === undefined) delete next[field]
  else next[field] = structuredClone(value)
  return Object.keys(next).length ? next : null
}

/** A level with one workflow parameter set, or taken back (`undefined`). */
export function withSetupParam(level: PictureSetup | null | undefined, name: string, value: PictureSetupValues['params'][string] | undefined): PictureSetup | null {
  const params = { ...level?.params ?? {} }
  if (value === undefined) delete params[name]
  else params[name] = structuredClone(value)
  const next: PictureSetup = { ...level ?? {} }
  if (Object.keys(params).length) next.params = params
  else delete next.params
  return Object.keys(next).length ? next : null
}

/**
 * A level moved to another engine (a Make session re-pinned, a folder moved to another line): its engine-bound fields go (a
 * model never crosses engines), everything else stays.
 */
export function carryOver(level: PictureSetup | null | undefined): PictureSetup | null {
  if (!level) return null
  const next: PictureSetup = {}
  for (const [id, value] of Object.entries(level) as [SetupFieldId, unknown][]) if (!ENGINE_BOUND.has(id)) (next as Record<string, unknown>)[id] = value
  return Object.keys(next).length ? next : null
}

/**
 * The levels above a place pinned to one engine (a Make line, an Image Edit board or Detail session, a LoRA Forge session,
 * look), as they apply to that engine: a level that names another engine keeps only what no engine owns (the cards, the LoRA
 * policy, the edit choice, the size), since its engine-bound fields belong to the engine it named; a level that names none (the
 * workspace's level for every engine, an engine's own level) is the place's.
 */
export function pinnedLevels(levels: readonly SetupLevel[], engine: string): SetupLevel[] {
  return levels.map((level) => {
    const set = level.set
    if (!set || set.engine === undefined) return level
    const bare = withSetupField(set, 'engine', undefined)
    return { ...level, set: set.engine === engine ? bare : carryOver(bare) }
  })
}

/** The levels with only `fields` left in each: what a place takes from the levels above it (the rest it keeps as its own). */
export function onlyFields(levels: readonly SetupLevel[], fields: readonly SetupFieldId[]): SetupLevel[] {
  return levels.map((level) => {
    if (!level.set) return level
    const kept: PictureSetup = {}
    for (const id of fields) if (level.set[id] !== undefined) (kept as Record<string, unknown>)[id] = structuredClone(level.set[id])
    return { ...level, set: Object.keys(kept).length ? kept : null }
  })
}

/** The words an editor shows for where a field comes from ("From the workspace", "App default", "Set here"). */
export function fromLabel(ref: SetupLevelRef | null, here: Pick<SetupLevelRef, 'kind' | 'id'> | null): string {
  if (!ref) return 'App default'
  if (here && ref.kind === here.kind && ref.id === here.id) return 'Set here'
  return `From ${ref.label}`
}
