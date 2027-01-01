import { KIND_VIEWS } from '../contracts/types'
import type { Appearance, Camera, CameraAngle, CameraHeight, CameraMove, Drive, DriveScope, Entity, EntityKind, EntityState, Framing, HandState, PropCondition, Scene, SceneConditions, ScriptsChange, ScriptsSession, ScriptsSettings, Shot, ShotEvent, ShotModel, Verb, Wetness, Zone, LoraChoice } from '../contracts/types'
import { CONTENTS, COVERS, RAIN, SPACES, SURFACES, TEMPERATURE, WETNESS, WIND } from './conditions'
import { defaultCamera, newAppearance, newEntity, newScene, newShot } from './defaults'
import { entitySetups, jobSetups, PICTURE_JOBS } from './pictures'
import { normalizeTags } from './tags'
import type { JobSetups, PictureJob } from '../contracts/types'

/**
 * Applies one change to a script (what the page's controls and Bit's tools send): merges it, checks it and keeps the session
 * consistent with itself. Pure; the store raises the revision. A change that is out of bounds throws one plain sentence the page
 * and the agent show as it is; a change that alters nothing hands back the very same session. A shot's `rev` rises when something
 * its render reads changes, so the takes made before it read as stale. Events that name a removed entity stay: the rules engine
 * (domain/state.ts) reports them, it is not this file's job to guess what they meant.
 */

export type ChangeContext = {
  now: number
  id: () => string
  /** The most frames the video engine's card runs well (`videoLimits()`): a shot's seconds are kept within it. */
  maxFrames?: number
}

/** The most seconds a shot may run on the card (undefined: no card limit known). */
const cardSeconds = (maxFrames: number | undefined): number | undefined => maxFrames && maxFrames > 0 ? maxFrames / 24 : undefined

const fail = (message: string): never => { throw new Error(message) }

/** A character's age in whole years (0 to 150), null when not stated; only a character has one. Undefined: not given. */
function ageOf(value: unknown, kind: string): number | null | undefined {
  if (value === undefined) return undefined
  if (value === null || value === '') return null
  if (kind !== 'character') return fail('Only a character has an age.')
  const years = typeof value === 'string' ? Number(value.trim()) : value
  if (typeof years !== 'number' || !Number.isFinite(years) || years < 0 || years > 150) return fail('An age is a number of years from 0 to 150.')
  return Math.floor(years)
}
const isObject = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value)

const ID = /^[A-Za-z0-9][\w-]{0,79}$/
/** An id given by the caller, else a fresh one. */
const idOr = (value: unknown, what: string, make: () => string): string =>
  value === undefined || value === null || value === '' ? make() : typeof value === 'string' && ID.test(value) ? value : fail(`${what} needs an id of letters, digits, - and _ (at most 80).`)
/** Text kept as typed (long fields are edited live: trimming would eat the space just typed), within `max` characters. */
const text = (value: unknown, what: string, max: number): string => typeof value !== 'string' ? fail(`${what} must be text.`) : value.length > max ? fail(`${what} is at most ${max} characters.`) : value
/** Text or nothing: null, undefined and an empty string are all none. */
const textOrNull = (value: unknown, what: string, max: number): string | null => value === null || value === undefined || value === '' ? null : text(value, what, max)
/** A name: trimmed, 1 to `max` characters. */
function named(value: unknown, what: string, max: number): string {
  if (typeof value !== 'string') return fail(`${what} must be text.`)
  const trimmed = value.trim()
  return !trimmed ? fail(`${what} cannot be empty.`) : trimmed.length > max ? fail(`${what} is at most ${max} characters.`) : trimmed
}
const finite = (value: unknown, what: string): number => typeof value === 'number' && Number.isFinite(value) ? value : fail(`${what} must be a number.`)
const within = (value: unknown, what: string, min: number, max: number): number => { const n = finite(value, what); return n >= min && n <= max ? n : fail(`${what} must be between ${min} and ${max}.`) }
const flag = (value: unknown, what: string): boolean => typeof value === 'boolean' ? value : fail(`${what} is on or off.`)
const oneOf = <T extends string>(value: unknown, options: readonly T[], what: string): T => options.find((option) => option === value) ?? fail(`${what} is one of ${options.join(', ')}.`)
/** The patch without the keys it leaves undefined (a missing key keeps the value). */
const defined = <T extends object>(patch: T): Partial<T> => Object.fromEntries(Object.entries(patch).filter(([, value]) => value !== undefined)) as Partial<T>

const NAME_MAX = 80
const LONG_TEXT = 50_000
// tags are stored as the booru writes them: a sentence, a chat reply or a paragraph pasted as tags becomes nothing, never a prompt
const tagText = (value: unknown, what: string): string => normalizeTags(text(typeof value === 'string' ? value.trim() : value, what, 2000))
const FRAME_SCALE = 1000
const MEMORY_TEXT = 400
const MEMORY_ITEMS = 80
/** The most scenes an outline holds. */
const OUTLINE_SCENES = 200
/** A stated size: a whole number from 1, else not stated. */
const askedCount = (value: unknown): number | null => typeof value === 'number' && Number.isFinite(value) && value >= 1 ? Math.min(100_000, Math.round(value)) : null

// ---- names and lookups ---------------------------------------------------------------------------------------------

const find = <T extends { id: string }>(items: readonly T[], id: string, what: string): T => items.find((item) => item.id === id) ?? fail(`There is no ${what} with the id "${id}".`)
const without = <T extends { id: string }>(items: readonly T[], id: string): T[] => items.filter((item) => item.id !== id)

/** The same name in the script's other words: trimmed, no leading @, any case. */
const nameKey = (name: string): string => name.trim().replace(/^@/, '').trim().toLowerCase()

/** The entity the script calls `name` (case-insensitive, a leading @ ignored), or null. */
export function entityByName(session: ScriptsSession, name: string): Entity | null {
  const key = nameKey(name)
  return key ? session.entities.find((entity) => nameKey(entity.name) === key) ?? null : null
}

/** A World name: it is written into prose as @Name, so it cannot hold the characters that would break that, and no two entities share one. */
function freeName(session: ScriptsSession, value: unknown, exceptId: string | null): string {
  const name = named(value, 'A name', NAME_MAX)
  if (/[@{}\n\r]/.test(name)) fail('A name cannot hold @, braces or line breaks.')
  const other = session.entities.find((entity) => entity.id !== exceptId && nameKey(entity.name) === nameKey(name))
  return other ? fail(`"${other.name}" is already the name of a ${other.kind}.`) : name
}

function ensureEntities(session: ScriptsSession, ids: readonly unknown[], what: string): string[] {
  return [...new Set(ids.map((id) => typeof id === 'string' && session.entities.some((entity) => entity.id === id) ? id : fail(`${what} names an entity that is not in the World.`)))]
}

// ---- stable comparison ------------------------------------------------------------------------------------------------

/** A value as JSON with its keys in order, so two values that say the same compare equal whatever order they were built in. */
function stable(value: unknown, skip: string | null = null): string {
  if (Array.isArray(value)) return `[${value.map((item) => stable(item, skip)).join(',')}]`
  if (isObject(value)) return `{${Object.keys(value).filter((key) => key !== skip).sort().map((key) => `${JSON.stringify(key)}:${stable(value[key], skip)}`).join(',')}}`
  return JSON.stringify(value) ?? 'null'
}

/** What a render reads of a shot: when it changes the shot's revision rises. */
const renderKey = (shot: Shot): string => stable([shot.events, shot.camera, shot.seconds, shot.model, shot.continues, shot.fresh ?? false, shot.pins, shot.promptOverride, shot.scene, shot.sound ?? '', shot.pictureLoras ?? [], shot.videoLoras ?? []])

/** A shot's LoRAs: each a loader name, a strength from -4 to 4 and up to a few trigger words; absent or an empty list: none. */
function lorasOf(raw: unknown, what: string): LoraChoice[] | undefined {
  if (raw === undefined || raw === null) return undefined
  if (!Array.isArray(raw)) return fail(`${what} are a list of LoRAs.`)
  if (raw.length > 12) return fail(`${what} are 12 LoRAs at most.`)
  const out: LoraChoice[] = []
  for (const one of raw) {
    if (!isObject(one)) return fail(`Each of ${what.toLowerCase()} is a name and a strength.`)
    const name = named(one.name, 'A LoRA', 300)
    if (out.some((other) => other.name === name)) continue
    const triggers = one.triggers === undefined || one.triggers === null ? [] : Array.isArray(one.triggers) ? one.triggers.slice(0, 8).map((word: unknown) => text(word, 'A trigger word', 120).trim()).filter(Boolean) : fail('Trigger words are a list.')
    out.push({ name, strength: within(one.strength ?? 0.8, 'A LoRA strength', -4, 4), ...(triggers.length ? { triggers } : {}), ...(one.adult === true ? { adult: true } : {}) })
  }
  return out
}

/**
 * A level's own picture setups by job as a patch states them: an object of `draw`, `edit` and `bare` (null or absent: the job inherits),
 * each a picture setup (an object of the fields it changes: an engine name at most NAME_MAX, the rest as the editor wrote them); only a
 * character has bare references. What a patch leaves out keeps the level's current setups, so one job is changed on its own.
 */
function jobSetupsOf(raw: unknown, current: JobSetups, what: string, kind: EntityKind | 'script'): JobSetups | undefined {
  if (raw === null) return undefined
  if (!isObject(raw)) return fail(`${what} are the picture setups of drawing, editing and bare references.`)
  const next: JobSetups = { ...current }
  for (const job of Object.keys(raw)) {
    if (!PICTURE_JOBS.includes(job as PictureJob)) return fail(`${what} are the picture setups of drawing, editing and bare references, not "${job}".`)
    const set = raw[job]
    if (set === null || set === undefined) { delete next[job as PictureJob]; continue }
    if (job === 'bare' && kind !== 'script' && kind !== 'character') return fail('Only a character has bare references.')
    if (!isObject(set)) return fail(`The ${job} setup is an object of the fields it sets.`)
    if (set.engine !== undefined) named(set.engine, `The ${job} engine`, NAME_MAX)
    if (set.model !== undefined && typeof set.model !== 'string') return fail(`The ${job} model is a name.`)
    if (set.loras !== undefined && !Array.isArray(set.loras)) return fail(`The ${job} LoRAs are a list.`)
    next[job as PictureJob] = structuredClone(set) as JobSetups[PictureJob]
  }
  return PICTURE_JOBS.some((job) => next[job]) ? next : {}
}

/** `next` stamped `now` when it differs from `previous`, else `previous` itself. */
function stamped<T extends { updatedAt: number }>(previous: T, next: T, now: number): T {
  return stable(previous, 'updatedAt') === stable(next, 'updatedAt') ? previous : { ...next, updatedAt: now }
}

// ---- shots: events, camera, pins -------------------------------------------------------------------------------------

const VERBS: Record<Verb, true> = {
  'pick-up': true, 'set-down': true, 'hand-to': true, 'let-go': true, touch: true, 'rest-on': true,
  sit: true, stand: true, 'lie-down': true, kneel: true, crouch: true, 'walk-to': true, 'run-to': true, stop: true,
  'turn-to': true, 'look-at': true, 'put-on': true, 'take-off': true, open: true, close: true, enter: true, leave: true, express: true, other: true,
}
const ANGLES: readonly CameraAngle[] = ['front', 'three-quarter', 'side', 'back', 'over-shoulder', 'top', 'low']
const HEIGHTS: readonly CameraHeight[] = ['low', 'eye', 'high']
const FRAMINGS: readonly Framing[] = ['wide', 'full', 'medium', 'close', 'extreme-close']
const MOVES: readonly CameraMove[] = ['static', 'pan-left', 'pan-right', 'tilt-up', 'tilt-down', 'push-in', 'pull-out', 'track-left', 'track-right', 'orbit', 'handheld']
const MODELS: readonly ShotModel[] = ['auto', 'references', 'frames']
type ActionChanges = NonNullable<Extract<ShotEvent, { kind: 'action' }>['changes']>
const KINDS: readonly EntityKind[] = ['character', 'outfit', 'object', 'place']
const SCOPES: readonly DriveScope[] = ['story', 'world', 'drawings', 'takes']

/** A shot's events as given, every one with an id of its own and the fields of its kind. */
function eventsOf(value: unknown, id: () => string): ShotEvent[] {
  if (!Array.isArray(value)) return fail('A shot\'s events are a list.')
  const seen = new Set<string>()
  return value.map((raw: unknown): ShotEvent => {
    if (!isObject(raw)) return fail('An event is an action or a line.')
    const eventId = idOr(raw.id, 'An event', id)
    if (seen.has(eventId)) fail(`Two events of a shot have the id "${eventId}".`)
    seen.add(eventId)
    if (raw.kind === 'line') return { kind: 'line', id: eventId, speaker: named(raw.speaker, 'A line\'s speaker', 200), text: text(raw.text ?? '', 'A line', 5000), how: text(raw.how ?? '', 'A line\'s delivery', 500) }
    if (raw.kind !== 'action') return fail('An event is an action or a line.')
    if (typeof raw.verb !== 'string' || !Object.hasOwn(VERBS, raw.verb)) return fail(`"${String(raw.verb)}" is not a verb an action can have.`)
    return {
      kind: 'action', id: eventId, subject: named(raw.subject, 'An action\'s subject', 200), verb: raw.verb as Verb,
      object: textOrNull(raw.object, 'An action\'s object', 200), to: textOrNull(raw.to, 'Where an action goes', 200),
      hand: raw.hand === null || raw.hand === undefined ? null : oneOf(raw.hand, ['left', 'right', 'both'] as const, 'The hand'),
      text: text(raw.text ?? '', 'An action\'s sentence', 5000),
      changes: isObject(raw.changes) ? raw.changes as ActionChanges : null,
    }
  })
}

/** A camera as given over the one it had (a patch may name only the fields it changes). */
function cameraFrom(session: ScriptsSession, raw: unknown, current: Camera): Camera {
  if (!isObject(raw)) return fail('A camera is an angle, a height, a framing and a move.')
  const merged = { ...current, ...defined(raw) } as Camera
  return {
    angle: oneOf(merged.angle, ANGLES, 'The camera\'s angle'),
    height: oneOf(merged.height, HEIGHTS, 'The camera\'s height'),
    framing: oneOf(merged.framing, FRAMINGS, 'The camera\'s framing'),
    move: oneOf(merged.move, MOVES, 'The camera\'s move'),
    side: textOrNull(merged.side, 'The camera\'s side', 200),
    subject: merged.subject === null || merged.subject === undefined || merged.subject === '' ? null : ensureEntities(session, [merged.subject], 'The camera')[0]!,
  }
}

function pinsFrom(raw: unknown, current: Shot['pins']): Shot['pins'] {
  if (!isObject(raw)) return fail('Pins are a first frame, a last frame and reference items, each optional.')
  const merged = { ...current, ...defined(raw) } as Shot['pins']
  const references = merged.references === null || merged.references === undefined ? null
    : Array.isArray(merged.references) ? [...new Set(merged.references.map((item: unknown) => named(item, 'A pinned reference', 200)))] : fail('Pinned references are a list of items.')
  return { first: textOrNull(merged.first, 'The pinned first frame', 200), last: textOrNull(merged.last, 'The pinned last frame', 200), references }
}

/** A shot after its fields are checked against the script (its scene exists, its camera names a real entity). */
function shotChecked(session: ScriptsSession, shot: Shot, id: () => string, maxSeconds?: number): Shot {
  find(session.scenes, shot.scene, 'scene')
  const { sound: rawSound, ...rest } = shot
  const sound = rawSound === undefined || rawSound === null ? '' : text(rawSound, 'The shot\'s sound', 600)
  return {
    ...rest,
    ...sound ? { sound } : {},
    name: text(shot.name, 'The shot\'s name', 200),
    seconds: Math.min(within(shot.seconds, 'The length', 1, 120), maxSeconds ?? Infinity),
    events: eventsOf(shot.events, id),
    camera: cameraFrom(session, shot.camera, defaultCamera()),
    model: oneOf(shot.model, MODELS, 'The model'),
    continues: flag(shot.continues, 'Continuing the shot before'),
    ...(shot.fresh === undefined ? {} : { fresh: flag(shot.fresh, 'Starting fresh from its own scene drawing') }),
    pins: pinsFrom(shot.pins, { first: null, last: null, references: null }),
    promptOverride: textOrNull(shot.promptOverride, 'The prompt', LONG_TEXT),
    chosenTake: textOrNull(shot.chosenTake, 'The chosen take', 200),
    ...lorasField('pictureLoras', lorasOf(shot.pictureLoras, 'The scene drawings\' LoRAs')),
    ...lorasField('videoLoras', lorasOf(shot.videoLoras, 'The takes\' LoRAs')),
  }
}

/** A LoRA field kept only when it holds some (an empty list clears it). */
const lorasField = (key: 'pictureLoras' | 'videoLoras', loras: LoraChoice[] | undefined): Partial<Shot> => (loras?.length ? { [key]: loras } : { [key]: undefined })

/** Shots grouped by scene in the scenes' order, each scene's shots in the order they had. */
function arranged(scenes: readonly Scene[], shots: readonly Shot[]): Shot[] {
  const order = new Map(scenes.map((scene, at) => [scene.id, at]))
  return shots.map((shot, at) => ({ shot, at })).sort((a, b) => (order.get(a.shot.scene) ?? 0) - (order.get(b.shot.scene) ?? 0) || a.at - b.at).map(({ shot }) => shot)
}

/** `shot` placed among `shots` (which no longer hold it) at `index` among the shots of its scene, or last among them. */
function placed(scenes: readonly Scene[], shots: readonly Shot[], shot: Shot, index?: number): Shot[] {
  const group = shots.filter((other) => other.scene === shot.scene)
  const at = index === undefined ? group.length : Math.min(group.length, Math.max(0, Math.floor(finite(index, 'The place'))))
  const position = at < group.length ? shots.indexOf(group[at]!) : group.length ? shots.indexOf(group[group.length - 1]!) + 1 : shots.length
  return arranged(scenes, [...shots.slice(0, position), shot, ...shots.slice(position)])
}

// ---- scenes ------------------------------------------------------------------------------------------------------------

/** A scene after its fields and links are checked against the World. */
/** A wetness the state names, or dry. */
const wetness = (value: unknown): Wetness | undefined => value === undefined ? undefined : oneOf<Wetness>(value, WETNESS, 'Wetness')

/** A prop state: open/closed, how full, hot, spilled. */
function propCondition(value: unknown): PropCondition {
  if (!isObject(value)) return fail('A prop state is an object.')
  const out: PropCondition = {}
  if (value.open !== undefined) out.open = flag(value.open, 'A prop\'s open')
  if (value.contents !== undefined) out.contents = oneOf(value.contents, CONTENTS, 'Contents')
  if (value.hot !== undefined) out.hot = flag(value.hot, 'Hot')
  if (value.spill !== undefined) out.spill = flag(value.spill, 'Spilled')
  return out
}

/** A scene's physical facts: space, weather, cover and ground. */
function sceneConditions(value: unknown): SceneConditions {
  if (!isObject(value)) return fail('Scene conditions are an object.')
  const weather = isObject(value.weather) ? value.weather : {}
  return {
    space: oneOf(value.space, SPACES, 'Space'),
    weather: {
      rain: oneOf(weather.rain, RAIN, 'Rain'),
      wind: oneOf(weather.wind, WIND, 'Wind'),
      temperature: oneOf(weather.temperature, TEMPERATURE, 'Temperature'),
    },
    cover: oneOf(value.cover, COVERS, 'Cover'),
    surface: oneOf(value.surface, SURFACES, 'Ground'),
    ...value.note === undefined || value.note === '' ? {} : { note: text(value.note, 'The conditions note', 500) },
  }
}

function sceneChecked(session: ScriptsSession, scene: Scene): Scene {
  const place = scene.place === null || scene.place === undefined || scene.place === '' ? null : find(session.entities, scene.place, 'place')
  if (place && place.kind !== 'place') fail(`"${place.name}" is a ${place.kind}, not a place.`)
  if (!isObject(scene.appearances) || !isObject(scene.start)) return fail('A scene\'s appearances and start state are objects keyed by entity.')
  const appearances: Record<string, string> = {}
  for (const [entityId, appearanceId] of Object.entries(scene.appearances)) {
    const entity = find(session.entities, entityId, 'entity')
    appearances[entityId] = find(entity.appearances, String(appearanceId), 'appearance').id
  }
  const start: Scene['start'] = {}
  for (const [entityId, state] of Object.entries(scene.start)) {
    find(session.entities, entityId, 'entity')
    if (!isObject(state)) return fail('A start state is an object.')
    const checked: Partial<EntityState> = { ...state as Partial<EntityState>, entity: entityId }
    if (checked.wetness !== undefined) checked.wetness = wetness(checked.wetness)
    if (checked.prop !== undefined) checked.prop = propCondition(checked.prop)
    start[entityId] = checked
  }
  const { sound: rawSound, ...rest } = scene
  const sound = rawSound === undefined ? '' : text(rawSound, 'The soundscape', 600)
  return {
    ...rest,
    ...sound ? { sound } : {},
    title: named(scene.title, 'A scene\'s title', 120),
    place: place?.id ?? null,
    ...scene.conditions === undefined ? {} : { conditions: sceneConditions(scene.conditions) },
    time: text(scene.time, 'The time', 200),
    prose: text(scene.prose, 'The prose', LONG_TEXT),
    present: ensureEntities(session, Array.isArray(scene.present) ? scene.present : fail('Who is present is a list of entities.'), 'The scene'),
    appearances,
    start,
    timePassed: flag(scene.timePassed, 'Time passed'),
  }
}

// ---- states that name something that is gone -------------------------------------------------------------------

/**
 * A state with everything that points at an id in `gone` (an entity or a zone) let go: a place on nothing, a hand free, a look at
 * nothing. A scene's start states only some fields, so only the fields it has are touched.
 */
function scrubbedState<T extends Partial<EntityState>>(state: T, gone: ReadonlySet<string>): T {
  const out: T = { ...state }
  const isGone = (id: string | null | undefined) => typeof id === 'string' && gone.has(id)
  if (state.where) out.where = { ...state.where, ...isGone(state.where.zone) ? { zone: null } : {}, ...isGone(state.where.on) ? { on: null } : {} }
  if (typeof state.facing === 'object' && isGone(state.facing.toward)) out.facing = 'camera'
  if (state.hands) {
    const hand = (held: HandState | undefined) => held && isGone(held.target) ? { action: 'free' as const, target: null } : held
    out.hands = { ...state.hands, left: hand(state.hands.left)!, right: hand(state.hands.right)! }
  }
  if (isGone(state.gaze)) out.gaze = null
  if (state.heldBy && isGone(state.heldBy.entity)) out.heldBy = null
  if (state.wearing?.some(isGone)) out.wearing = state.wearing.filter((id) => !isGone(id))
  return out
}

function scrubbedScene(scene: Scene, gone: ReadonlySet<string>, entityId: string | null): Scene {
  const start: Scene['start'] = {}
  for (const [id, state] of Object.entries(scene.start)) if (id !== entityId) start[id] = scrubbedState(state, gone)
  const appearances = { ...scene.appearances }
  if (entityId) delete appearances[entityId]
  return { ...scene, place: scene.place === entityId ? null : scene.place, present: scene.present.filter((id) => id !== entityId), appearances, start }
}

// ---- the journal's target ---------------------------------------------------------------------------------------------

/** The id of what a change is about (for the journal), or null when it is about the session as a whole or the thing has no id yet. */
export function changeTarget(change: ScriptsChange): string | null {
  switch (change.type) {
    case 'entity.add': return change.entity.id ?? null
    case 'appearance.add': return change.appearance.id ?? change.entity
    case 'zone.add': return change.zone.id ?? change.place
    case 'scene.add': return change.scene.id ?? null
    case 'shot.add': return change.shot.id ?? null
    case 'drawing.set': return change.appearance
    case 'rename': case 'story': case 'settings': case 'drive.start': case 'drive.halt': case 'drive.clear': case 'drive.resume': case 'drive.more': case 'overrides': case 'memory': return null
    default: return change.id
  }
}

/** Every change type, for the server function's validator. */
export const CHANGE_TYPES: Record<ScriptsChange['type'], true> = {
  'rename': true, 'story': true, 'settings': true,
  'entity.add': true, 'entity.update': true, 'entity.remove': true,
  'appearance.add': true, 'appearance.update': true, 'appearance.remove': true,
  'drawing.set': true,
  'zone.add': true, 'zone.update': true, 'zone.remove': true,
  'scene.add': true, 'scene.update': true, 'scene.move': true, 'scene.remove': true,
  'shot.add': true, 'shot.update': true, 'shot.move': true, 'shot.remove': true, 'shot.choose': true,
  'drive.start': true, 'drive.halt': true, 'drive.clear': true, 'drive.resume': true, 'drive.more': true, 'overrides': true, 'memory': true,
}

// ---- applying a change -----------------------------------------------------------------------------------------------

export function applyChange(session: ScriptsSession, change: ScriptsChange, ctx: ChangeContext): ScriptsSession {
  const next = reduced(session, change, ctx)
  return next === session || stable(session, 'updatedAt') === stable(next, 'updatedAt') ? session : next
}

/** Every change in order; one that throws leaves the session as it was (nothing is half applied). */
export function applyChanges(session: ScriptsSession, changes: readonly ScriptsChange[], ctx: ChangeContext): ScriptsSession {
  return changes.reduce((current, change) => applyChange(current, change, ctx), session)
}

function reduced(session: ScriptsSession, change: ScriptsChange, ctx: ChangeContext): ScriptsSession {
  const { now } = ctx
  const touched = (patch: Partial<ScriptsSession>): ScriptsSession => ({ ...session, ...patch, updatedAt: now })
  const putEntity = (entity: Entity): ScriptsSession => touched({ entities: session.entities.map((other) => other.id === entity.id ? { ...entity, updatedAt: now } : other) })
  const entityOf = (id: string): Entity => find(session.entities, id, 'entity')
  const placeOf = (id: string): Entity => {
    const entity = entityOf(id)
    return entity.kind === 'place' ? entity : fail(`"${entity.name}" is a ${entity.kind}, not a place.`)
  }
  /** The scenes and shots after `edit` is run over each, only the ones it changed stamped. */
  const scenesWith = (edit: (scene: Scene) => Scene): Scene[] => session.scenes.map((scene) => stamped(scene, edit(scene), now))
  const shotsWith = (edit: (shot: Shot) => Shot): Shot[] => session.shots.map((shot) => {
    const next = edit(shot)
    return next === shot ? shot : stamped(shot, next, now)
  })

  switch (change.type) {
    case 'rename':
      return touched({ name: named(change.name, 'The script\'s name', 120) })
    case 'story': {
      const patch = defined(change.patch)
      const story = { ...session.story }
      for (const key of ['logline', 'premise', 'style'] as const) if (patch[key] !== undefined) story[key] = text(patch[key], `The ${key}`, LONG_TEXT)
      if (patch.styleTags !== undefined) story.styleTags = tagText(patch.styleTags, 'The style tags')
      // the medium is a few words of rendering ("realistic photograph"), never a description
      if (patch.medium !== undefined) story.medium = text(patch.medium, 'The medium', 80).trim()
      return touched({ story })
    }
    case 'settings': {
      const patch = defined(change.patch)
      const settings: ScriptsSettings = { ...session.settings }
      // the script's own setups: a patch changes one job at a time over what it has (older fields are read once, then `pictures` leads)
      if (patch.pictures !== undefined) settings.pictures = jobSetupsOf(patch.pictures, jobSetups(session), 'The pictures', 'script') ?? {}
      if (patch.imageEngine !== undefined) settings.imageEngine = named(patch.imageEngine, 'The image engine', NAME_MAX)
      if (patch.imageModel !== undefined) settings.imageModel = textOrNull(patch.imageModel, 'The image model', 300)
      if (patch.video !== undefined) {
        const video = patch.video
        if (!video || typeof video !== 'object' || !Array.isArray(video.loras)) fail('The video engine settings are a checkpoint per task and a list of LoRAs.')
        settings.video = {
          frames: textOrNull(video.frames ?? null, 'The frames checkpoint', 300), references: textOrNull(video.references ?? null, 'The references checkpoint', 300),
          loras: video.loras.map((lora) => ({ name: named(lora.name, 'A LoRA', 300), strength: lora.strength === null ? null : within(lora.strength, 'A LoRA strength', -4, 4) })),
          ...video.sound ? { sound: { pass: (['auto', 'on', 'off'] as const).includes(video.sound.pass) ? video.sound.pass : 'auto', steps: within(video.sound.steps, 'The sound steps', 1, 50), denoise: within(video.sound.denoise, 'The sound denoise', 0.05, 1) } } : {},
          ...video.steps != null ? { steps: Math.round(within(video.steps, 'The take steps', 1, 100)) } : {},
          ...video.sampler ? { sampler: named(video.sampler, 'The sampler', 64) } : {},
          ...video.scheduler ? { scheduler: named(video.scheduler, 'The scheduler', 64) } : {},
          ...video.shift ? { shift: { video: within(video.shift.video, 'The video shift', 0, 30), audio: within(video.shift.audio, 'The audio shift', 0, 30) } } : {},
          ...video.attention === 'kitchen' || video.attention === 'pytorch' ? { attention: video.attention } : {},
          ...video.refDetail === 'match' || video.refDetail === 'max' ? { refDetail: video.refDetail } : {},
          ...video.sparse === false ? { sparse: false as const } : video.sparse && (['sol-attn', 'vsa', 'sla'] as const).includes(video.sparse.method)
            ? { sparse: { method: video.sparse.method, value: within(video.sparse.value, 'The sparse value', 0, 100), start: within(video.sparse.start, 'The sparse start', 0, 1), end: within(video.sparse.end, 'The sparse end', 0, 1) } } : {},
        }
      }
      if (patch.imageLoras !== undefined) {
        if (!Array.isArray(patch.imageLoras)) fail('The LoRAs are a list.')
        settings.imageLoras = structuredClone(patch.imageLoras)
      }
      if (patch.editEngine !== undefined) settings.editEngine = named(patch.editEngine, 'The edit engine', NAME_MAX)
      if (patch.textEncoder !== undefined) settings.textEncoder = textOrNull(patch.textEncoder, 'The text encoder', 300)
      if (patch.adultLoras !== undefined) {
        const adult = patch.adultLoras as unknown
        if (adult === null) delete settings.adultLoras
        else if (!isObject(adult)) fail('The adult LoRAs are a list for pictures and a list for takes.')
        else settings.adultLoras = { picture: lorasOf(adult.picture, 'The adult picture LoRAs') ?? [], video: lorasOf(adult.video, 'The adult take LoRAs') ?? [] }
      }
      if (patch.adultDrawing !== undefined) {
        const drawing = patch.adultDrawing as unknown
        if (drawing === null) settings.adultDrawing = null
        else if (!isObject(drawing)) fail('Bare references are drawn on an engine and a model.')
        else {
          const loras = drawing.loras === undefined ? undefined : lorasOf(drawing.loras, 'The bare references\' LoRAs')
          settings.adultDrawing = { engine: named(drawing.engine, 'The engine of bare references', NAME_MAX), model: textOrNull(drawing.model ?? null, 'The model of bare references', 300), ...(loras ? { loras } : {}) }
        }
      }
      if (patch.flow !== undefined) settings.flow = oneOf(patch.flow, ['shots', 'continuous'] as const, 'The flow')
      if (patch.checks !== undefined) settings.checks = flag(patch.checks, 'Checking pictures and takes')
      if (patch.adult !== undefined) settings.adult = flag(patch.adult, 'Adult content')
      if (patch.editModel !== undefined) settings.editModel = textOrNull(patch.editModel, 'The edit model', 300)
      if (patch.editLoras !== undefined) {
        const loras = lorasOf(patch.editLoras, 'The edit LoRAs')
        if (loras) settings.editLoras = loras
        else delete settings.editLoras
      }
      if (patch.preset !== undefined) settings.preset = named(patch.preset, 'The preset', NAME_MAX)
      if (patch.canvas !== undefined) {
        const snap = (value: unknown, what: string) => Math.round(within(value, what, 32, 8192) / 32) * 32
        settings.canvas = { width: snap(patch.canvas?.width, 'The width'), height: snap(patch.canvas?.height, 'The height') }
      }
      return touched({ settings })
    }

    // ---- the World
    case 'entity.add': {
      const raw = change.entity as unknown
      if (!isObject(raw)) return fail('An entity is a kind and a name.')
      const kind = oneOf(raw.kind, KINDS, 'An entity\'s kind')
      const id = idOr(raw.id, 'An entity', ctx.id)
      if (session.entities.some((other) => other.id === id)) fail(`An entity with the id "${id}" exists already.`)
      const voice = text(raw.voice ?? '', 'The voice', 2000)
      if (voice && kind !== 'character') fail('Only a character has a voice.')
      const age = ageOf(raw.age, kind)
      const entity = newEntity({ id, kind, name: freeName(session, raw.name, null), now, card: text(raw.card ?? '', 'The card', LONG_TEXT), voice }, ctx.id)
      return touched({ entities: [...session.entities, { ...entity, ...(age === undefined ? {} : { age }), ...(raw.tags ? { tags: tagText(raw.tags, 'The tags') } : {}) }] })
    }
    case 'entity.update': {
      const entity = entityOf(change.id)
      const patch = defined(change.patch)
      let next = entity
      if (patch.name !== undefined) next = { ...next, name: freeName(session, patch.name, entity.id) }
      if (patch.card !== undefined) next = { ...next, card: text(patch.card, 'The card', LONG_TEXT) }
      if (patch.tags !== undefined) next = { ...next, tags: tagText(patch.tags, 'The tags') }
      if (patch.voice !== undefined) {
        const voice = text(patch.voice, 'The voice', 2000)
        if (voice && entity.kind !== 'character') fail('Only a character has a voice.')
        next = { ...next, voice }
      }
      if (patch.voiceItem !== undefined) {
        const item = textOrNull(patch.voiceItem, 'The voice sample', 200)
        if (item && entity.kind !== 'character') fail('Only a character has a voice.')
        next = { ...next, voiceItem: item }
      }
      if (patch.age !== undefined) next = { ...next, age: ageOf(patch.age, entity.kind) ?? null }
      if (patch.adultLoras !== undefined) {
        if (entity.kind !== 'character') fail('Only a character has adult LoRAs of their own.')
        const loras = lorasOf(patch.adultLoras, 'The adult LoRAs') ?? []
        next = { ...next, adultLoras: loras }
      }
      if (patch.pictures !== undefined) {
        const pictures = jobSetupsOf(patch.pictures, entitySetups(entity), `${entity.name}'s pictures`, entity.kind)
        if (pictures === undefined) { const { pictures: _gone, engines: _old, ...rest } = next; next = rest }
        else { const { engines: _old, ...rest } = next; next = { ...rest, pictures } }
      }
      if (patch.engines !== undefined) {
        const raw = patch.engines as unknown
        if (raw === null) {
          const { engines: _gone, ...rest } = next
          next = rest
        } else {
          if (!isObject(raw)) return fail('The engines are a choice for drawing, editing and bare references.')
          const engines: NonNullable<Entity['engines']> = {}
          for (const key of Object.keys(raw)) {
            if (key !== 'draw' && key !== 'edit' && key !== 'bare') return fail('The engines are a choice for drawing, editing and bare references.')
            const one = raw[key]
            if (one === null || one === undefined) continue
            if (key === 'bare' && entity.kind !== 'character') return fail('Only a character has bare references.')
            if (!isObject(one)) return fail(`The ${key} engine is an engine, a model and LoRAs.`)
            const loras = one.loras === undefined ? undefined : lorasOf(one.loras, `The ${key} LoRAs`)
            engines[key] = {
              ...(one.engine === undefined ? {} : { engine: named(one.engine, `The ${key} engine`, NAME_MAX) }),
              ...(one.model === undefined ? {} : { model: textOrNull(one.model, `The ${key} model`, 300) }),
              ...(loras ? { loras } : {}),
              ...(one.textEncoder === undefined ? {} : { textEncoder: textOrNull(one.textEncoder, `The ${key} text encoder`, 300) }),
            }
          }
          if (Object.keys(engines).length) next = { ...next, engines }
          else {
            const { engines: _gone, ...rest } = next
            next = rest
          }
        }
      }
      return putEntity(next)
    }
    case 'entity.remove': {
      const entity = entityOf(change.id)
      const gone = new Set([entity.id, ...entity.zones.map((zone) => zone.id)])
      return touched({
        entities: without(session.entities, entity.id),
        scenes: scenesWith((scene) => scrubbedScene(scene, gone, entity.id)),
        // a shot whose camera favoured it is cut loose from it and renders differently
        shots: shotsWith((shot) => shot.camera.subject === entity.id ? { ...shot, camera: { ...shot.camera, subject: null }, rev: shot.rev + 1 } : shot),
      })
    }

    case 'appearance.add': {
      const entity = entityOf(change.entity)
      const raw = change.appearance as unknown
      if (!isObject(raw)) return fail('An appearance has a label.')
      const id = idOr(raw.id, 'An appearance', ctx.id)
      if (entity.appearances.some((other) => other.id === id)) fail(`An appearance with the id "${id}" exists already.`)
      const label = appearanceLabel(entity, raw.label, null)
      const scenes = ensureScenes(session, Array.isArray(raw.scenes) ? raw.scenes : raw.scenes === undefined ? [] : fail('An appearance\'s scenes are a list.'))
      const appearance = newAppearance(entity.kind, { id, label, description: text(raw.description ?? '', 'The description', LONG_TEXT), scenes }, ctx.id)
      return putEntity({ ...entity, appearances: [...entity.appearances, raw.tags ? { ...appearance, tags: tagText(raw.tags, 'The tags') } : appearance] })
    }
    case 'appearance.update': {
      const entity = entityOf(change.entity)
      const appearance = find(entity.appearances, change.id, 'appearance')
      const patch = defined(change.patch)
      let next: Appearance = appearance
      if (patch.label !== undefined) next = { ...next, label: appearanceLabel(entity, patch.label, appearance.id) }
      if (patch.description !== undefined) next = { ...next, description: text(patch.description, 'The description', LONG_TEXT) }
      if (patch.tags !== undefined) next = { ...next, tags: tagText(patch.tags, 'The tags') }
      if (patch.scenes !== undefined) next = { ...next, scenes: ensureScenes(session, Array.isArray(patch.scenes) ? patch.scenes : fail('An appearance\'s scenes are a list.')) }
      return putEntity({ ...entity, appearances: entity.appearances.map((other) => other.id === next.id ? next : other) })
    }
    case 'appearance.remove': {
      const entity = entityOf(change.entity)
      find(entity.appearances, change.id, 'appearance')
      if (entity.appearances.length === 1) fail(`"${entity.name}" keeps at least one appearance.`)
      const forget = (scene: Scene): Scene => {
        const appearances = { ...scene.appearances }
        if (appearances[entity.id] === change.id) delete appearances[entity.id]
        const held = scene.start[entity.id]
        const start = held?.appearance === change.id ? { ...scene.start, [entity.id]: { ...held, appearance: null } } : scene.start
        return { ...scene, appearances, start }
      }
      return {
        ...putEntity({ ...entity, appearances: without(entity.appearances, change.id) }),
        scenes: scenesWith(forget),
      }
    }

    case 'drawing.set': {
      const entity = entityOf(change.entity)
      const appearance = find(entity.appearances, change.appearance, 'appearance')
      const side = textOrNull(change.side, 'The side', 200)
      const item = textOrNull(change.item, 'The drawing\'s item', 200)
      const existing = appearance.drawings.find((drawing) => drawing.view === change.view && drawing.side === side)
      if (!existing && !KIND_VIEWS[entity.kind].includes(change.view)) return fail(`A ${entity.kind} is not drawn in the "${String(change.view)}" view.`)
      const drawing = { id: existing?.id ?? ctx.id(), view: change.view, side, item }
      const drawings = existing ? appearance.drawings.map((other) => other.id === existing.id ? drawing : other) : [...appearance.drawings, drawing]
      return putEntity({ ...entity, appearances: entity.appearances.map((other) => other.id === appearance.id ? { ...appearance, drawings } : other) })
    }

    case 'zone.add': {
      const place = placeOf(change.place)
      const raw = change.zone as unknown
      if (!isObject(raw)) return fail('A zone has a name.')
      const id = idOr(raw.id, 'A zone', ctx.id)
      if (place.zones.some((other) => other.id === id)) fail(`A zone with the id "${id}" exists already.`)
      const zone: Zone = {
        id, name: zoneName(place, raw.name, null), description: text(raw.description ?? '', 'The description', 4000),
        x: within(raw.x ?? FRAME_SCALE / 2, 'The zone\'s x', 0, FRAME_SCALE), y: within(raw.y ?? FRAME_SCALE / 2, 'The zone\'s y', 0, FRAME_SCALE),
      }
      return putEntity({ ...place, zones: [...place.zones, zone] })
    }
    case 'zone.update': {
      const place = placeOf(change.place)
      const zone = find(place.zones, change.id, 'zone')
      const patch = defined(change.patch)
      let next = zone
      if (patch.name !== undefined) next = { ...next, name: zoneName(place, patch.name, zone.id) }
      if (patch.description !== undefined) next = { ...next, description: text(patch.description, 'The description', 4000) }
      if (patch.x !== undefined) next = { ...next, x: within(patch.x, 'The zone\'s x', 0, FRAME_SCALE) }
      if (patch.y !== undefined) next = { ...next, y: within(patch.y, 'The zone\'s y', 0, FRAME_SCALE) }
      return putEntity({ ...place, zones: place.zones.map((other) => other.id === next.id ? next : other) })
    }
    case 'zone.remove': {
      const place = placeOf(change.place)
      find(place.zones, change.id, 'zone')
      const gone = new Set([change.id])
      return {
        ...putEntity({ ...place, zones: without(place.zones, change.id) }),
        scenes: scenesWith((scene) => scrubbedScene(scene, gone, null)),
      }
    }

    // ---- the story
    case 'scene.add': {
      const raw = change.scene as unknown
      if (!isObject(raw)) return fail('A scene has a title.')
      const id = idOr(raw.id, 'A scene', ctx.id)
      if (session.scenes.some((other) => other.id === id)) fail(`A scene with the id "${id}" exists already.`)
      const scene = sceneChecked(session, newScene({ ...raw, id, title: raw.title as string, now } as Partial<Scene> & { id: string; title: string; now: number }))
      const at = change.index === undefined ? session.scenes.length : Math.min(session.scenes.length, Math.max(0, Math.floor(finite(change.index, 'The place'))))
      return touched({ scenes: [...session.scenes.slice(0, at), scene, ...session.scenes.slice(at)] })
    }
    case 'scene.update': {
      const scene = find(session.scenes, change.id, 'scene')
      const next = sceneChecked(session, { ...scene, ...defined(change.patch), id: scene.id, createdAt: scene.createdAt, updatedAt: scene.updatedAt })
      return touched({ scenes: session.scenes.map((other) => other.id === scene.id ? stamped(scene, next, now) : other) })
    }
    case 'scene.move': {
      const scene = find(session.scenes, change.id, 'scene')
      const others = without(session.scenes, scene.id)
      const at = Math.min(others.length, Math.max(0, Math.floor(finite(change.index, 'The place'))))
      const scenes = [...others.slice(0, at), scene, ...others.slice(at)]
      return touched({ scenes, shots: arranged(scenes, session.shots) })
    }
    case 'scene.remove': {
      const scene = find(session.scenes, change.id, 'scene')
      // its shots go with it: a shot belongs to a scene
      return touched({ scenes: without(session.scenes, scene.id), shots: session.shots.filter((shot) => shot.scene !== scene.id) })
    }

    case 'shot.add': {
      const raw = change.shot as unknown
      if (!isObject(raw)) return fail('A shot has a scene.')
      const id = idOr(raw.id, 'A shot', ctx.id)
      if (session.shots.some((other) => other.id === id)) fail(`A shot with the id "${id}" exists already.`)
      if (typeof raw.scene !== 'string') return fail('A shot has a scene.')
      const shot = shotChecked(session, newShot({ ...raw, id, scene: raw.scene, now } as Partial<Shot> & { id: string; scene: string; now: number }), ctx.id, cardSeconds(ctx.maxFrames))
      return touched({ shots: placed(session.scenes, session.shots, shot, change.index) })
    }
    case 'shot.update': {
      const shot = find(session.shots, change.id, 'shot')
      const patch = defined(change.patch)
      const merged: Shot = {
        ...shot, ...patch, id: shot.id, rev: shot.rev, createdAt: shot.createdAt, updatedAt: shot.updatedAt,
        camera: patch.camera === undefined ? shot.camera : cameraFrom(session, patch.camera, shot.camera),
        pins: patch.pins === undefined ? shot.pins : pinsFrom(patch.pins, shot.pins),
      }
      const checked = shotChecked(session, merged, ctx.id, patch.seconds === undefined ? undefined : cardSeconds(ctx.maxFrames))
      const next = renderKey(checked) === renderKey(shot) ? checked : { ...checked, rev: shot.rev + 1 }
      const stampedShot = stamped(shot, next, now)
      // a shot given another scene goes last in it
      const shots = stampedShot.scene !== shot.scene ? placed(session.scenes, without(session.shots, shot.id), stampedShot) : session.shots.map((other) => other.id === shot.id ? stampedShot : other)
      return touched({ shots })
    }
    case 'shot.move': {
      const shot = find(session.shots, change.id, 'shot')
      const scene = find(session.scenes, change.scene, 'scene')
      const moved: Shot = { ...shot, scene: scene.id, rev: scene.id === shot.scene ? shot.rev : shot.rev + 1, updatedAt: now }
      return touched({ shots: placed(session.scenes, without(session.shots, shot.id), moved, change.index) })
    }
    case 'shot.remove': {
      const shot = find(session.shots, change.id, 'shot')
      return touched({ shots: without(session.shots, shot.id) })
    }
    case 'shot.choose': {
      const shot = find(session.shots, change.id, 'shot')
      const take = textOrNull(change.take, 'The take', 200)
      return touched({ shots: session.shots.map((other) => other.id === shot.id ? stamped(shot, { ...shot, chosenTake: take }, now) : other) })
    }

    // ---- the drive and the agent
    case 'drive.start': {
      const raw = change.drive as unknown
      if (!isObject(raw)) return fail('A drive has a goal and a place to stop.')
      const scenes = raw.scenes === null || raw.scenes === undefined ? null : ensureScenes(session, Array.isArray(raw.scenes) ? raw.scenes : fail('A drive\'s scenes are a list.'))
      const shots = raw.shots === null || raw.shots === undefined ? null
        : [...new Set((Array.isArray(raw.shots) ? raw.shots : fail('A drive\'s shots are a list.')).map((id) => typeof id === 'string' && session.shots.some((shot) => shot.id === id) ? id : fail('A drive names a shot that is not in the script.')))]
      const shotNumbers = raw.shotNumbers === null || raw.shotNumbers === undefined ? null
        : [...new Set((Array.isArray(raw.shotNumbers) ? raw.shotNumbers : fail('A drive\'s shot numbers are a list.')).map((value) => typeof value === 'number' && Number.isInteger(value) && value >= 1 && value <= 10_000 ? value : fail('A shot number is a whole number from 1.')))]
      const until = oneOf(raw.until, SCOPES, 'Where the drive stops')
      // a drive over the whole script as far as the takes keeps going scene after scene unless it says otherwise
      const endless = raw.endless === undefined || raw.endless === null ? !scenes && !shots && !shotNumbers?.length && until === 'takes' : flag(raw.endless, 'Keep going')
      const drive: Drive = {
        goal: named(raw.goal, 'The goal', 2000), until, scenes, shots, ...(shotNumbers?.length ? { shotNumbers } : {}), ...(endless ? { endless } : {}),
        ...(raw.noFilm === undefined || raw.noFilm === null ? {} : flag(raw.noFilm, 'Takes alone') ? { noFilm: true } : {}), startedAt: now, halted: null,
      }
      return touched({ drive })
    }
    case 'drive.halt': {
      if (!session.drive) return session
      return touched({ drive: { ...session.drive, halted: text(change.reason, 'The reason', 2000).trim() || 'Stopped.' } })
    }
    case 'drive.clear':
      return session.drive ? touched({ drive: null }) : session
    case 'drive.resume': {
      // the same drive from where it stands: its failures and stops count from now, so what halted it is made again once
      if (!session.drive?.halted) return fail('There is no halted drive to go on with.')
      const { more: _more, ...drive } = session.drive
      return touched({ drive: { ...drive, halted: null, startedAt: now } })
    }
    case 'drive.more':
      return session.drive ? touched({ drive: { ...session.drive, more: (session.drive.more ?? 0) + 1 } }) : session
    case 'overrides':
      return touched({ overrides: change.overrides })
    case 'memory': {
      const raw = change.memory as unknown
      if (!isObject(raw) || !Array.isArray(raw.plan) || !Array.isArray(raw.notes)) return fail('Memory is a plan and notes, each a list.')
      const seen = new Set<string>()
      const memoryId = (value: unknown): string => {
        const id = typeof value === 'string' && value.trim() ? value.trim() : ctx.id()
        return seen.has(id) ? ctx.id() : (seen.add(id), id)
      }
      const clipped = (value: unknown): string => (typeof value === 'string' ? value.trim() : '').slice(0, MEMORY_TEXT)
      let plan = raw.plan.flatMap((one: unknown) => isObject(one) && clipped(one.text) ? [{ id: memoryId(one.id), text: clipped(one.text), done: one.done === true }] : [])
      let notes = raw.notes.flatMap((one: unknown) => isObject(one) && clipped(one.text) ? [{ id: memoryId(one.id), text: clipped(one.text) }] : [])
      // over the most, the oldest done steps go first, then the oldest
      for (let over = plan.length - MEMORY_ITEMS; over > 0; over--) {
        const at = plan.findIndex((step) => step.done)
        plan = plan.filter((_, index) => index !== (at < 0 ? 0 : at))
      }
      notes = notes.slice(-MEMORY_ITEMS)
      const outline = raw.outline === undefined || raw.outline === null ? undefined
        : (Array.isArray(raw.outline) ? raw.outline : fail('The outline is a list of scenes.')).slice(0, OUTLINE_SCENES).flatMap((one: unknown) => {
          if (!isObject(one)) return []
          const title = clipped(one.title).slice(0, NAME_MAX)
          const what = clipped(one.what)
          return title || what ? [{ id: memoryId(one.id), title: title || what.slice(0, NAME_MAX), what }] : []
        })
      const asked = !isObject(raw.asked) ? undefined : {
        scenes: askedCount(raw.asked.scenes), shots: askedCount(raw.asked.shots), seconds: askedCount(raw.asked.seconds), words: clipped(raw.asked.words),
      }
      return touched({ memory: { plan, notes, ...outline?.length ? { outline } : {}, ...asked && (asked.scenes || asked.shots || asked.seconds) ? { asked } : {} } })
    }
  }
}

/** An appearance's label, trimmed and not used by another appearance of the same entity. */
function appearanceLabel(entity: Entity, value: unknown, exceptId: string | null): string {
  const label = named(value, 'An appearance\'s label', NAME_MAX)
  const other = entity.appearances.find((appearance) => appearance.id !== exceptId && appearance.label.toLowerCase() === label.toLowerCase())
  return other ? fail(`"${entity.name}" has an appearance called "${other.label}" already.`) : label
}

/** A zone's name, trimmed and not used by another zone of the same place. */
function zoneName(place: Entity, value: unknown, exceptId: string | null): string {
  const name = named(value, 'A zone\'s name', NAME_MAX)
  const other = place.zones.find((zone) => zone.id !== exceptId && zone.name.toLowerCase() === name.toLowerCase())
  return other ? fail(`"${place.name}" has a zone called "${other.name}" already.`) : name
}

function ensureScenes(session: ScriptsSession, ids: readonly unknown[]): string[] {
  return [...new Set(ids.map((id) => typeof id === 'string' && session.scenes.some((scene) => scene.id === id) ? id : fail('A list of scenes names a scene that is not in the script.')))]
}
