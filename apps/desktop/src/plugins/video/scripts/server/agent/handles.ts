import { uuidv7 } from '~/lib/ids'
import { KIND_VIEWS } from '../../contracts/types'
import type {
  Appearance, CameraAngle, CameraHeight, CameraMove, Camera, Entity, EntityKind, EntityState, Framing, HandSide, HandState, Posture, Scene, ScriptsChange, ScriptsSession,
  SceneStart, ScriptsItem, Shot, ShotEvent, Verb,
} from '../../contracts/types'
import { entityByName } from '../../domain/changes'
import { garmentsChanging, garmentsNamed, ON_WORDS } from '../../domain/clothes'
import { defaultCamera } from '../../domain/defaults'
import type { DerivedShot, DrawingNeed } from '../../domain/derive'
import { nameOf, scriptStates, type RuleProblem } from '../../domain/state'

/**
 * How Bit's tools name things and turn his words into the script's data: scenes, shots and entities by number or exact name (never
 * an id), the World's names resolved to ids with a Teach listing the real names when one is wrong, events and start states built
 * from plain fields, and the rule problems of a script as small answers carrying their fixes. Pure: nothing here reads the server.
 */

/** A mistake the model can fix: the sentence says what is wrong, `fix` is a call that would work. A tool answers it as `{ ok: false, error, fix }`. */
export class Teach extends Error {
  constructor(message: string, readonly fix: string) { super(message) }
}

export const clip = (text: string, length = 90) => {
  const flat = text.replace(/\s+/g, ' ').trim()
  return flat.length > length ? `${flat.slice(0, length - 1)}…` : flat
}

export type Ref = string | number

export { isClothing } from '../../domain/clothes'

/** A name as compared: no leading # or @, trimmed, any case. */
export const key = (text: string) => text.trim().replace(/^[#@]/, '').trim().toLowerCase()
const numberOf = (ref: Ref): number | null => typeof ref === 'number' ? Math.floor(ref) : /^\d+$/.test(key(ref)) ? Number(key(ref)) : null

export const ANGLES = ['front', 'three-quarter', 'side', 'back', 'over-shoulder', 'top', 'low'] as const satisfies readonly CameraAngle[]

/** A camera word as compared: lower case, "_" and runs of spaces or hyphens as one hyphen, "shot" and "angle" dropped. */
const cameraKey = (text: string) => text.trim().toLowerCase().replace(/[’']/g, '').replace(/\b(shot|angle|camera|view)\b/g, ' ').replace(/[\s_-]+/g, '-').replace(/^-|-$/g, '')

/**
 * Any way a camera is described, to one of the angles: "straight down", "overhead", "bird's eye" are top; "worm's eye" low; "eye
 * level", "straight on" and "POV" front (a height word in the angle is the camera looking straight at its subject)…
 */
const ANGLE_WORDS: Record<string, CameraAngle> = {
  'straight-down': 'top', down: 'top', overhead: 'top', above: 'top', 'top-down': 'top', 'birds-eye': 'top', aerial: 'top', high: 'top', 'from-above': 'top', 'high-angle': 'top',
  'from-below': 'low', below: 'low', up: 'low', 'worms-eye': 'low', 'looking-up': 'low',
  'over-the-shoulder': 'over-shoulder', ots: 'over-shoulder', 'over-shoulders': 'over-shoulder', behind: 'back', 'from-behind': 'back', rear: 'back', profile: 'side', 'side-on': 'side',
  'three-quarters': 'three-quarter', '3/4': 'three-quarter', '3-4': 'three-quarter', '45': 'three-quarter', '45-degree': 'three-quarter', '45-degrees': 'three-quarter',
  frontal: 'front', 'face-on': 'front', 'head-on': 'front', 'straight-on': 'front', eye: 'front', 'eye-level': 'front', level: 'front', 'eye-height': 'front', pov: 'front', 'point-of': 'front',
  'point-of-view': 'front', neutral: 'front', normal: 'front', straight: 'front', 'medium-eye-level': 'front',
}
/**
 * A camera word from any text: the word itself, a known way of saying it, else the longest known word found inside the text ("slow
 * dolly in toward the bed" is push-in); null when nothing in it is a camera word.
 */
function cameraWord<T extends string>(text: string, values: readonly T[], words: Record<string, T>): T | null {
  const key = cameraKey(text)
  if ((values as readonly string[]).includes(key)) return key as T
  if (words[key]) return words[key]!
  const padded = `-${key}-`
  const known = [...values.map((value) => [value, value] as const), ...Object.entries(words)].sort((a, b) => b[0].length - a[0].length)
  return known.find(([word]) => word.length > 2 && padded.includes(`-${word}-`))?.[1] as T | undefined ?? null
}
export const angleOf = (text: string): CameraAngle | null => cameraWord(text, ANGLES, ANGLE_WORDS)
export const HEIGHTS = ['low', 'eye', 'high'] as const satisfies readonly CameraHeight[]
const HEIGHT_WORDS: Record<string, CameraHeight> = {
  'eye-level': 'eye', level: 'eye', 'eye-height': 'eye', chest: 'eye', shoulder: 'eye', 'shoulder-height': 'eye', head: 'eye', 'head-height': 'eye', normal: 'eye', standing: 'eye', medium: 'eye', mid: 'eye',
  ground: 'low', floor: 'low', knee: 'low', 'knee-height': 'low', hip: 'low', waist: 'low', 'ground-level': 'low', below: 'low', 'from-below': 'low', seated: 'low',
  overhead: 'high', above: 'high', top: 'high', ceiling: 'high', raised: 'high', 'from-above': 'high', crane: 'high', aerial: 'high',
}
export const heightOf = (text: string): CameraHeight | null => cameraWord(text, HEIGHTS, HEIGHT_WORDS)
export const FRAMINGS = ['wide', 'full', 'medium', 'close', 'extreme-close'] as const satisfies readonly Framing[]
const FRAMING_WORDS: Record<string, Framing> = {
  'close-up': 'close', closeup: 'close', cu: 'close', 'medium-close': 'close', 'medium-close-up': 'close', mcu: 'close', tight: 'close', 'head-and-shoulders': 'close',
  'extreme-close-up': 'extreme-close', ecu: 'extreme-close', xcu: 'extreme-close', macro: 'extreme-close', insert: 'extreme-close', detail: 'extreme-close', 'big-close-up': 'extreme-close',
  'mid': 'medium', ms: 'medium', 'medium-shot': 'medium', 'waist-up': 'medium', cowboy: 'medium', 'medium-full': 'full', 'medium-wide': 'full', 'two': 'medium',
  'full-body': 'full', fs: 'full', 'full-length': 'full', long: 'wide', ls: 'wide', establishing: 'wide', 'extreme-wide': 'wide', ews: 'wide', ws: 'wide', 'long-wide': 'wide', master: 'wide',
}
export const framingOf = (text: string): Framing | null => cameraWord(text, FRAMINGS, FRAMING_WORDS)
export const MOVES = [
  'static', 'pan-left', 'pan-right', 'tilt-up', 'tilt-down', 'push-in', 'pull-out', 'track-left', 'track-right', 'orbit', 'handheld',
] as const satisfies readonly CameraMove[]
const MOVE_WORDS: Record<string, CameraMove> = {
  still: 'static', locked: 'static', 'locked-off': 'static', none: 'static', fixed: 'static', tripod: 'static', hold: 'static',
  'dolly-in': 'push-in', push: 'push-in', 'zoom-in': 'push-in', 'slow-push-in': 'push-in', 'push-forward': 'push-in', 'move-in': 'push-in', 'creep-in': 'push-in',
  'dolly-out': 'pull-out', 'pull-back': 'pull-out', pullback: 'pull-out', 'zoom-out': 'pull-out', 'slow-pull-out': 'pull-out', 'move-out': 'pull-out', 'pull': 'pull-out',
  'truck-left': 'track-left', 'tracking-left': 'track-left', 'dolly-left': 'track-left', 'truck-right': 'track-right', 'tracking-right': 'track-right', 'dolly-right': 'track-right',
  tracking: 'track-right', track: 'track-right', follow: 'track-right', 'follow-shot': 'track-right',
  arc: 'orbit', circle: 'orbit', orbiting: 'orbit', 'arc-around': 'orbit', 'circle-around': 'orbit',
  'hand-held': 'handheld', shaky: 'handheld', steadicam: 'handheld', 'handheld-camera': 'handheld',
  pan: 'pan-right', tilt: 'tilt-up', 'tilt-upward': 'tilt-up', 'tilt-downward': 'tilt-down',
}
export const moveOf = (text: string): CameraMove | null => cameraWord(text, MOVES, MOVE_WORDS)
export const POSTURES = ['standing', 'sitting', 'lying', 'kneeling', 'crouching', 'walking', 'running'] as const satisfies readonly Posture[]
export const VERBS = [
  'pick-up', 'set-down', 'hand-to', 'let-go', 'touch', 'rest-on', 'sit', 'stand', 'lie-down', 'kneel', 'crouch', 'walk-to', 'run-to', 'stop',
  'turn-to', 'look-at', 'put-on', 'take-off', 'open', 'close', 'enter', 'leave', 'express', 'other',
] as const satisfies readonly Verb[]
export const VIEWS = ['front', 'three-quarter', 'side', 'back', 'face', 'detail', 'wide', 'close'] as const

// ---- scenes, shots and the World by number or name ---------------------------------------------------------------

function pick<T>(items: readonly T[], ref: Ref, name: (item: T) => string, what: string, example: string): { item: T; number: number } {
  const n = numberOf(ref)
  if (n !== null) {
    const item = items[n - 1]
    if (item) return { item, number: n }
    throw new Teach(items.length ? `There is no ${what} ${n}: the ${what}s are 1 to ${items.length}.` : `There are no ${what}s yet.`, example)
  }
  const wanted = key(String(ref))
  const all = items.map((item, at) => ({ item, number: at + 1 }))
  const exact = all.filter((entry) => key(name(entry.item)) === wanted)
  const found = exact.length ? exact : all.filter((entry) => wanted !== '' && key(name(entry.item)).includes(wanted))
  if (found.length === 1) return found[0]!
  const listed = (entries: typeof all) => entries.slice(0, 12).map((entry) => `${entry.number} "${name(entry.item)}"`).join(', ')
  if (found.length) throw new Teach(`"${ref}" fits ${found.length} ${what}s: ${listed(found)}. Use its number.`, example)
  throw new Teach(all.length ? `There is no ${what} called "${ref}". The ${what}s are: ${listed(all)}.` : `There are no ${what}s yet.`, example)
}

export function sceneNamed(session: ScriptsSession, ref: Ref, example = 'read_script()'): { scene: Scene; number: number } {
  const { item, number } = pick(session.scenes, ref, (scene) => scene.title, 'scene', example)
  return { scene: item, number }
}

export type ShotEntry = { shot: Shot; scene: Scene; number: number; sceneNumber: number; inScene: number }

/** Every shot in story order with its number (1-based across the script) and its place in its scene. */
export function shotsInOrder(session: ScriptsSession): ShotEntry[] {
  const entries: ShotEntry[] = []
  for (const [at, scene] of session.scenes.entries()) {
    for (const shot of session.shots.filter((one) => one.scene === scene.id)) entries.push({ shot, scene, number: entries.length + 1, sceneNumber: at + 1, inScene: entries.filter((one) => one.scene.id === scene.id).length })
  }
  return entries
}

export function shotNamed(session: ScriptsSession, ref: Ref, example = 'read_script()'): ShotEntry {
  return pick(shotsInOrder(session), ref, (entry) => entry.shot.name, 'shot', example).item
}

/** Shots by "3", "1-4", "all", "scene 2", a name, or a list of those (comma separated, or an array). */
export function shotsNamed(session: ScriptsSession, refs: Ref | readonly Ref[], example: string): ShotEntry[] {
  const all = shotsInOrder(session)
  const pieces = (Array.isArray(refs) ? refs : [refs]).flatMap((ref) => typeof ref === 'string' ? ref.split(',') : [ref])
  const found = new Map<string, ShotEntry>()
  for (const piece of pieces) {
    const text = typeof piece === 'string' ? piece.trim() : piece
    const range = typeof text === 'string' ? /^(\d+)\s*-\s*(\d+)$/.exec(text) : null
    const scene = typeof text === 'string' ? /^scene\s+(.+)$/i.exec(text) : null
    const chosen = text === '' ? []
      : typeof text === 'string' && key(text) === 'all' ? all
        : range ? all.filter((entry) => entry.number >= Number(range[1]) && entry.number <= Number(range[2]))
          : scene ? all.filter((entry) => entry.scene.id === sceneNamed(session, scene[1]!, example).scene.id)
            : [shotNamed(session, text, example)]
    for (const entry of chosen) found.set(entry.shot.id, entry)
  }
  if (!found.size) throw new Teach('No shot fits that.', example)
  return [...found.values()].sort((a, b) => a.number - b.number)
}

/** The kinds' names in plural, for a World line. */
const PLURAL: Record<EntityKind, string> = { character: 'characters', outfit: 'outfits', object: 'objects', place: 'places' }

/** "characters: June, Walter; objects: Cup; places: Booth" (what a wrong name is answered with). */
type Named = { name: string; kind: EntityKind; zones?: readonly { name: string }[] | ReadonlyMap<string, string> }

/** A place's zones by name: an entity's own list, or the lower-case names a script being written has collected. */
const zonesOf = (one: Named): string[] => one.zones instanceof Map ? [...one.zones.keys()] : Array.isArray(one.zones) ? one.zones.map((zone) => zone.name) : []

/** The World as one sentence: every name by kind, a place with its zones ("Small diner (zones: counter, window booth)"). */
export function worldWords(entities: Iterable<Named>): string {
  const list = [...entities]
  if (!list.length) return 'The World is empty: add the entity first (add_entity).'
  const named = (one: Named) => {
    const zones = one.kind === 'place' ? zonesOf(one) : []
    return zones.length ? `${one.name} (zones: ${zones.join(', ')})` : one.name
  }
  return `The World has ${(Object.keys(PLURAL) as EntityKind[]).filter((kind) => list.some((one) => one.kind === kind)).map((kind) => `${PLURAL[kind]}: ${list.filter((one) => one.kind === kind).map(named).join(', ')}`).join('; ')}.`
}

export function entityNamed(session: ScriptsSession, name: string, kinds?: readonly EntityKind[], example = 'read_script()'): Entity {
  const found = entityByName(session, name)
  if (!found) throw new Teach(`There is no "${name}" in the World. ${worldWords(session.entities)}`, example)
  if (kinds && !kinds.includes(found.kind)) throw new Teach(`${found.name} is a ${found.kind}, not a ${kinds.join(' or ')}.`, example)
  return found
}

/** An appearance by its label or number; none given: the entity's first. */
export function appearanceNamed(entity: Entity, ref: Ref | undefined, example: string): Appearance {
  if (ref === undefined) return entity.appearances[0]!
  const { item } = pick(entity.appearances, ref, (appearance) => appearance.label, `appearance of ${entity.name}`, example)
  return item
}

/** The scenes a list of numbers or titles names, as ids. */
export const sceneIds = (session: ScriptsSession, refs: readonly Ref[] | undefined, example: string): string[] | undefined =>
  refs?.map((ref) => sceneNamed(session, ref, example).scene.id)

// ---- the World as names, with what a script being written adds to it -----------------------------------------------------

export type WorldEntity = { id: string; name: string; kind: EntityKind; zones: Map<string, string>; looks: Map<string, string> }

/**
 * The World's names resolved to ids: entities, a place's zones and an entity's appearances by label. `put` adds what a batch of
 * changes is about to create, so a whole script resolves against its own new entities before any of them exists. With `create`, a name
 * the World lacks is made (a character unless its kind says otherwise) instead of refused: `creations` are the changes that add them
 * (put them first in a batch) and `notes` say what resolution adjusted.
 */
export function worldOf(session: ScriptsSession, options: { create?: boolean } = {}) {
  const create = options.create === true
  const byName = new Map<string, WorldEntity>()
  const byId = new Map<string, WorldEntity>()
  const put = (entity: WorldEntity) => { byName.set(key(entity.name), entity); byId.set(entity.id, entity) }
  for (const entity of session.entities) {
    put({ id: entity.id, name: entity.name, kind: entity.kind, zones: new Map(entity.zones.map((zone) => [key(zone.name), zone.id])), looks: new Map(entity.appearances.map((look) => [key(look.label), look.id])) })
  }
  const words = () => worldWords(byId.values())
  const find = (name: string) => byName.get(key(name)) ?? null
  const made: WorldEntity[] = []
  const said: string[] = []
  const note = (text: string) => { if (!said.includes(text)) said.push(text) }
  /** A new entity of that kind, put where later lookups find it. */
  const make = (name: string, kind: EntityKind): WorldEntity => {
    const one: WorldEntity = { id: uuidv7(), name: name.trim().replace(/^[#@]/, '').trim(), kind, zones: new Map(), looks: new Map() }
    put(one)
    made.push(one)
    note(`Added ${one.name} to the World as a ${kind} with no card yet: write its card${kind === 'character' ? ' (and a character\'s age and voice)' : ''} with set_entity.`)
    return one
  }
  const ensure = (name: string, kind: EntityKind): WorldEntity => find(name) ?? make(name, kind)
  /** The zone a name is, in `place` first, then in any place: a zone is a spot in a place, never an entity. */
  const zoneNamed = (place: WorldEntity | null, name: string): { id: string; place: WorldEntity } | null => {
    for (const one of [...(place ? [place] : []), ...[...byId.values()].filter((other) => other.kind === 'place' && other !== place)]) {
      const id = one.zones.get(key(name))
      if (id) return { id, place: one }
    }
    return null
  }
  const entity = (name: string, kinds?: readonly EntityKind[], example = 'read_script()'): WorldEntity => {
    const found = find(name)
    const spot = found ? null : zoneNamed(null, name)
    if (spot) throw new Teach(`"${name}" is a zone of ${spot.place.name}, not a character, object or place. Put someone there with zone="${name}" in a start, or to="${name}" in an action.`, example)
    if (!found) {
      if (create && key(name)) return make(name, kinds?.[0] ?? 'character')
      throw new Teach(`There is no "${name}" in the World. ${words()}`, example)
    }
    if (kinds && !kinds.includes(found.kind)) throw new Teach(`${found.name} is a ${found.kind}, not a ${kinds.join(' or ')}.`, example)
    return found
  }
  const zoneNames = (place: WorldEntity | null) => (place ? [...place.zones.keys()] : [...byId.values()].flatMap((one) => [...one.zones.keys()]))
  const zone = (place: WorldEntity | null, name: string, example: string): string => {
    const places = place ? [place] : [...byId.values()].filter((one) => one.kind === 'place')
    for (const one of places) {
      const found = one.zones.get(key(name))
      if (found) return found
    }
    // a spot the place has no zone for is kept as the words written ("by the sink")
    void example
    return name
  }
  const look = (owner: WorldEntity, label: string, example: string): string => {
    const found = owner.looks.get(key(label))
    if (!found) throw new Teach(`${owner.name} has no appearance "${label}". Its appearances: ${[...owner.looks.keys()].join(', ') || 'none'}.`, example)
    return found
  }
  const creations = (): ScriptsChange[] => made.map((one): ScriptsChange => ({ type: 'entity.add', entity: { id: one.id, kind: one.kind, name: one.name, card: '' } }))
  return {
    put, find, entity, zone, zoneNamed, look, byId: (id: string) => byId.get(id) ?? null, words, all: () => [...byId.values()],
    create, ensure, created: () => [...made], creations, note, notes: () => [...said],
  }
}
export type World = ReturnType<typeof worldOf>

// ---- events, start states and cameras --------------------------------------------------------------------------------

// ---- the model's own words to the script's vocabulary --------------------------------------------------------------------

/** Base forms of the words for each verb; the "-s" form of each is made from it. */
const VERB_WORDS: readonly (readonly [Verb, readonly string[]])[] = [
  ['pick-up', ['pick up', 'grab', 'take', 'lift']],
  ['set-down', ['put down', 'set down', 'place', 'lay down']],
  ['hand-to', ['give', 'hand', 'pass', 'offer']],
  ['let-go', ['drop', 'release', 'let go']],
  ['touch', ['touch', 'stroke', 'caress', 'brush', 'tap', 'pat']],
  ['rest-on', ['rest', 'lean on']],
  ['sit', ['sit', 'sit down']],
  ['stand', ['stand', 'stand up', 'get up', 'rise']],
  ['lie-down', ['lie', 'lie down', 'lie back', 'lay back']],
  ['kneel', ['kneel']],
  ['crouch', ['crouch', 'squat']],
  ['walk-to', ['walk', 'go', 'move', 'step', 'approach', 'cross']],
  ['run-to', ['run', 'rush', 'hurry']],
  ['stop', ['stop', 'halt', 'freeze']],
  ['turn-to', ['turn', 'face']],
  ['look-at', ['look', 'glance', 'stare', 'watch', 'gaze']],
  ['put-on', ['put on', 'dress', 'slip on', 'pull on']],
  ['take-off', ['take off', 'remove', 'undress', 'strip', 'slip off', 'pull off', 'unzip', 'unhook', 'unbutton']],
  ['open', ['open', 'unlock']],
  ['close', ['close', 'shut', 'lock']],
  ['enter', ['enter', 'come in', 'walk in']],
  ['leave', ['leave', 'exit', 'go out', 'walk out']],
  ['express', ['smile', 'frown', 'laugh', 'cry', 'blush', 'sigh', 'wince', 'grin', 'nod']],
]
/** Whole phrases that are only said in the third person, or with a pronoun in them. */
const VERB_PHRASES: readonly (readonly [Verb, readonly string[]])[] = [
  ['sit', ['seats herself', 'seats himself', 'seats themselves']],
  ['kneel', ['gets on her knees', 'gets on his knees', 'gets on their knees', 'drops to her knees', 'drops to his knees', 'drops to their knees']],
]
/** "pick up" -> "picks up", "crouch" -> "crouches", "cry" -> "cries". */
const thirdPerson = (phrase: string): string => {
  const [head = '', ...rest] = phrase.split(' ')
  const verb = /(s|sh|ch|x|z|o)$/.test(head) ? `${head}es` : /[^aeiou]y$/.test(head) ? `${head.slice(0, -1)}ies` : `${head}s`
  return [verb, ...rest].join(' ')
}
const VERB_FORMS = [
  ...VERB_WORDS.flatMap(([verb, bases]) => bases.flatMap((base) => [{ verb, phrase: thirdPerson(base), base: false }, { verb, phrase: base, base: true }])),
  ...VERB_PHRASES.flatMap(([verb, phrases]) => phrases.map((phrase) => ({ verb, phrase, base: false }))),
].sort((a, b) => b.phrase.length - a.phrase.length)

/** Lower case words only, one space between. */
const wordsIn = (text: string) => text.toLowerCase().replace(/[^a-z0-9'’\s-]+/g, ' ').replace(/[\s]+/g, ' ').trim()

/** The verb a text opens with (any form), else, for third-person forms only, the first found anywhere in it. */
function verbForm(text: string, bases: boolean): Verb | null {
  const flat = ` ${wordsIn(text)} `
  const forms = bases ? VERB_FORMS : VERB_FORMS.filter((form) => !form.base)
  const opening = forms.find((form) => flat.startsWith(` ${form.phrase} `))
  if (opening) return opening.verb
  const anywhere = VERB_FORMS.filter((form) => !form.base).find((form) => flat.includes(` ${form.phrase} `))
  return anywhere?.verb ?? null
}

/** Any form of a verb ("picks up", "lie_down", "kisses") to one of VERBS; `exact` when the words are a verb of VERBS as written. */
export function verbOf(words: string | undefined): { verb: Verb; exact: boolean } {
  const text = (words ?? '').trim()
  const exact = text.toLowerCase().replace(/[\s_]+/g, '-')
  if ((VERBS as readonly string[]).includes(exact)) return { verb: exact as Verb, exact: true }
  return { verb: text ? verbForm(text, true) ?? 'other' : 'other', exact: false }
}

/** The first verb a sentence says, word by word ("Lena slowly sits down" is sit), else null. */
function leadVerb(text: string): Verb | null {
  const tokens = wordsIn(text).split(' ').filter(Boolean)
  for (let at = 0; at < tokens.length; at++) {
    for (const length of [3, 2, 1]) {
      const found = verbForm(tokens.slice(at, at + length).join(' '), false)
      if (found) return found
    }
  }
  return null
}

const POSTURE_WORDS: readonly (readonly [Posture, RegExp])[] = [
  ['standing', /\b(stand|stands|standing|upright|on (?:her|his|their) feet)\b/],
  ['sitting', /\b(sit|sits|sitting|seated|perched)\b/],
  ['lying', /\b(lie|lies|lying|laying|on (?:her|his|their|the) (?:back|stomach|side)|prone|supine|reclining|sprawled)\b/],
  ['kneeling', /\b(kneel|kneels|kneeling|on (?:her|his|their) knees|on all fours)\b/],
  ['crouching', /\b(crouch|crouches|crouching|squat|squats|squatting|hunched)\b/],
  ['walking', /\b(walk|walks|walking)\b/],
  ['running', /\b(run|runs|running)\b/],
]
/** Any way a posture is said ("on her knees", "seated") to one of the postures; null when the words are none. The one said first wins. */
export function postureOf(words: string | undefined): Posture | null {
  const text = (words ?? '').toLowerCase().replace(/[_-]+/g, ' ')
  const found = POSTURE_WORDS.map(([posture, pattern]) => ({ posture, at: text.search(pattern) })).filter((one) => one.at >= 0).sort((a, b) => a.at - b.at)[0]
  return found?.posture ?? null
}

const KIND_WORDS: readonly (readonly [EntityKind, readonly string[]])[] = [
  ['character', ['character', 'person', 'people', 'man', 'woman', 'girl', 'boy', 'guy', 'lady', 'human', 'actor']],
  ['outfit', ['outfit', 'clothes', 'clothing', 'garment', 'costume', 'dress', 'underwear', 'lingerie', 'uniform']],
  ['object', ['object', 'prop', 'item', 'thing', 'tool']],
  ['place', ['place', 'room', 'location', 'set', 'setting', 'area', 'building', 'house']],
]
/** Any word for what an entity is ("person", "clothes", "room", "prop") to its kind; null when the words are none. */
export function kindOf(words: string | undefined): EntityKind | null {
  for (const word of wordsIn(words ?? '').split(' ')) {
    const plain = word.replace(/(es|s)$/, '')
    const found = KIND_WORDS.find(([, list]) => list.includes(word) || list.includes(plain) || list.includes(word.replace(/s$/, '')))
    if (found) return found[0]
  }
  return null
}

/** "left", "right", "both", "left hand", "his right hand", "both hands" as a hand; anything else none. */
function handSideOf(words: string | undefined): HandSide | 'both' | null {
  const text = wordsIn(words ?? '')
  if (/\bboth\b/.test(text)) return 'both'
  const left = /\bleft\b/.test(text)
  const right = /\bright\b/.test(text)
  return left && !right ? 'left' : right && !left ? 'right' : null
}

export type ActionInput = { subject?: string; verb?: string; object?: string; to?: string; hand?: string; text?: string; changes?: { wetness?: 'dry' | 'damp' | 'soaked'; prop?: { open?: boolean; contents?: 'full' | 'half' | 'empty'; hot?: boolean; spill?: boolean } } }
export type LineInput = { speaker: string; say: string; how?: string }
export type EventInput = ActionInput | LineInput

/** Verbs whose object or target may be a few words instead of an entity ("her hair", "the door", "camera", an appearance's label). */
const WORDS_OK: ReadonlySet<Verb> = new Set(['touch', 'rest-on', 'look-at', 'turn-to', 'put-on', 'take-off', 'express', 'other'])
const DIRECTIONS: ReadonlySet<string> = new Set(['camera', 'away', 'left', 'right', 'up', 'down'])
/** The outfits of the World an action's words name (domain/clothes.ts `garmentsNamed`). */
const garmentsIn = (world: World, words: string): WorldEntity[] => garmentsNamed(words, world.all().filter((one) => one.kind === 'outfit'))

/** The posture an action's words give its subject: only the first clause, and only when it opens with the subject's own name. */
function toldPosture(text: string, name: string): Posture | null {
  const clause = text.split(/;|,\s*(?:while|as|and then|then)\s|\s(?:while|as)\s/i)[0] ?? ''
  return key(clause).startsWith(key(name)) ? postureOf(clause.slice(name.length)) : null
}

/** The character of the World an action's words name first, by whole name; null when they name none. */
function subjectIn(world: World, text: string): string | null {
  const words = ` ${text.toLowerCase().replace(/[’']s\b/g, '').replace(/[^a-z0-9\s-]+/g, ' ')} `
  const found = world.all().filter((one) => one.kind === 'character').map((one) => ({ one, at: words.indexOf(` ${one.name.toLowerCase()} `) })).filter((hit) => hit.at >= 0).sort((a, b) => a.at - b.at)[0]
  return found?.one.name ?? null
}

/** Verbs that take someone somewhere: a zone named as their object is where they go. */
const GOES_TO: ReadonlySet<Verb> = new Set(['sit', 'lie-down', 'kneel', 'crouch', 'walk-to', 'run-to', 'set-down', 'enter'])

/**
 * The people a subject names when it names several ("Lena and Marco", "Lena, Marco"), each in the World; null when it names one, or
 * any part is not someone in the World.
 */
function jointSubjects(world: World, subject: string): WorldEntity[] | null {
  if (world.find(subject)) return null
  const parts = subject.split(/\s*(?:,|&|\band\b)\s*/i).map((part) => part.trim()).filter(Boolean)
  if (parts.length < 2) return null
  const found = parts.map((part) => world.find(part))
  if (found.every((one): one is WorldEntity => !!one)) return found
  // a script being written makes the names it does not know people: when one part is known, or each is a single name
  if (world.create && (found.some(Boolean) || parts.every((part) => /^[A-Z][\w'’-]*$/.test(part)))) return parts.map((part, at) => found[at] ?? world.entity(part, ['character']))
  return null
}

/**
 * Events as the script stores them, every name resolved to an id; an unknown name is a Teach listing the World's. An action done
 * together ("Lena and Marco walk to the bedroom door") is one action per person, the words on the first, so where each ends up
 * follows the story; the pacing counts it once.
 */
export function eventsOf(world: World, placeId: string | null, inputs: readonly EventInput[], example: string): ShotEvent[] {
  const place = placeId ? world.byId(placeId) : null
  const spread = inputs.flatMap((given): (LineInput | (ActionInput & { subject: string }))[] => {
    if ('speaker' in given) return [given]
    // an action sent without its subject is done by the character of the World its words name first ("Theo kneels…")
    const named = given.subject?.trim() || subjectIn(world, given.text ?? '')
    if (!named) throw new Teach('Say who does it: every action has a subject, a name from the World.', example)
    if (!given.subject?.trim()) world.note(`An action had no subject, so it is ${named}'s, the first name its words say.`)
    const input: ActionInput & { subject: string } = { ...given, subject: named }
    // the camera is no one in the scene: what it does belongs to the shot's camera, never to a character made of it
    if (/^(the\s+)?(camera|cam|shot|lens|frame)$/i.test(input.subject.trim())) {
      world.note(`"${input.subject}" is not someone in the scene, so that event was left out: say a camera move with the shot's camera (move: "push-in", "pan-left"…).`)
      return []
    }
    const several = jointSubjects(world, input.subject)
    return several ? several.map((one, index) => ({ ...input, subject: one.name, text: index === 0 ? input.text : '' })) : [input]
  })
  return spread.flatMap((input): ShotEvent | ShotEvent[] => {
    if ('speaker' in input) return { kind: 'line', id: uuidv7(), speaker: world.entity(input.speaker, ['character'], example).id, text: input.say, how: input.how ?? '' }
    const subject = world.entity(input.subject, undefined, example).id
    // the model's own words for the verb: any form is mapped, and words that fit none are kept as the action's text
    const words = (input.verb ?? '').trim()
    const mapped = words ? verbOf(words) : null
    const verb: Verb = mapped ? mapped.verb : input.text ? leadVerb(input.text) ?? 'other' : 'other'
    let text = input.text ?? ''
    if (mapped && verb === 'other' && !mapped.exact && !input.text) {
      text = [input.subject, words, input.object ?? input.to].filter(Boolean).join(' ')
      world.note(`"${words}" is read as other: its words are kept.`)
    }
    const hand = handSideOf(input.hand)
    // an object may be an entity, a zone of the place ("touches the counter") or, for some verbs, a few words
    const target = (name: string): string => {
      const known = world.find(name)
      if (known) return known.id
      const spot = world.zoneNamed(place, name)
      if (spot) return spot.id
      // anything else is kept as written ("the window", "her chin"): the World is not the only thing a scene can touch
      return name
    }
    // clothes coming off or going on told with the free verb ("Lena slides his jacket off"): the outfit's take-off or put-on, so who
    // wears what follows the story
    const garment = input.object !== undefined ? world.find(input.object) : null
    // a take-off whose words only do something to the thing (fasten the strap, straighten the collar) takes nothing off, and a put-on
    // whose words take it off puts nothing on: told in words only, so the states do not undress or dress anyone
    const wrongWay = text && ((verb === 'take-off' && FIXES_WORDS.test(text) && !REMOVES_WORDS.test(text)) || (verb === 'put-on' && REMOVES_WORDS.test(text) && !ON_WORDS.test(text)))
    if (wrongWay) {
      world.note(`"${clipText(text, 60)}" ${verb === 'take-off' ? 'takes nothing off' : 'puts nothing on'}, so it is told in words only (verb other); use ${verb} only for clothes coming ${verb === 'take-off' ? 'off' : 'on'}.`)
      return { kind: 'action', id: uuidv7(), subject, verb: 'other', object: garment?.id ?? (input.object === undefined ? null : target(input.object)), to: null, hand, text, changes: (input.changes ?? null) as never }
    }
    if (verb === 'other' && garment?.kind === 'outfit') {
      // only when the words say it of this garment ("slides his jacket off"), never a loose "off" elsewhere ("pushes off the kerb")
      const change: Verb | null = garmentsChanging(text, [garment], 'off').length ? 'take-off' : garmentsChanging(text, [garment], 'on').length ? 'put-on' : null
      if (change) return [{ kind: 'action', id: uuidv7(), subject, verb: change, object: garment.id, to: null, hand, text, changes: (input.changes ?? null) as never }]
    }
    // the same with the garment named only in the words: each one it names comes off (or goes on), the words on the first
    if ((verb === 'other' || verb === 'take-off' || verb === 'put-on') && input.object === undefined && text) {
      // the verb Bit gave takes off (or puts on) each garment its words name; free words only the ones they say it of
      const outfits = world.all().filter((one) => one.kind === 'outfit')
      const offs = verb === 'other' ? garmentsChanging(text, outfits, 'off') : []
      const ons = verb === 'other' && !offs.length ? garmentsChanging(text, outfits, 'on') : []
      const change: Verb | null = verb !== 'other' ? verb : offs.length ? 'take-off' : ons.length ? 'put-on' : null
      const named = verb !== 'other' ? garmentsIn(world, text) : offs.length ? offs : ons
      if (change && named.length) return named.map((outfit, index): ShotEvent => ({ kind: 'action', id: uuidv7(), subject, verb: change, object: outfit.id, to: null, hand, text: index === 0 ? text : '', changes: (input.changes ?? null) as never }))
    }
    // "sits at the counter" with the zone as its object: for a verb that goes somewhere, the zone is where it goes, so it is the `to`
    const objectZone = input.object !== undefined && !world.find(input.object) ? world.zoneNamed(place, input.object) : null
    if (objectZone && input.to === undefined && GOES_TO.has(verb)) {
      return { kind: 'action', id: uuidv7(), subject, verb, object: null, to: objectZone.id, hand, text, changes: (input.changes ?? null) as never }
    }
    let to: string | null = null
    if (input.to !== undefined) {
      const zone = place?.zones.get(key(input.to))
      const known = world.find(input.to)
      if (zone) to = zone
      else if (known) to = known.id
      else if (WORDS_OK.has(verb) && DIRECTIONS.has(key(input.to))) to = key(input.to)
      else to = world.zone(place, input.to, example)
    }
    // an action told in words whose own first clause says plainly how its subject ends up ("Mara kneels upright astride Theo's hips",
    // "Theo lies back on the pillows") keeps that posture, so where everyone is follows the story; a clause that opens with anyone
    // else's name is never read for the subject
    const told = verb === 'other' ? toldPosture(text, world.byId(subject)?.name ?? input.subject) : null
    const changes = { ...(input.changes ?? {}), ...(told ? { posture: told } : {}) }
    return { kind: 'action', id: uuidv7(), subject, verb, object: input.object === undefined ? null : target(input.object), to, hand, text, changes: Object.keys(changes).length ? changes as never : null }
  })
}

export type StartInput = { entity: string; zone?: string; on?: string; posture?: string; facing?: string; left?: string; right?: string; gaze?: string; expression?: string; wearing?: string[]; wetness?: 'dry' | 'damp' | 'soaked'; prop?: { open?: boolean; contents?: 'full' | 'half' | 'empty'; hot?: boolean; spill?: boolean }; offscreen?: boolean }

/** Words that do something to a worn thing without taking it off or putting it on. */
const FIXES_WORDS = /\b(fasten(?:s|ing)?|buckl(?:e|es|ing)|strap(?:s|ping)?|tighten(?:s|ing)?|adjust(?:s|ing)?|straighten(?:s|ing)?|settl(?:e|es|ing)|zips? up|zipping up|buttons? up|buttoning up|ties|tying|clips?|clipping|secur(?:e|es|ing))\b/i
/** Words that take a worn thing off. */
const REMOVES_WORDS = /\b(takes? off|taking off|pulls? off|pulling off|removes?|removing|slips? off|slides? off|lifts? (?:\w+ ){0,4}off|peels?|shrugs? off|unzips?|unbuttons?|unties?|unclips?|unbuckles?|unfastens?|strips?|sheds?)\b/i
const clipText = (text: string, max: number) => text.length > max ? `${text.slice(0, max - 1).trimEnd()}…` : text

/** "free", "Cup", "holding Cup", "touching her hair", "resting on Table" as a hand. */
function handOf(world: World, text: string, example: string): HandState {
  const words = text.trim()
  if (key(words) === 'free') return { action: 'free', target: null }
  const match = /^(holding|touching|resting(?: on)?)\s+(.+)$/i.exec(words)
  const action = !match ? 'holding' : match[1]!.toLowerCase().startsWith('resting') ? 'resting' : match[1]!.toLowerCase() as 'holding' | 'touching'
  const name = match ? match[2]! : words
  const known = world.find(name) ?? (action === 'holding' && world.create && !world.zoneNamed(null, name) ? world.ensure(name, 'object') : null)
  return { action, target: known?.id ?? name }
}

/** Fields over fields: a start state is kept as the few fields it states (the rest comes from the scene before). */
function mergeState(base: Partial<EntityState> | undefined, over: Partial<EntityState>): Partial<EntityState> {
  const hands = base?.hands || over.hands ? { left: over.hands?.left ?? base?.hands?.left, right: over.hands?.right ?? base?.hands?.right } : undefined
  return { ...base, ...over, ...over.where || base?.where ? { where: { ...base?.where, ...over.where } as EntityState['where'] } : {}, ...hands ? { hands: hands as EntityState['hands'] } : {} }
}

/**
 * A scene's start entries from plain fields: the entity's own fields, and an object held in a hand is told who holds it. `wear`
 * makes a worn thing the World lacks into an outfit of its own (write_script's clothes); in create mode so does the World itself,
 * else such a thing is refused.
 */
export function startOf(world: World, placeId: string | null, base: SceneStart, inputs: readonly StartInput[], example: string, wear?: (owner: WorldEntity, name: string) => WorldEntity | null): SceneStart {
  const place = placeId ? world.byId(placeId) : null
  const out: Record<string, Partial<EntityState>> = { ...base }
  for (const input of inputs) {
    const who = world.entity(input.entity, undefined, example)
    const part: Partial<EntityState> = {}
    if (input.zone !== undefined || input.on !== undefined) {
      // `on` is a thing to sit or lie on; a zone named there is where they are
      const onZone = input.on !== undefined && !world.find(input.on) ? world.zoneNamed(place, input.on) : null
      const zone = input.zone !== undefined ? world.zone(place, input.zone, example) : onZone?.id
      part.where = {
        ...zone !== undefined ? { zone } : {},
        ...input.on !== undefined && !onZone ? { on: world.find(input.on)?.id ?? input.on } : {},
      } as EntityState['where']
    }
    if (input.posture) {
      const posture = postureOf(input.posture)
      if (posture) part.posture = posture
      else world.note(`"${input.posture}" is no posture: left out`)
    }
    if (input.wearing !== undefined) {
      part.wearing = input.wearing.map((outfit) => {
        const found = world.find(outfit)
        if (found?.kind === 'outfit') return found.id
        const made = found ? null : wear?.(who, outfit) ?? (world.create ? world.ensure(outfit, 'outfit') : null)
        if (made) return made.id
        throw new Teach(`"${outfit}" is not an outfit in the World: clothes are outfits of their own (add_entity kind "outfit", or an outfit in write_script's entities). ${world.words()}`, example)
      })
    }
    if (input.facing !== undefined) {
      const direction = DIRECTIONS.has(key(input.facing))
      const known = direction ? null : world.find(input.facing)
      const spot = direction || known ? null : world.zoneNamed(place, input.facing)
      // any other words face toward what they say ("the sky", "the window")
      part.facing = direction ? key(input.facing) as 'camera' | 'away' | 'left' | 'right' | 'up' | 'down' : { toward: known?.id ?? spot?.id ?? input.facing }
    }
    if (input.gaze !== undefined) part.gaze = world.find(input.gaze)?.id ?? input.gaze
    if (input.expression !== undefined) part.expression = input.expression
    if (input.wetness !== undefined) part.wetness = input.wetness
    if (input.prop !== undefined) part.prop = { ...part.prop, ...input.prop }
    if (input.offscreen !== undefined) {
      if (who.kind !== 'character') throw new Teach(`Only a character is off screen: ${who.name} is ${who.kind === 'object' ? 'an object' : `a ${who.kind}`}.`, example)
      part.offscreen = input.offscreen
    }
    const hands = { left: input.left === undefined ? undefined : handOf(world, input.left, example), right: input.right === undefined ? undefined : handOf(world, input.right, example) }
    if (hands.left || hands.right) part.hands = hands as EntityState['hands']
    // an object put somewhere is in no one's hand: the hand that held it lets go
    if (who.kind === 'object' && (input.zone !== undefined || input.on !== undefined)) {
      part.heldBy = null
      for (const [id, state] of Object.entries(out)) {
        for (const side of ['left', 'right'] as const) {
          const hand = state.hands?.[side]
          if (hand?.action === 'holding' && hand.target === who.id) out[id] = mergeState(state, { hands: { [side]: { action: 'free', target: null } } as unknown as EntityState['hands'] })
        }
      }
    }
    out[who.id] = mergeState(out[who.id], part)
    // hands say who holds what: what a hand held before is let go unless it still holds it, and what it holds now is held by it
    for (const side of ['left', 'right'] as const) {
      const held = hands[side]
      if (!held) continue
      for (const [id, state] of Object.entries(out)) {
        if (state.heldBy?.entity === who.id && state.heldBy.hand === side && !(held.action === 'holding' && held.target === id)) out[id] = { ...state, heldBy: null }
      }
      if (held.action === 'holding' && held.target && world.byId(held.target)) out[held.target] = mergeState(out[held.target], { heldBy: { entity: who.id, hand: side } })
    }
  }
  return out
}

export type CameraInput = { angle?: CameraAngle; height?: CameraHeight; framing?: Framing; size?: Framing; move?: CameraMove; side?: string; subject?: string }

/** A camera over `base`: the fields given, `size` meaning the framing, `subject` an entity by name. */
export function cameraOf(world: World, base: Camera, input: CameraInput | undefined, example: string): Camera {
  if (!input) return base
  return {
    angle: input.angle ?? base.angle, height: input.height ?? base.height, framing: input.framing ?? input.size ?? base.framing, move: input.move ?? base.move,
    // what the camera is on: an entity of the World; anything else (a zone, a spot) is said by `side` and leaves it as it was
    side: input.side ?? base.side, subject: input.subject === undefined ? base.subject : world.find(input.subject)?.id ?? (void example, base.subject),
  }
}

// ---- words about a script ----------------------------------------------------------------------------------------------

/** The truthy fields of a record (a patch leaves out what the call did not give). */
export function given<T extends object>(fields: T): Partial<T> {
  return Object.fromEntries(Object.entries(fields).filter(([, value]) => value !== undefined)) as Partial<T>
}

export type ShotInput = { name?: string; seconds?: number; camera?: CameraInput; continues?: boolean; fresh?: boolean; sound?: string; events?: EventInput[] }

/** A shot as the change that adds it (`shot.add`, at `index` in its scene when given), every name resolved through `world`. */
export function shotChangeOf(world: World, scene: { id: string; place: string | null }, input: ShotInput, example: string, index?: number): ScriptsChange {
  return {
    type: 'shot.add',
    shot: {
      id: uuidv7(), scene: scene.id, camera: cameraOf(world, defaultCamera(), input.camera, example),
      events: eventsOf(world, scene.place, input.events ?? [], example),
      ...given({ name: input.name, seconds: input.seconds, continues: input.continues, fresh: input.fresh, sound: input.sound }),
    },
    ...index !== undefined ? { index } : {},
  }
}

export type ProblemOut = { level: 'error' | 'warning'; where: string; entity?: string; problem: string; fix: string }

/** The rule problems of a script (those `include` keeps), each with where it is and its fix; the answer is capped, `more` says how many were left out. */
export function problemsOf(session: ScriptsSession, include: (problem: RuleProblem) => boolean = () => true, limit = 12, extra: readonly RuleProblem[] = []): { list: ProblemOut[]; errors: number; more: number } {
  const shots = new Map(shotsInOrder(session).map((entry) => [entry.shot.id, entry]))
  const scenes = new Map(session.scenes.map((scene, at) => [scene.id, at + 1]))
  const found: RuleProblem[] = [...[...scriptStates(session).values()].flatMap((states) => states.problems), ...extra].filter(include)
  const out = found.map((problem): ProblemOut => {
    const shot = problem.shot ? shots.get(problem.shot) : null
    const scene = problem.scene ? scenes.get(problem.scene) : null
    return {
      level: problem.level, where: shot ? `shot ${shot.number}` : scene ? `scene ${scene}` : 'the script',
      ...problem.entity ? { entity: nameOf(session, problem.entity) } : {}, problem: problem.message, fix: problem.call ? `${problem.fix}: ${problem.call}` : problem.fix,
    }
  })
  return { list: out.slice(0, limit), errors: found.filter((problem) => problem.level === 'error').length, more: Math.max(0, out.length - limit) }
}

/** One word for a drawing slot: what the user sees in the World. */
export const drawingWord = (drawing: { item: string | null }, busy: boolean) => busy ? 'drawing' : !drawing.item ? 'missing' : 'drawn'

/** The views of an appearance with their state, one phrase each: "front drawn, side drawing, back missing". */
export function drawingsWords(kind: EntityKind, appearance: Appearance, busy: (item: string) => boolean): string {
  const slots = KIND_VIEWS[kind].flatMap((view) => {
    const drawings = appearance.drawings.filter((drawing) => drawing.view === view)
    return drawings.length
      ? drawings.map((drawing) => `${view}${drawing.side ? ` (${drawing.side})` : ''} ${drawingWord(drawing, !!drawing.item && busy(drawing.item))}`)
      : [`${view} missing`]
  })
  return slots.join(', ')
}

/** What keeps a shot from rendering, in a sentence (its rule errors, its drawings that are missing or still being drawn, an input with a problem). */
export function whyNot(session: ScriptsSession, derived: DerivedShot): string {
  const errors = derived.problems.filter((problem) => problem.level === 'error').map((problem) => `${problem.message} ${problem.fix}`)
  const need = (one: DrawingNeed) => {
    const entity = session.entities.find((candidate) => candidate.id === one.entity)
    const look = entity?.appearances.find((candidate) => candidate.id === one.appearance)
    return `${entity?.name ?? one.entity} · ${look?.label ?? one.appearance} · ${one.view} is ${one.state === 'drawing' ? 'still being drawn' : 'not drawn'}`
  }
  const drawings = derived.needs.filter((one) => one.state !== 'drawn').map(need)
  const inputs = [...derived.references, derived.first, derived.last, ...derived.voices].flatMap((input) => input?.problem ? [input.problem] : [])
  return [...errors, ...drawings, ...inputs].slice(0, 4).join(' ') || 'Its inputs are not ready.'
}

// ---- what Bit looks at and judges ----------------------------------------------------------------------------------------

/** An item by its id or its label (any case; part of a label when only one item fits). */
export function itemNamed(items: readonly ScriptsItem[], ref: Ref, example: string): ScriptsItem {
  const wanted = key(String(ref))
  const byId = items.find((item) => item.id === String(ref).trim())
  if (byId) return byId
  const exact = items.filter((item) => key(item.label) === wanted)
  // several made under one label (a frame drawn again): the newest finished one still waiting for a verdict, else the newest finished
  if (exact.length > 1) {
    const newest = [...exact].filter((item) => item.state === 'ready').sort((a, b) => b.createdAt - a.createdAt)
    const pick = newest.find((item) => needsLook(item)) ?? newest[0]
    if (pick) return pick
  }
  const found = exact.length ? exact : wanted ? items.filter((item) => key(item.label).includes(wanted)) : []
  if (found.length === 1) return found[0]!
  const listed = (list: readonly ScriptsItem[]) => list.slice(0, 8).map((item) => `"${item.label}"`).join(', ')
  if (found.length) throw new Teach(`"${ref}" fits ${found.length} pictures and takes: ${listed(found)}. Use one label in full.`, example)
  throw new Teach(`There is no drawing, frame or take called "${ref}".${items.length ? ` The newest: ${listed([...items].sort((a, b) => b.createdAt - a.createdAt))}.` : ''}`, example)
}

/** What a look or a judgement is about: a take, a shot's first frame or another picture, with the shot it belongs to when it has one. */
export type Seen = { item: ScriptsItem; what: 'take' | 'frame' | 'picture'; shot: ShotEntry | null }

/**
 * The item `look` and `judge` mean: `what` "take" (the shot's chosen ready take, the default when it has one) or "frame" (its newest
 * ready first frame, the default when it has no take), or an item by label or id (`item`, or a `what` that is no such word). Only a
 * ready one is seen.
 */
export function seenItem(session: ScriptsSession, items: readonly ScriptsItem[], input: { shot?: Ref; item?: Ref; what?: string; role?: 'first' | 'last' }, example: string): Seen {
  const word = input.what === undefined ? '' : key(input.what)
  const named = input.item ?? (word && word !== 'take' && word !== 'frame' ? input.what : undefined)
  const ready = (item: ScriptsItem) => item.state === 'ready'
  let item: ScriptsItem
  let shot: ShotEntry | null = null
  if (named !== undefined) {
    item = itemNamed(items, named, example)
    if (input.shot !== undefined) shot = shotNamed(session, input.shot, example)
    else if (item.for.shot) shot = shotsInOrder(session).find((entry) => entry.shot.id === item.for.shot) ?? null
  } else {
    if (input.shot === undefined) throw new Teach('Say which shot (shot), or which drawing, frame or take (item).', example)
    shot = shotNamed(session, input.shot, example)
    const mine = items.filter((one) => one.for.shot === shot!.shot.id)
    const chosen = mine.find((one) => one.kind === 'take' && one.id === shot!.shot.chosenTake && ready(one))
    // the shot's frames, newest first: the role asked for, else the newest frame still waiting for a verdict (the last frame once the
    // first is judged), else the newest first frame; a verdict given without a role lands on the frame that waits for one
    const frames = mine.filter((one) => one.kind === 'frame' && ready(one)).sort((a, b) => b.createdAt - a.createdAt)
    const ofRole = (role: 'first' | 'last') => frames.find((one) => one.for.role === role)
    const frame = input.role ? ofRole(input.role) : frames.find((one) => needsLook(one)) ?? ofRole('first') ?? frames[0]
    const pick = word === 'take' ? chosen : word === 'frame' ? frame : chosen ?? frame
    if (!pick) throw new Teach(word === 'take' ? `Shot ${shot.number} has no chosen finished take to see yet.` : word === 'frame' ? `Shot ${shot.number} has no finished ${input.role ?? 'first'} frame to see yet.` : `Shot ${shot.number} has no finished take or first frame to see yet.`, `read_shot(shot=${shot.number})`)
    item = pick
  }
  if (!ready(item)) throw new Teach(`"${item.label}" is ${item.state === 'failed' ? 'failed' : item.state === 'cancelled' ? 'stopped' : 'not finished yet'}, so there is nothing to see.`, 'queue(action="status")')
  return { item, what: item.kind === 'take' ? 'take' : item.kind === 'frame' ? 'frame' : 'picture', shot }
}

/** Whether the rules' own verdict on a take failed (it cannot be overridden by a model look). */
export const rulesFailed = (item: ScriptsItem) => item.check?.rules?.ok === false

/** A take's or frame's verdict as a word for a State or a read: how it stands, null when it passed. */
export function checkMark(item: ScriptsItem): string | null {
  const check = item.check
  if (check?.rules?.ok === false) return `failed the rules check: ${clip(check.rules.problems[0] ?? 'no reason given', 100)}`
  if (check && !check.ok) return `failed its check: ${clip(check.problems[0] ?? 'no reason given', 100)}`
  return !check || check.by === 'rules' ? 'unchecked' : null
}

/** Whether a take or frame still waits for someone to look at it: no verdict from the model or the user yet, and no rules failure to fix first. */
export const needsLook = (item: ScriptsItem) => !rulesFailed(item) && (!item.check || item.check.by === 'rules')

/** A shot's newest finished first frame. */
export const firstFrameOf = (items: readonly ScriptsItem[], shotId: string): ScriptsItem | undefined =>
  items.filter((item) => item.kind === 'frame' && item.for.shot === shotId && item.for.role === 'first' && item.state === 'ready').sort((a, b) => b.createdAt - a.createdAt)[0]
