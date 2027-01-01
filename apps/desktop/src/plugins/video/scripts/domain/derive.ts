import { editStyleOf, pictureName, type EditStyle } from '~/lib/image-inference/edit-style'
import { framesForSeconds } from '~/lib/h3/grid'
import { KIND_VIEWS } from '../contracts/types'
import { specPrompt } from '~/lib/h3/prompt'
import type { H3Spec } from '~/lib/h3/types'
import { shotSentences } from '~/lib/video/h3-prompt'
import type { H3Blocking, H3BlockingBox, H3BlockingEntity, H3BlockingFacing, H3Line, H3ReferenceAudio, H3ReferencePicture, H3Speaker, H3Words } from '~/lib/video/types'
import type { ItemSide } from '../contracts/storage'
import type {
  Appearance, Camera, CameraMove, Drawing, DrawingView, Entity, EntityKind, EntityState, Facing, Framing, Scene, ScriptsItem, ScriptsSession, Shot, ShotEvent, StateSnapshot, TakeBasis, LoraChoice, Verb,
} from '../contracts/types'
import type { PromptStyle } from '~/lib/engines'
import { BARE_WORDS, garmentPlace, type GarmentPlace, garmentsChanging, OFF_WORDS, shownGarments, undressingIn } from './clothes'
import { countTag, normalizeTags, tagsFromWords } from './tags'
import { faintSoundscape, H3_CONTINUE_FRAMES, H3_SECONDS, H3_WORDS_PER_SECOND, h3SecondsOf } from '~/lib/video/h3'
import { H3_FRAMES_24GB } from '~/lib/video/h3-limits'
import { adultOf, editEngineOf, flowOf } from './defaults'
import { eventSentence, leftThingSentences, nameOf, type RuleProblem, scriptStates, type ShotStates, stateSentences, wearerOf, wornSentence } from './state'
import { environmentWords } from './conditions'
import { expectationsOf, type PeopleExpectation } from './check'
import { plausibilityOf } from './plausibility'

/**
 * What a shot's render is made of, worked out from the World and the shot's events and nothing else: the drawings it
 * needs, its references, first and last frames, voices, blocking, prompt, problems and a key that changes whenever any of that does.
 * Pure: the session and its items in, the derived shot out. Nothing here is judged by a model; a drawing counts as soon as it is drawn.
 */

// ---- Types ---------------------------------------------------------------------------------------------------------

export type DerivedInput = {
  role: 'reference' | 'first' | 'last' | 'voice'
  item: string | null
  side: ItemSide | null
  label: string
  source: string
  entity: string | null
  appearance: string | null
  view: DrawingView | null
  pinned: boolean
  problem: string | null
}

export type DrawingNeed = {
  entity: string
  appearance: string
  view: DrawingView
  side: string | null
  drawing: Drawing | null
  /** missing: no picture; drawing: being drawn; drawn: ready, and used by the shots */
  state: 'missing' | 'drawing' | 'drawn'
}

export type DerivedShot = {
  shot: Shot
  scene: Scene
  number: number
  sceneNumber: number
  states: ShotStates
  needs: DrawingNeed[]
  /** The dressed looks the shot shows: one picture per visible character per set of worn things (`dressedLooksOf`). */
  looks: DressedLook[]
  references: DerivedInput[]
  first: DerivedInput | null
  /**
   * The take this shot carries on from, when it continues one (`continuesOf`): the take before's chosen ready take, its revision and how
   * many of its last frames the shot opens with (the continuation pins frame 0 itself, so `first` is not sent). Null: none, or the take
   * before has no ready chosen take (then `first` carries the problem).
   */
  continuation: { take: string; rev: number; frames: number } | null
  /** Whether the shot continues the one before (`continuesOf`). */
  continues: boolean
  /** A cut inside a scene: the shot follows another of its scene without continuing it, so its first frame is drawn from that one's end. */
  cuts: boolean
  /** For a cut: the chosen ready take of the shot before in its scene (its end frame is the room a moment earlier); null until it has one. */
  cutFrom: { take: string; rev: number } | null
  last: DerivedInput | null
  /**
   * Whether the shot should end on a scene drawing (its last frame): the script is not continuous, the shot has an action, lasts 4
   * seconds or more, pins no last frame and ends on another moment than it opens on, so the model is held to where the shot ends.
   */
  wantsLast: boolean
  voices: DerivedInput[]
  blocking: H3Blocking
  /**
   * Whether the shot should start from a scene drawing (its first frame): every shot that does not continue a take (a scene's first,
   * one set fresh) and pins no first frame, unless it is set to References; the picture anchors the room and everyone in it, which
   * H3 otherwise invents from the references (a second raincoat on the hooks).
   */
  wantsFrame: boolean
  /** What H3 is told, as fields: the shot's sentences, its lines by speaker, the style; MiniMax's own format is written from them. */
  words: H3Words
  /** The exact prompt the take sends (`specPrompt` of the spec), or the user's own. */
  prompt: string
  problems: RuleProblem[]
  ready: boolean
  key: string
  /**
   * The LoRAs the shot runs with (`shotLoras`): `picture` for its scene drawings on the edit engine, `video` for its takes, after the
   * script's own; their trigger words open the caption and the take's words.
   */
  loras: { picture: LoraChoice[]; video: LoraChoice[] }
}

/** What a derivation reads beyond the script: whether the workspace allows adult content (its NSFW setting; absent: it does not). */
export type DeriveOptions = { adult?: boolean }

/** The most reference pictures H3 takes. */
const MAX_REFERENCES = 9
/** The most pictures the image edit engine takes besides the one it changes. */
const MAX_FRAME_REFERENCES = 7
const DRAW_FIX = 'Draw it: ask Bit, or Draw in World'

// ---- Small helpers -------------------------------------------------------------------------------------------------

const itemIndex = (items: readonly ScriptsItem[]) => new Map(items.map((item) => [item.id, item]))
const entityById = (session: ScriptsSession, id: string | null): Entity | null => (id ? session.entities.find((entity) => entity.id === id) ?? null : null)
const sentence = (text: string) => (/[.!?…"”]$/.test(text.trim()) ? text.trim() : `${text.trim()}.`)
const isReady = (item: ScriptsItem | undefined): item is ScriptsItem => item?.state === 'ready'
const newest = (items: readonly ScriptsItem[]) => items.reduce<ScriptsItem | null>((best, item) => (!best || item.createdAt >= best.createdAt ? item : best), null)

/** A speaker named in a line is an entity id; an older or hand-written one may be the name. */
function speakerEntity(session: ScriptsSession, speaker: string): Entity | null {
  const wanted = speaker.trim().replace(/^@/, '').toLowerCase()
  return entityById(session, speaker) ?? session.entities.find((entity) => entity.name.toLowerCase() === wanted) ?? null
}

/** The shots in story order with their numbers (scenes in order, each scene's shots in order). */
function storyShots(session: ScriptsSession): { shot: Shot; scene: Scene; number: number; sceneNumber: number }[] {
  const out: { shot: Shot; scene: Scene; number: number; sceneNumber: number }[] = []
  session.scenes.forEach((scene, index) => {
    for (const shot of session.shots) if (shot.scene === scene.id) out.push({ shot, scene, number: out.length + 1, sceneNumber: index + 1 })
  })
  return out
}

/** The appearance an entity is in for a scene: the state's, the scene's choice, one made for this scene, one for every scene, else its first. */
function appearanceIn(entity: Entity, scene: Scene, state: EntityState | undefined): Appearance | null {
  const chosen = state?.appearance ?? scene.appearances[entity.id] ?? null
  return (
    entity.appearances.find((appearance) => appearance.id === chosen) ??
    entity.appearances.find((appearance) => appearance.scenes.includes(scene.id)) ??
    entity.appearances.find((appearance) => appearance.scenes.length === 0) ??
    entity.appearances[0] ??
    null
  )
}

const drawingOf = (appearance: Appearance, view: DrawingView, side: string | null): Drawing | null =>
  appearance.drawings.find((drawing) => drawing.view === view && drawing.side === side) ?? null

/** Where a drawing stands for the shots: none (or a failed one), being drawn, or drawn and used. */
function needStateOf(drawing: Drawing | null, items: Map<string, ScriptsItem>): DrawingNeed['state'] {
  const item = drawing?.item ? items.get(drawing.item) : undefined
  if (!item) return 'missing'
  if (item.state === 'ready') return 'drawn'
  return item.state === 'queued' || item.state === 'running' ? 'drawing' : 'missing'
}

// ---- Which drawings a state needs ------------------------------------------------------------------------------------

const isClose = (framing: Framing) => framing === 'close' || framing === 'extreme-close'

/**
 * The view of a character a shot sends: its face in a close shot, its back when it faces away, its side when side-on, else its front
 * (someone turned toward another person too: a three-quarter picture adds a drawing no take needed, and the front holds them as well).
 */
function characterView(facing: Facing, framing: Framing): DrawingView {
  if (isClose(framing)) return 'face'
  if (facing === 'away') return 'back'
  if (facing === 'left' || facing === 'right') return 'side'
  return 'front'
}

/**
 * The one view of an entity a shot sends H3 and the frame editor: one picture per person or thing, so nobody is drawn twice. An outfit
 * is seen from behind when its wearer faces away.
 */
function referenceView(entity: Entity, state: EntityState, framing: Framing, snapshot: StateSnapshot): DrawingView {
  if (entity.kind === 'character') return characterView(state.facing, framing)
  if (entity.kind === 'outfit') return wearerOf(snapshot, entity.id)?.facing === 'away' ? 'back' : 'front'
  return entity.kind === 'object' ? 'front' : 'wide'
}

/** The drawings a state needs: the front, which every other view is drawn from, and the view the camera sees. */
function viewsFor(entity: Entity, state: EntityState, framing: Framing, snapshot: StateSnapshot): DrawingView[] {
  if (entity.kind === 'place') return []
  if (entity.kind === 'object') return ['front']
  const view = referenceView(entity, state, framing, snapshot)
  return view === 'front' ? ['front'] : ['front', view]
}

/**
 * An entity's whole reference sheet, drawn when asked for (draw_sheet; the drive draws only the views its shots need): a character's turnaround and
 * face, an outfit's front and back, an object's front and side, a place's wide plate from the main side and from every camera side
 * its shots name.
 */
export function sheetSlots(session: ScriptsSession, entity: Entity): { view: DrawingView; side: string | null }[] {
  if (entity.kind === 'character') return KIND_VIEWS.character.map((view) => ({ view, side: null }))
  if (entity.kind === 'outfit') return [{ view: 'front', side: null }, { view: 'back', side: null }]
  if (entity.kind === 'object') return [{ view: 'front', side: null }, { view: 'side', side: null }]
  const scenes = new Set(session.scenes.filter((scene) => scene.place === entity.id).map((scene) => scene.id))
  const sides = [...new Set(session.shots.filter((shot) => scenes.has(shot.scene) && shot.camera.side).map((shot) => shot.camera.side!))]
  return [{ view: 'wide', side: null }, ...sides.map((side) => ({ view: 'wide' as const, side }))]
}

/**
 * The model a shot renders on: its own choice, else References when it continues a take (its pictures go in beside the continuation),
 * else Frames when it has a first frame to start from, else References.
 */
export const effectiveModel = (shot: Shot, first: DerivedInput | null, continuation: DerivedShot['continuation'] = null): 'references' | 'frames' =>
  shot.model === 'auto' || !shot.model ? (continuation ? 'references' : first?.item ? 'frames' : 'references') : shot.model

/**
 * Whether a shot continues the one before it: it says so, or the script is continuous and the shot follows another in its scene,
 * is not set fresh and has no first frame pinned.
 */
export function continuesOf(session: ScriptsSession, shot: Shot, previousInScene: Shot | null): boolean {
  return shot.continues || (flowOf(session) === 'continuous' && previousInScene !== null && !shot.fresh && !shot.pins.first)
}

/** The entity ids a shot's own take-offs and put-ons handle: clothes it handles are always named in its words. */
function keptClothes(shot: Shot): string[] {
  return [...new Set(shot.events.flatMap((event) => event.kind === 'action' && (event.verb === 'take-off' || event.verb === 'put-on') ? [event.object, event.to].filter((one): one is string => !!one) : []))]
}

/**
 * Entity ids seen in a snapshot: present, never the place, never someone off screen (heard, not seen), nor what someone off screen
 * wears or holds.
 */
function presentIn(session: ScriptsSession, ...snapshots: StateSnapshot[]): string[] {
  const ids: string[] = []
  for (const snapshot of snapshots) {
    for (const [id, state] of Object.entries(snapshot)) {
      const entity = entityById(session, id)
      const unseen = state.offscreen || (state.heldBy && snapshot[state.heldBy.entity]?.offscreen) || (entity?.kind === 'outfit' && wearerOf(snapshot, id)?.offscreen)
      // clothes taken off and left lying (nobody wears or holds them) are no reference: given one, a picture or a take puts them back
      // on someone; the words can still say where they lie
      const shed = entity?.kind === 'outfit' && !wearerOf(snapshot, id) && !state.heldBy
      if (state.present && !unseen && !shed && entity && entity.kind !== 'place' && !ids.includes(id)) ids.push(id)
    }
  }
  return ids
}

/** The entities the shot's events are about, in the order they first act or speak. */
function subjectsOf(session: ScriptsSession, shot: Shot): string[] {
  const ids: string[] = []
  for (const event of shot.events) {
    const entity = speakerEntity(session, event.kind === 'action' ? event.subject : event.speaker)
    if (entity && !ids.includes(entity.id)) ids.push(entity.id)
  }
  return ids
}

/** Present entities with the events' subjects first. */
function orderedPresent(session: ScriptsSession, shot: Shot, ids: readonly string[]): string[] {
  const subjects = subjectsOf(session, shot).filter((id) => ids.includes(id))
  return [...subjects, ...ids.filter((id) => !subjects.includes(id))]
}

/** Words of a body, which make a camera side a description of a shot, not a side of the room. */
const BODY_WORDS_RE = /\b(shoulders?|back|head|face|hands?|arms?|legs?|feet|foot|eyes?|chest|waist|hips?)\b/i

/**
 * The side of the room a plate is drawn from, when a camera's side is one: none when it names a character, a body part or runs over
 * six words (a description of the shot, which the camera words carry instead).
 */
export function plateSide(session: ScriptsSession, side: string | null | undefined): string | null {
  const text = side?.trim()
  if (!text) return null
  const words = (session.entities.find((one) => one.id === text)?.name ?? text).trim()
  if (words.split(/\s+/).length > 6 || BODY_WORDS_RE.test(words)) return null
  const named = session.entities.some((one) => one.kind === 'character' && (one.id === text || new RegExp(`\\b${one.name.split(/\s+/)[0]!.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'i').test(words)))
  return named ? null : text
}

/** A side of the room as a plate's words: "seen from the bread racks", never "from the from the bread racks side". */
export function sideSeen(side: string): string {
  const rest = side.trim().replace(/^(?:from\s+)?(?:the\s+)?/i, '').replace(/\s+side$/i, '')
  return `seen from ${/^(a|an|his|her|their|its|my|our)\b/i.test(rest) || /['’]s\b/.test(rest.split(/\s+/)[0] ?? '') ? '' : 'the '}${rest}`
}

/** `side`: the camera side the place's plate is drawn from (null: the wide plate), only for a shot that composes its own first frame. */
function needsOf(session: ScriptsSession, shot: Shot, scene: Scene, states: ShotStates, items: Map<string, ScriptsItem>, side: string | null): DrawingNeed[] {
  const needs: DrawingNeed[] = []
  const add = (entity: Entity, appearance: Appearance, view: DrawingView, side: string | null) => {
    if (needs.some((need) => need.entity === entity.id && need.appearance === appearance.id && need.view === view && need.side === side)) return
    const drawing = drawingOf(appearance, view, side)
    needs.push({ entity: entity.id, appearance: appearance.id, view, side, drawing, state: needStateOf(drawing, items) })
  }
  for (const id of orderedPresent(session, shot, presentIn(session, states.start, states.end))) {
    const entity = entityById(session, id)
    if (!entity) continue
    for (const state of [states.start[id], states.end[id]]) {
      const appearance = state ? appearanceIn(entity, scene, state) : null
      if (!state || !appearance) continue
      const snapshot = state === states.start[id] ? states.start : states.end
      // a worn thing is never drawn on its own: its wearer's look shows it
      if (entity.kind === 'outfit' && wearerOf(snapshot, id)) continue
      // someone wearing something is shown by their dressed look, made from their front: the front is all they need drawn
      if (entity.kind === 'character' && wornIn(session, state).length) { add(entity, appearance, 'front', null); continue }
      for (const view of viewsFor(entity, state, shot.camera.framing, snapshot)) add(entity, appearance, view, null)
    }
  }
  const place = entityById(session, scene.place)
  const placeAppearance = place ? appearanceIn(place, scene, undefined) : null
  // a side plate whose people count failed after its redo (a person in an empty room) gives way to the main plate
  const sidePlate = side && placeAppearance ? drawingOf(placeAppearance, 'wide', side)?.item : null
  const failed = sidePlate ? items.get(sidePlate) : undefined
  const counted = failed?.state === 'ready' && failed.check?.by === 'rules' && failed.check.signals?.frames === 1 && !failed.check.ok
  if (place && placeAppearance) add(place, placeAppearance, 'wide', counted ? null : side)
  return needs
}

function needProblem(session: ScriptsSession, scene: Scene, shot: Shot, need: DrawingNeed): RuleProblem {
  const entity = entityById(session, need.entity)
  const appearance = entity?.appearances.find((one) => one.id === need.appearance)
  const where = !appearance || /^as written$/i.test(appearance.label.trim()) ? '' : ` in ${appearance.label}`
  const from = need.side && entity?.kind === 'place' ? ` from the ${need.side} side` : ''
  return {
    level: 'error', scene: scene.id, shot: shot.id, entity: need.entity, event: null,
    message: need.state === 'drawing' ? `${entity?.name ?? 'Someone'}'s ${need.view} drawing${where}${from} is still being drawn` : `${entity?.name ?? 'Someone'} has no ${need.view} drawing${where}${from}`,
    fix: need.state === 'drawing' ? 'Wait for it to finish' : DRAW_FIX,
  }
}

// ---- Inputs ----------------------------------------------------------------------------------------------------------

const input = (role: DerivedInput['role'], over: Partial<DerivedInput> & Pick<DerivedInput, 'label' | 'source'>): DerivedInput => ({
  role, item: null, side: null, entity: null, appearance: null, view: null, pinned: false, problem: null, ...over,
})

function labelOf(session: ScriptsSession, need: DrawingNeed): string {
  const entity = entityById(session, need.entity)
  const appearance = entity?.appearances.find((one) => one.id === need.appearance)
  return `${entity?.name ?? 'Unknown'} · ${appearance?.label ?? 'As written'} · ${need.view}`
}

/** The need an entity's reference is drawn from: its drawing in the view the camera sees at the shot's start, in the appearance it starts in. */
function referenceNeed(session: ScriptsSession, shot: Shot, scene: Scene, state: StateSnapshot, needs: readonly DrawingNeed[], id: string): DrawingNeed | null {
  const entity = entityById(session, id)
  const own = state[id]
  if (!entity) return null
  const appearance = appearanceIn(entity, scene, own)?.id
  const ofEntity = needs.filter((need) => need.entity === id && (!appearance || need.appearance === appearance))
  const view = own ? referenceView(entity, own, shot.camera.framing, state) : entity.kind === 'place' ? 'wide' : 'front'
  return ofEntity.find((need) => need.view === view) ?? null
}

/** The outfits a state says someone wears, each once, in a fixed order (what makes a look's set). */
const wornIn = (session: ScriptsSession, state: EntityState): string[] =>
  [...new Set((state.wearing ?? []).filter((worn) => entityById(session, worn)?.kind === 'outfit'))].sort()

/**
 * A dressed look: one picture of one character in one appearance wearing one set of things (garments, a wig, an accessory). Its front
 * is an edit of exactly one picture, `source`: the appearance's front for the first look of a character, else the front of the earlier
 * look that shares the most worn things with it (`from`), told in words what comes off, what goes on (each thing's name and card) and
 * what shows now underneath; no garment picture is ever used. Another view of a look is an edit of that look's front. `set` names the
 * person, look, view and what is worn; `key` adds the pictures and words it is made from (the front at its revision, each worn thing's
 * name and card, the source look's key), so one look is reused by every shot that shows it, and a redrawn front, a changed garment or
 * a changed source makes a new one. `target`: the picture a shot uses (else a look made only to dress the next one from); `roles`: the
 * states of the shot that show it.
 */
export type DressedLook = {
  entity: string; appearance: string; view: DrawingView; wearing: string[]
  base: string | null; from: { set: string; key: string; wearing: string[] } | null; source: string | null
  set: string; key: string; item: string | null; state: 'ready' | 'making' | 'missing'; target: boolean; roles: ('start' | 'end')[]
  /** the states of the shot whose picture this look is (its start, its end); `roles` also holds those it is only dressed for */
  uses: ('start' | 'end')[]
}

/** What a dressed look item keeps in its recipe (`recipe.dressed`): what it is for, what it was edited from and the key it was made for. */
export type DressedRecipe = { entity: string; appearance: string; view: DrawingView; wearing: string[]; from: string[] | null; set: string; key: string }

/** A pool item's dressed look record, when it is one. */
export const dressedOf = (item: Pick<ScriptsItem, 'recipe'>): DressedRecipe | null => {
  const dressed = item.recipe?.dressed as unknown
  return dressed && typeof dressed === 'object' && typeof (dressed as DressedRecipe).key === 'string' ? dressed as DressedRecipe : null
}

/** The script's states, computed once per session object. */
const statesCache = new WeakMap<ScriptsSession, Map<string, ShotStates>>()
const statesOf = (session: ScriptsSession) => { let found = statesCache.get(session); if (!found) { found = scriptStates(session); statesCache.set(session, found) } return found }

/**
 * The sets a character wears, in the order the story first shows them (each shot's start, then its end), by appearance: the chain its
 * dressed looks are made in.
 */
function wornSets(session: ScriptsSession, entityId: string): { appearance: string; wearing: string[] }[] {
  const entity = entityById(session, entityId)
  if (entity?.kind !== 'character') return []
  const states = statesOf(session)
  const sets: { appearance: string; wearing: string[] }[] = []
  for (const { shot, scene } of storyShots(session)) {
    const shotStates = states.get(shot.id)
    for (const one of [shotStates?.start[entityId], shotStates?.end[entityId]]) {
      if (!one?.present || one.offscreen) continue
      const wearing = wornIn(session, one)
      const appearance = appearanceIn(entity, scene, one)
      if (!wearing.length || !appearance) continue
      if (!sets.some((set) => set.appearance === appearance.id && set.wearing.join() === wearing.join())) sets.push({ appearance: appearance.id, wearing })
    }
  }
  return sets
}

/**
 * The earlier set a set is dressed from: the one sharing the most worn things with it (the latest of those tied), none when nothing is
 * shared (then the appearance's front).
 */
export function sourceSet<T extends { wearing: readonly string[] }>(earlier: readonly T[], wearing: readonly string[]): T | null {
  let best: T | null = null
  let most = 0
  for (const one of earlier) {
    const shared = one.wearing.filter((worn) => wearing.includes(worn)).length
    if (shared > 0 && shared >= most) { best = one; most = shared }
  }
  return best
}

/**
 * The order a character's looks in one appearance are made in, least covered first: their worn sets (as sets) by size, story order on
 * ties, so a look is dressed by putting things on, never by taking them off (a helmet taken off in an edit leaves invented hair).
 * When the sets share a core that is not one of them, the core comes first: a look only ever made to dress the others from.
 */
export function lookChain(sets: readonly (readonly string[])[]): string[][] {
  const unique: string[][] = []
  for (const set of sets) {
    const sorted = [...new Set(set)].sort()
    if (!unique.some((one) => one.join() === sorted.join())) unique.push(sorted)
  }
  const core = unique.length > 1 ? unique.reduce((shared, set) => shared.filter((id) => set.includes(id))) : []
  const all = core.length && !unique.some((set) => set.join() === core.join()) ? [core, ...unique] : unique
  return all.map((set, at) => ({ set, at })).sort((a, b) => a.set.length - b.set.length || a.at - b.at).map((one) => one.set)
}

/** The largest earlier set wholly inside a set (the latest of those as large), so the look adds only what goes on; none when no set is. */
export function largestSubset<T extends { wearing: readonly string[] }>(earlier: readonly T[], wearing: readonly string[]): T | null {
  let best: T | null = null
  for (const one of earlier) {
    if (one.wearing.length < wearing.length && one.wearing.every((id) => wearing.includes(id)) && (!best || one.wearing.length >= best.wearing.length)) best = one
  }
  return best
}

/** The dressed look item made for a key: the newest ready one, else whether one is being made. */
function lookItem(items: readonly ScriptsItem[], key: string): { item: string | null; state: DressedLook['state'] } {
  const made = items.filter((item) => item.kind === 'drawing' && dressedOf(item)?.key === key)
  const ready = newest(made.filter((item) => item.state === 'ready'))
  return { item: ready?.id ?? null, state: ready ? 'ready' : made.some((item) => item.state === 'queued' || item.state === 'running') ? 'making' : 'missing' }
}

/** A worn thing's words as a look's key holds them: a changed name or card makes the look again. */
const outfitWords = (session: ScriptsSession, id: string) => { const outfit = entityById(session, id); return [id, hashOf(`${outfit?.name ?? ''}|${outfit?.card ?? ''}`)] }

/** The fronts of a character's looks in one appearance, in chain order, with their sources, keys and items. */
function frontLooks(session: ScriptsSession, items: readonly ScriptsItem[], entityId: string, appearanceId: string): DressedLook[] {
  const entity = entityById(session, entityId)
  const appearance = entity?.appearances.find((one) => one.id === appearanceId)
  if (!entity || !appearance) return []
  const byId = itemIndex(items)
  const frontDrawing = appearance.drawings.find((drawing) => drawing.view === 'front' && drawing.side === null && drawing.item)
  const base = isReady(frontDrawing?.item ? byId.get(frontDrawing.item) : undefined) ? frontDrawing!.item : null
  const fronts: DressedLook[] = []
  for (const wearing of lookChain(wornSets(session, entityId).filter((set) => set.appearance === appearanceId).map((set) => set.wearing))) {
    const from = largestSubset(fronts, wearing) ?? sourceSet(fronts, wearing)
    const set = hashOf(canonical({ entity: entityId, appearance: appearanceId, view: 'front', wearing }))
    const key = hashOf(canonical({ set, base: base ? [base, byId.get(base)?.rev ?? null] : null, wearing: wearing.map((id) => outfitWords(session, id)), from: from?.key ?? null }))
    const made = lookItem(items, key)
    fronts.push({
      entity: entityId, appearance: appearanceId, view: 'front', wearing, base, from: from ? { set: from.set, key: from.key, wearing: from.wearing } : null,
      source: from ? from.item : base, set, key, ...made, target: false, roles: [], uses: [],
    })
  }
  return fronts
}

/**
 * The dressed looks a shot needs: for every visible character wearing something at its start (and its end), the look in the view the
 * camera sees (`target`), with every look it is dressed from before it, in the order they are made. A character wearing nothing has
 * none: its own drawing is its picture.
 */
export function dressedLooksOf(
  session: ScriptsSession, shot: Shot, scene: Scene, states: Pick<ShotStates, 'start' | 'end'>, items: readonly ScriptsItem[],
): DressedLook[] {
  const looks: DressedLook[] = []
  const add = (look: DressedLook, role: 'start' | 'end', target: boolean) => {
    const known = looks.find((one) => one.key === look.key)
    const one = known ?? { ...look, roles: [], uses: [], target: false }
    if (!one.roles.includes(role)) one.roles.push(role)
    // the picture of this state only when it is the look worn in it, never when it is only what a later look is dressed from
    if (target && !one.uses.includes(role)) one.uses.push(role)
    one.target ||= target
    if (!known) looks.push(one)
  }
  for (const [role, state] of [['start', states.start], ['end', states.end]] as const) {
    for (const [id, one] of Object.entries(state)) {
      const entity = entityById(session, id)
      if (entity?.kind !== 'character' || !one.present || one.offscreen) continue
      const wearing = wornIn(session, one)
      const appearance = appearanceIn(entity, scene, one)
      if (!wearing.length || !appearance) continue
      const fronts = frontLooks(session, items, id, appearance.id)
      const front = fronts.find((look) => look.wearing.join() === wearing.join())
      if (!front) continue
      // the chain it is dressed from, the first first
      const chain: DressedLook[] = [front]
      for (let at = front; at.from;) { const before = fronts.find((look) => look.key === at.from!.key); if (!before) break; chain.unshift(before); at = before }
      const view = referenceView(entity, one, shot.camera.framing, state)
      for (const link of chain) add(link, role, view === 'front' && link === front)
      if (view !== 'front') {
        const set = hashOf(canonical({ entity: id, appearance: appearance.id, view, wearing }))
        const key = hashOf(canonical({ front: front.key, view }))
        add({ ...front, view, from: { set: front.set, key: front.key, wearing }, source: front.item, set, key, ...lookItem(items, key), target: true, roles: [], uses: [] }, role, true)
      }
    }
  }
  return looks
}

/** Whether a shot needs a dressed look made: it shows the shot's start (its references, its first frame), or its end when the shot wants a last frame. */
export const lookNeeded = (look: Pick<DressedLook, 'roles'>, wantsLast: boolean) => look.roles.includes('start') || (wantsLast && look.roles.includes('end'))

/** The dressed look a shot uses for a character in one of its states, when it wears something there. */
const lookIn = (looks: readonly DressedLook[], entity: string, role: 'start' | 'end') => looks.find((look) => look.entity === entity && look.uses.includes(role)) ?? null

/** Whether an entity is something a visible person wears in this state: it is shown on them, never as a picture of its own. */
const isWorn = (session: ScriptsSession, state: StateSnapshot, id: string) => entityById(session, id)?.kind === 'outfit' && !!wearerOf(state, id)

/**
 * The shot's reference pictures: one per character (its dressed look when it wears something, else its own drawing), then the
 * objects and the place; a worn garment is never one of its own.
 */
function referencesOf(session: ScriptsSession, shot: Shot, scene: Scene, states: ShotStates, needs: DrawingNeed[], items: Map<string, ScriptsItem>, looks: readonly DressedLook[]): DerivedInput[] {
  if (shot.pins.references) {
    return shot.pins.references.slice(0, MAX_REFERENCES).map((id) => {
      const item = items.get(id)
      return input('reference', {
        item: id, label: item?.label ?? 'Missing picture', source: 'pinned', entity: item?.for.entity ?? null, appearance: item?.for.appearance ?? null, view: item?.for.view ?? null,
        pinned: true, problem: isReady(item) ? null : 'A pinned reference picture is missing or not ready',
      })
    })
  }
  const chosen: DerivedInput[] = []
  for (const id of [...new Set(needs.map((need) => need.entity))]) {
    const state = states.start[id] ? states.start : states.end
    if (isWorn(session, state, id)) continue
    const look = lookIn(looks, id, states.start[id] ? 'start' : 'end')
    if (look) {
      if (look.item && !chosen.some((one) => one.item === look.item)) {
        chosen.push(input('reference', { item: look.item, label: `${nameOf(session, id)}, dressed`, source: 'dressed look', entity: id, appearance: look.appearance, view: look.view }))
      }
      continue
    }
    const need = referenceNeed(session, shot, scene, state, needs, id)
    const item = need?.state === 'drawn' ? need.drawing?.item ?? null : null
    if (!need || !item || chosen.some((one) => one.item === item)) continue
    chosen.push(input('reference', { item, label: labelOf(session, need), source: 'drawing', entity: need.entity, appearance: need.appearance, view: need.view }))
  }
  return chosen.slice(0, MAX_REFERENCES)
}

/** A pinned picture; a take is used by its last frame. */
function pinnedInput(role: 'first' | 'last', id: string, items: Map<string, ScriptsItem>): DerivedInput {
  const item = items.get(id)
  return input(role, {
    item: id, side: item?.kind === 'take' ? 'end.png' : null, label: item?.label ?? 'Missing picture', source: 'pinned', pinned: true,
    problem: isReady(item) ? null : `The pinned ${role} frame is missing or not ready`,
  })
}

function framesFor(items: readonly ScriptsItem[], shotId: string, role: 'first' | 'last'): ScriptsItem | null {
  return newest(items.filter((item) => item.kind === 'frame' && item.state === 'ready' && item.for.shot === shotId && item.for.role === role))
}

function firstOf(shot: Shot, continued: boolean, previous: { shot: Shot; number: number } | null, items: readonly ScriptsItem[], byId: Map<string, ScriptsItem>): DerivedInput | null {
  if (shot.pins.first) return pinnedInput('first', shot.pins.first, byId)
  if (continued) {
    if (!previous) return input('first', { label: 'End of the shot before', source: 'continues', problem: 'The first shot has no shot before it to continue' })
    const take = previous.shot.chosenTake ? byId.get(previous.shot.chosenTake) : undefined
    if (!isReady(take)) {
      return input('first', { label: `End of shot ${previous.number}`, source: 'continues', problem: `Shot ${previous.number} has no chosen take to continue from` })
    }
    return input('first', { item: take.id, side: 'end.png', label: `End of shot ${previous.number}`, source: `continues shot ${previous.number}'s take` })
  }
  const frame = framesFor(items, shot.id, 'first')
  return frame ? input('first', { item: frame.id, label: 'First frame', source: 'composed from the start state' }) : null
}

/** The continuation of a continued shot: the take before's chosen ready take, nothing when there is none (then `first` says so). */
function continuationOf(shot: Shot, continued: boolean, previous: { shot: Shot } | null, byId: Map<string, ScriptsItem>): DerivedShot['continuation'] {
  if (!continued || shot.pins.first || !previous) return null
  const take = previous.shot.chosenTake ? byId.get(previous.shot.chosenTake) : undefined
  if (!isReady(take)) return null
  return { take: take.id, rev: take.rev, frames: Math.max(1, Math.min(H3_CONTINUE_FRAMES, framesForSeconds(shot.seconds) - 1)) }
}

/** Whether the shot ends on another moment than it opens on: its last action says other words than its first, or the end state differs from the start. */
function endsElsewhere(shot: Shot, states: ShotStates): boolean {
  const actions = shot.events.filter((event) => event.kind === 'action')
  if (!actions.length) return false
  const first = actions[0]!
  const last = actions.at(-1)!
  return last.text.trim() !== first.text.trim() || canonical(states.start) !== canonical(states.end)
}

function lastOf(shot: Shot, items: readonly ScriptsItem[], byId: Map<string, ScriptsItem>): DerivedInput | null {
  if (shot.pins.last) return pinnedInput('last', shot.pins.last, byId)
  const frame = framesFor(items, shot.id, 'last')
  return frame ? input('last', { item: frame.id, label: 'Last frame', source: 'composed from the end state' }) : null
}

function voicesOf(session: ScriptsSession, shot: Shot, scene: Scene, byId: Map<string, ScriptsItem>): { voices: DerivedInput[]; problems: RuleProblem[] } {
  const voices: DerivedInput[] = []
  const problems: RuleProblem[] = []
  const seen = new Set<string>()
  for (const event of shot.events) {
    if (event.kind !== 'line') continue
    const entity = speakerEntity(session, event.speaker)
    if (!entity || seen.has(entity.id)) continue
    seen.add(entity.id)
    if (!entity.voiceItem) {
      problems.push({ level: 'warning', scene: scene.id, shot: shot.id, entity: entity.id, event: event.id, message: `${entity.name} speaks with no voice sample: the line is spoken in a voice made from the voice words, which may sound different from take to take`, fix: 'Add a voice sample in World to keep one voice' })
      continue
    }
    const item = byId.get(entity.voiceItem)
    voices.push(input('voice', {
      item: entity.voiceItem, label: `${entity.name} · voice`, source: 'voice sample', entity: entity.id,
      problem: isReady(item) ? null : `${entity.name}'s voice sample is missing or not ready`,
    }))
  }
  return { voices, problems }
}

// ---- Blocking ---------------------------------------------------------------------------------------------------------

/** A character's size in thousandths of the frame by how close the camera is; objects are a third of it. */
const BOX_SIZE: Record<Framing, { w: number; h: number }> = {
  wide: { w: 110, h: 260 }, full: { w: 200, h: 520 }, medium: { w: 330, h: 760 }, close: { w: 480, h: 900 }, 'extreme-close': { w: 700, h: 1000 },
}
const OBJECT_SCALE = 0.35

const clamp = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high)

function boxAround(cx: number, cy: number, w: number, h: number): H3BlockingBox {
  return { x: Math.round(clamp(cx - w / 2, 0, 1000 - w)), y: Math.round(clamp(cy - h / 2, 0, 1000 - h)), w: Math.round(w), h: Math.round(h) }
}

const CAMERA_ANGLE: Record<Camera['angle'], H3Blocking['camera']['angle']> = {
  front: 'front', 'three-quarter': 'front', side: 'left', back: 'back', 'over-shoulder': 'back', top: 'above', low: 'below',
}
const CAMERA_MOVE: Record<CameraMove, string | null> = {
  static: null, 'pan-left': 'Pan Left', 'pan-right': 'Pan Right', 'tilt-up': 'Tilt Up', 'tilt-down': 'Tilt Down', 'push-in': 'Push In', 'pull-out': 'Pull Out',
  'track-left': 'Truck Left', 'track-right': 'Truck Right', orbit: 'Arc Shot', handheld: 'Shake Slightly',
}

/** Which way a box faces on screen: toward another entity's box or a zone of the place, by which side of it that is. */
function facingOf(facing: Facing, x: number, boxes: Map<string, H3BlockingBox>, zoneX: (id: string) => number | null): H3BlockingFacing {
  if (facing === 'camera') return 'front'
  if (facing === 'away' || facing === 'down') return 'back'
  if (facing === 'up') return 'front'
  if (typeof facing === 'string') return facing
  const target = boxes.get(facing.toward)
  const towardX = target ? target.x + target.w / 2 : zoneX(facing.toward)
  return towardX === null ? 'front' : towardX > x ? 'right' : 'left'
}

function blockingOf(session: ScriptsSession, shot: Shot, scene: Scene, states: ShotStates): H3Blocking {
  const place = entityById(session, scene.place)
  const ids = presentIn(session, states.start, states.end)
  const size = BOX_SIZE[shot.camera.framing]
  const stateAt = (id: string, which: 'start' | 'end') => states[which][id] ?? states[which === 'start' ? 'end' : 'start'][id]
  const unplaced = ids.filter((id) => !stateAt(id, 'start')?.where.zone && !stateAt(id, 'start')?.heldBy)

  const boxFor = (id: string, which: 'start' | 'end', boxes: Map<string, H3BlockingBox>): H3BlockingBox => {
    const entity = entityById(session, id)
    const state = stateAt(id, which)
    const scale = entity?.kind === 'object' ? OBJECT_SCALE : 1
    const w = size.w * scale
    const h = size.h * scale
    // something worn is where its wearer is
    const wearer = entity?.kind === 'outfit' ? wearerOf(states[which], id) : null
    const worn = wearer ? boxes.get(wearer.entity) : undefined
    if (worn) return worn
    const zone = place?.zones.find((one) => one.id === state?.where.zone)
    if (zone) return boxAround(zone.x, zone.y, w, h)
    const holder = state?.heldBy ? boxes.get(state.heldBy.entity) : undefined
    if (holder) return boxAround(holder.x + holder.w / 2, holder.y + holder.h * 0.55, w, h)
    const index = Math.max(unplaced.indexOf(id), 0)
    return boxAround(((index + 1) / (unplaced.length + 1)) * 1000, entity?.kind === 'object' ? 760 : 560, w, h)
  }

  // Characters first, so a held object can sit in its holder's hands and a worn outfit on its wearer.
  const rank = (id: string) => ({ character: 0, outfit: 1, object: 2, place: 3 } as const)[entityById(session, id)?.kind ?? 'object']
  const order = [...ids].sort((a, b) => rank(a) - rank(b))
  const starts = new Map<string, H3BlockingBox>()
  const ends = new Map<string, H3BlockingBox>()
  for (const id of order) starts.set(id, boxFor(id, 'start', starts))
  for (const id of order) ends.set(id, boxFor(id, 'end', ends))

  const entities: H3BlockingEntity[] = []
  for (const id of ids) {
    const entity = entityById(session, id)
    const start = starts.get(id)
    const end = ends.get(id)
    const from = stateAt(id, 'start')
    const to = stateAt(id, 'end')
    if (!entity || !start || !end || !from || !to) continue
    const moves = from.where.zone !== to.where.zone || from.heldBy?.entity !== to.heldBy?.entity
    const zoneX = (zoneId: string) => place?.zones.find((one) => one.id === zoneId)?.x ?? null
    const facing = facingOf(from.facing, start.x + start.w / 2, starts, zoneX)
    const facingEnd = facingOf(to.facing, end.x + end.w / 2, ends, zoneX)
    const wearer = entity.kind === 'outfit' ? wearerOf(states.start, id) ?? wearerOf(states.end, id) : null
    entities.push({
      name: entity.name, kind: entity.kind === 'character' ? 'character' : 'prop', start, end: moves ? end : null, facing, facingEnd: facingEnd === facing ? null : facingEnd,
      inside: null, worn: wearer ? nameOf(session, wearer.entity) : null,
    })
  }
  return { camera: { angle: CAMERA_ANGLE[shot.camera.angle], height: shot.camera.height, move: CAMERA_MOVE[shot.camera.move] }, entities }
}

// ---- Prompt -----------------------------------------------------------------------------------------------------------

const FRAMING_WORDS: Record<Framing, string> = { wide: 'Wide shot', full: 'Full shot', medium: 'Medium shot', close: 'Close-up', 'extreme-close': 'Extreme close-up' }
const HEIGHT_WORDS: Record<Camera['height'], string> = { low: 'from a low height', eye: 'at eye level', high: 'from a high height' }
const ANGLE_WORDS: Record<Camera['angle'], string> = {
  front: ', face on', 'three-quarter': '', side: ', from the side', back: ', from behind', 'over-shoulder': ', over the shoulder', top: ', from directly above', low: ', from a low angle',
}
const MOVE_WORDS: Record<CameraMove, string> = {
  static: 'the camera holds still', 'pan-left': 'the camera pans left', 'pan-right': 'the camera pans right', 'tilt-up': 'the camera tilts up', 'tilt-down': 'the camera tilts down',
  'push-in': 'the camera pushes in', 'pull-out': 'the camera pulls out', 'track-left': 'the camera tracks left', 'track-right': 'the camera tracks right',
  orbit: 'the camera arcs around the subject', handheld: 'the camera is handheld',
}

/** The camera as words: framing, height, angle, whom it favours and its move (`still`: a picture, so no move). */
function cameraWords(session: ScriptsSession, camera: Camera, options: { still?: boolean } = {}): string {
  const favours = camera.subject ? `, favouring ${nameOf(session, camera.subject)}` : ''
  return `${FRAMING_WORDS[camera.framing]} ${HEIGHT_WORDS[camera.height]}${ANGLE_WORDS[camera.angle]}${favours}${options.still ? '' : `, ${MOVE_WORDS[camera.move]}${camera.move === 'static' ? ', in one unbroken shot' : ''}`}.`
}

/** The speaker ids of a shot's lines, S1, S2… in the order each first speaks: MiniMax binds lines and voice clips by them. */
function speakerIds(session: ScriptsSession, shot: Shot): Map<string, string> {
  const ids = new Map<string, string>()
  for (const event of shot.events) {
    if (event.kind !== 'line') continue
    const entity = speakerEntity(session, event.speaker)
    if (entity && !ids.has(entity.id)) ids.set(entity.id, `S${ids.size + 1}`)
  }
  return ids
}

const escapeRegExp = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

/**
 * Every mention of a name with a reference picture becomes its `{{Name}}` (an `@Name` too), longest names first: the writer turns it
 * into the picture's `<Subject N>` on the references task, so H3 knows which picture is who.
 */
function tagNames(text: string, names: readonly string[]): string {
  let out = text
  for (const name of [...names].sort((a, b) => b.length - a.length)) {
    out = out.replace(new RegExp(`(?<![\\p{L}\\p{N}{])@?${escapeRegExp(name)}(?![\\p{L}\\p{N}}])`, 'giu'), `{{${name}}}`)
  }
  return out
}

/** A line's delivery ("quietly", "with a smile") as the action MiniMax writes before "says". */
const deliveryOf = (how: string) => (how.trim() ? `speaks ${how.trim().replace(/[.\s]+$/, '')}` : '')

/**
 * What H3 is told about a shot, as fields: the camera, where everyone starts, the actions in order, each line placed after the
 * sentences that come before it, the speakers' voices and the style. Only the World and the shot's own events; nothing is added.
 */
/** Verbs the rules follow only in words: what they show (a kiss, a position, a hand on a back) is in the action's text alone. */
const WORDS_ONLY: ReadonlySet<string> = new Set(['other', 'touch', 'rest-on', 'express'])

/**
 * The moment a shot opens on (or ends on) when it is told only in words: its first (or last) action with text whose verb the rules
 * follow only in words, and everyone its words name. A picture of that moment shows those words, not a state that never heard them
 * (someone "standing at the bed" through a whole love scene).
 */
export function wordsMoment(session: ScriptsSession, shot: Shot, at: 'first' | 'last'): { text: string; names: string[] } | null {
  const actions = shot.events.filter((event) => event.kind === 'action' && event.text.trim())
  const one = at === 'first' ? actions[0] : actions.at(-1)
  if (!one || one.kind !== 'action' || !WORDS_ONLY.has(one.verb)) return null
  const named = session.entities.filter((entity) => entity.kind === 'character' && new RegExp(`(?<![\\p{L}])${escapeRegExp(entity.name)}(?![\\p{L}])`, 'iu').test(one.text)).map((entity) => entity.id)
  return { text: one.text.trim(), names: [...new Set([one.subject, ...named])] }
}

/** The start sentences of a state, with the people a words-only moment names said only by what they wear (its words say the rest). */
function momentSentences(session: ScriptsSession, state: StateSnapshot, moment: { names: string[] } | null, only?: readonly string[], options: { framing?: Framing; keep?: readonly string[]; dressedAs?: (id: string) => string | null } = {}): string[] {
  if (!moment) return stateSentences(session, state, only, [], options)
  // only what they wear: a posture the rules engine holds (seated since an earlier sit) goes stale under words it cannot follow, and a
  // picture given both draws the person twice
  const worn = moment.names.flatMap((id) => state[id]?.present && (!only || only.includes(id)) ? [wornSentence(session, state[id]!, options)] : []).filter((one): one is string => !!one)
  return [...stateSentences(session, state, only, moment.names, options), ...worn]
}

const CONTINUE_WORDS = 'The video goes on from the last shot without a cut, in one unbroken shot with no cuts.'
/** A continued shot's camera: it starts where the take before left it and holds, or moves as the shot says (push in, pan, tilt). */
const FRAMING_RANK: Record<Framing, number> = { 'extreme-close': 0, close: 1, medium: 2, full: 3, wide: 4 }
const FRAMING_SHOT: Record<Framing, string> = { 'extreme-close': 'an extreme close shot', close: 'a close shot', medium: 'a medium shot', full: 'a full shot', wide: 'a wide shot' }
/**
 * A continued shot's camera: it starts where the take before left it. A new framing is a move (in to a close shot of its subject, back
 * to a wide shot); a move the shot states keeps its words, with the framing it ends on when that differs; else it holds.
 */
function continuedCamera(session: ScriptsSession, camera: Camera, before: Camera | null): string {
  const changed = !!before && before.framing !== camera.framing
  const tighter = changed && FRAMING_RANK[camera.framing] < FRAMING_RANK[before!.framing]
  const subject = tighter && camera.subject ? ` of ${nameOf(session, camera.subject)}` : ''
  const target = changed ? `${FRAMING_SHOT[camera.framing]}${subject}` : ''
  if (camera.move !== 'static') return `From where it was, the camera ${MOVE_WORDS[camera.move].replace(/^the camera /i, '')}${target ? ` to ${target}` : ''}.`
  if (!changed) return 'The camera holds where it was.'
  return tighter ? `From where it was, the camera moves in to ${target}.` : `From where it was, the camera pulls back to ${target}.`
}
/** Said before a shot's actions: every take plays in real time, its actions one straight after another. */
const REAL_TIME_WORDS = 'Everything happens in real time at natural speed, each movement flowing straight into the next.'
const SEX_WORDS = {
  woman: /\b(woman|women|girl|lady|she|her|female|mother|wife|sister|daughter|actress)\b/i,
  man: /\b(man|men|boy|lad|guy|gentleman|he|his|male|father|husband|brother|son)\b/i,
}

/**
 * Whether a character is a woman, a man or a person, read from the card's words (the first of the two to be named wins). The one
 * reading of it: the pictures' underwear, the takes' who-is-who and the tools' notes all use it.
 */
export function sexOf(entity: Pick<Entity, 'card'>): 'woman' | 'man' | 'person' {
  const woman = entity.card.search(SEX_WORDS.woman)
  const man = entity.card.search(SEX_WORDS.man)
  if (woman < 0 && man < 0) return 'person'
  return man < 0 || (woman >= 0 && woman < man) ? 'woman' : 'man'
}

/**
 * A reference picture's one-line description: a character as "a 36-year-old man, " and the first sentence of its card (140
 * characters at most); an object or a place as that sentence alone. So the model knows who or what each picture is.
 */
export function subjectNotes(entity: Pick<Entity, 'kind' | 'card' | 'age'>): string {
  const card = entity.card.replace(/\s+/g, ' ').trim()
  const first = clipWords(card.match(/^.*?[.!?](?=\s|$)/)?.[0] ?? card, 140)
  if (entity.kind !== 'character') return first
  const who = `${entity.age ? `a ${entity.age}-year-old ` : 'a '}${sexOf(entity)}`
  return first ? `${who}, ${first}` : who
}

/**
 * Text cut to at most `max` characters at the last clause that fits (a comma, a semicolon, a dash), else the last whole word, never
 * mid-word; a cut clause ends with a full stop.
 */
export function clipWords(text: string, max: number): string {
  const clean = text.trim()
  if (clean.length <= max) return clean
  const room = clean.slice(0, max + 1)
  const clause = Math.max(room.lastIndexOf(', '), room.lastIndexOf('; '), room.lastIndexOf(' – '), room.lastIndexOf(' - '))
  const word = room.lastIndexOf(' ')
  const cut = clause > max / 2 ? clause : word > 0 ? word : max
  return `${clean.slice(0, cut).replace(/[\s,;:–-]+$/, '')}.`
}

/** A character as its subject notes in a sentence: "a 19-year-old man, a slight, lanky teenager with short curly blond hair". */
const notesOf = (entity: Pick<Entity, 'kind' | 'card' | 'age'>) => subjectNotes(entity).replace(/, ([A-Z])/, (_, letter: string) => `, ${letter.toLowerCase()}`)

/** The earlier shots of a shot's scene since the last one that started fresh (or the scene's first), in order. */
function sceneSoFar(session: ScriptsSession, order: ReturnType<typeof storyShots>, at: number): Shot[] {
  const out: Shot[] = []
  for (let index = at - 1; index >= 0 && order[index]!.scene.id === order[at]!.scene.id; index--) {
    out.unshift(order[index]!.shot)
    const before = order[index - 1]
    if (!continuesOf(session, order[index]!.shot, before && before.scene.id === order[index]!.scene.id ? before.shot : null)) break
  }
  return out
}

function wordsOf(
  session: ScriptsSession, shot: Shot, scene: Scene, states: ShotStates, references: readonly DerivedInput[], videoLoras: readonly LoraChoice[],
  context: { continues: boolean; before: readonly Shot[]; ends?: string | null; frames?: boolean },
): H3Words {
  // names become their picture's `{{Name}}` only where pictures define subjects (the references task); on the frames task a tag would
  // only come back as the name with its capital in the middle of a sentence ("the Empty canvas sack")
  const tagged = context.frames ? [] : [...new Set(references.map((one) => entityById(session, one.entity)?.name).filter((name): name is string => !!name))]
  const tag = (text: string) => tagNames(text, tagged)
  const speakers = speakerIds(session, shot)
  // the words that wake the shot's H3 LoRAs open the shot, then the camera
  const triggers = triggerWords(videoLoras)
  const sentences: string[] = [...(triggers.length ? [sentence(triggers.join(', '))] : []), ...context.continues ? [CONTINUE_WORDS, continuedCamera(session, shot.camera, context.before.at(-1)?.camera ?? null)] : [cameraWords(session, shot.camera)]]
  // the scene's physical facts come before the action: the weather, the cover and the ground the words are about to move through
  sentences.push(environmentWords(scene, nameOf(session, scene.place)))
  // a continued shot never retells what happened before it: H3 plays every action its words name, so a recap (the raincoat hung up)
  // happens again. It opens on how the take before really ends, when Bit judged it, else on the present state below
  if (context.continues && context.ends?.trim()) sentences.push(`As the last shot ends: ${sentence(tag(context.ends.trim()))}`)
  // who is who, so the model never swaps two people (a man under a woman drawn as a second woman)
  const people = presentIn(session, states.start).map((id) => entityById(session, id)).filter((one): one is Entity => one?.kind === 'character')
  // on the frames model nothing defines the subjects, so who is who carries what the picture may hide (hair under a helmet, a face
  // turned away); a references task's subject definitions say it already
  if (context.continues || people.length > 1 || context.frames) {
    sentences.push(...people.map((one) => sentence(tag(context.frames ? `${one.name} is ${notesOf(one)}` : `${one.name} is the ${sexOf(one)}`))))
  }
  let now = context.continues
  // everyone where the shot starts; a held object is told in its holder's sentence, not again on its own; the people a shot told
  // only in words opens on are said by what they wear, as its words place them
  // a continued shot whose take before was judged opens on how that take really ends (said above): the rules' start would only repeat
  // it, or contradict it where the story outran them (clothes the words took off that the rules still have on)
  const onVerdict = context.continues && !!context.ends?.trim()
  if (!onVerdict) for (const text of momentSentences(session, states.start, wordsMoment(session, shot, 'first'), undefined, { framing: shot.camera.framing, keep: keptClothes(shot) })) sentences.push(...shotSentences(sentence(tag(text))))
  // and where what was put down or taken off is now, so the model leaves it there (never on someone again)
  if (context.continues) for (const text of leftThingSentences(session, states.start)) sentences.push(sentence(tag(text)))
  const lines: H3Line[] = []
  let actionsEnd = -1
  // H3 plays what the words say at the speed they say it: the shot's actions run back to back at natural speed
  if (shot.events.some((event) => event.kind === 'action')) sentences.push(REAL_TIME_WORDS)
  for (const event of shot.events) {
    if (event.kind === 'action') {
      const own = shotSentences(sentence(tag(event.text.trim() || eventSentence(session, event))))
      if (now && own.length) own[0] = `Now: ${own[0]}`
      now = false
      sentences.push(...own)
      actionsEnd = sentences.length
      continue
    }
    const entity = speakerEntity(session, event.speaker)
    const id = entity ? speakers.get(entity.id) : undefined
    if (!id || !event.text.trim()) continue
    // someone off screen is heard without a mouth on screen
    const unseen = !!(states.start[entity!.id]?.offscreen || states.end[entity!.id]?.offscreen)
    // `after` counts sentences as the writer splits the shot's text, not entries (the environment alone is several sentences)
    lines.push({ id: event.id, speaker: id, language: 'English', words: event.text.trim(), shot: 1, voiceover: unseen, action: unseen ? '' : tag(deliveryOf(event.how)), after: shotSentences(sentences.join(' ')).length })
  }
  // what is heard goes right after the last action: MiniMax makes a sound beside the thing that makes it (every line sits at or before it)
  const heard = shot.sound?.trim()
  if (heard) sentences.splice(actionsEnd < 0 ? sentences.length : actionsEnd, 0, `Heard: ${sentence(tag(heard))}`)
  const sounds = [shot.sound?.trim(), scene.sound?.trim()].filter((one): one is string => !!one).map(sentence).join(' ')
  const voices: H3Speaker[] = [...speakers].map(([entityId, id]) => {
    const entity = entityById(session, entityId)
    return { id, voice: entity?.voice.trim() ?? '', name: entity?.name ?? id }
  })
  return {
    style: sceneLook(session), shots: [{ id: 'shot-1', at: 0, text: sentences.join(' ') }], blocking: null, staging: null, speakers: voices, lines,
    // never empty (an empty one is sent as N/A and comes out as hiss); a line is heard clearly only over a soundscape that says so
    soundscape: [
      sounds || `${nameOf(session, scene.place) || 'The place'} at ${scene.time || 'night'}: the close, clear sounds of what happens here, and the room's quiet beyond.`,
      ...(lines.length ? ['The voices are close, clear and in sync with the lips.'] : []),
    ].join(' '),
    music: '', summary: '', embeddings: [], raw: shot.promptOverride,
  }
}

// ---- The key ----------------------------------------------------------------------------------------------------------

/** JSON with every object's keys in order, so equal data always writes the same text. */
function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`
  if (value && typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>).filter(([, one]) => one !== undefined).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    return `{${entries.map(([key, one]) => `${JSON.stringify(key)}:${canonical(one)}`).join(',')}}`
  }
  return JSON.stringify(value) ?? 'null'
}

function fnv1a(text: string, seed: number): number {
  let hash = seed
  for (let index = 0; index < text.length; index++) {
    hash ^= text.charCodeAt(index)
    hash = Math.imul(hash, 0x01000193) >>> 0
  }
  return hash >>> 0
}

/** A 64-bit hex string: two FNV-1a runs from different starting points. */
const hashOf = (text: string) => [0x811c9dc5, 0x9e3779b1].map((seed) => fnv1a(text, seed).toString(16).padStart(8, '0')).join('')

// ---- LoRAs and pacing -------------------------------------------------------------------------------------------------

/** The trigger words of a shot's LoRAs, each once, in order. */
export function triggerWords(loras: readonly LoraChoice[] | undefined): string[] {
  return [...new Set((loras ?? []).flatMap((lora) => lora.triggers ?? []).map((word) => word.trim()).filter(Boolean))]
}

/** Everyone a shot shows: present and on screen at its start or its end. */
export function shownIn(states: Pick<ShotStates, 'start' | 'end'>): string[] {
  return [...new Set([...Object.values(states.start), ...Object.values(states.end)].filter((state) => state.present && !state.offscreen).map((state) => state.entity))]
}

/** Whether these states show a stated adult bare: present, on screen and wearing nothing. */
export function showsBareAdult(session: ScriptsSession, ...states: Record<string, EntityState>[]): boolean {
  return bareAdults(session, ...states).length > 0
}

/** `extra` after `own`, each LoRA once (the first of a name wins). */
const mergedLoras = (own: readonly LoraChoice[], extra: readonly LoraChoice[]): LoraChoice[] => [...own, ...extra.filter((one) => !own.some((other) => other.name === one.name))]

/**
 * The LoRAs a shot runs with: its own picture LoRAs (its scene drawings) and video LoRAs (its takes), the ones the library marks
 * adult only while adult content is on (`options.adult`, the workspace's NSFW setting, with the script set adult: `adultOf`), and then
 * the script's adult LoRAs and the bare ones' own body LoRAs when the shot shows a stated adult bare. None at all when it shows
 * anyone the story does not state is an adult.
 */
export function shotLoras(session: ScriptsSession, shot: Shot, states: Pick<ShotStates, 'start' | 'end'>, options: DeriveOptions = {}): { picture: LoraChoice[]; video: LoraChoice[] } {
  if (needsStandardTools(session, shownIn(states))) return { picture: [], video: [] }
  // the caller passes the workspace's NSFW setting; the script must be set adult too
  const adult = adultOf(session, options.adult === true)
  const allowed = (list: readonly LoraChoice[] | undefined) => (list ?? []).filter((one) => adult || !one.adult)
  const bare = adult ? bareAdults(session, states.start, states.end) : []
  const extra = bare.length ? session.settings.adultLoras : undefined
  // each stated adult seen bare brings their own body LoRAs (a woman's, a man's) to the pictures
  const own = bare.flatMap((entity) => entity.adultLoras ?? [])
  return { picture: mergedLoras(allowed(shot.pictureLoras), mergedLoras(extra?.picture ?? [], own)), video: mergedLoras(allowed(shot.videoLoras), extra?.video ?? []) }
}

/** The stated adults these states show bare (present, on screen, wearing nothing), each once. */
function bareAdults(session: ScriptsSession, ...states: Record<string, EntityState>[]): Entity[] {
  const ids = new Set(states.flatMap((each) => Object.values(each).filter((state) => state.present && !state.offscreen && !(state.wearing ?? []).length).map((state) => state.entity)))
  return [...ids].map((id) => entityById(session, id)).filter((entity): entity is Entity => !!entity && isStatedAdult(entity))
}

/**
 * The adult picture LoRAs a character's drawing runs with: the script's for everyone and the character's own, only on a bare one
 * (`bodyOf`: a stated adult while adult content is on) of a script set adult, on every job that draws them bare. `fits`: the LoRAs were picked for the
 * engine the drawing runs on (they are listed from the editing job's engine), so a LoRA never runs on an engine that cannot load it.
 */
export function drawingAdultLoras(session: ScriptsSession, body: Body | null, fits: boolean, entity?: Pick<Entity, 'adultLoras'> | null): LoraChoice[] {
  return body === 'bare' && fits && adultOf(session, true) ? mergedLoras(session.settings.adultLoras?.picture ?? [], entity?.adultLoras ?? []) : []
}

// ---- Pacing: every take plays in real time ---------------------------------------------------------------------------

/** H3's shortest take, and the longest every card runs well (a 24 GB card's 328 frames; a bigger card runs H3's own 15 s). */
const SHORTEST = H3_SECONDS.min
export const PACK_LONGEST = Math.floor(h3SecondsOf(H3_FRAMES_24GB) * 10) / 10

/**
 * How long each action takes in real time at natural speed, in seconds. H3 spreads a shot's actions over all of its seconds: a shot
 * with less happening than its length plays in slow motion and one with more rushes or drops actions, so a shot's seconds are what
 * its actions take, and a shot is packed with the scene's actions until it is full.
 */
const REAL_SECONDS: Record<Verb, number> = {
  'look-at': 1, 'turn-to': 1, express: 1, stop: 0.5, 'let-go': 0.5, touch: 1, 'rest-on': 1.5,
  'pick-up': 1.5, 'set-down': 1.5, 'hand-to': 2, sit: 1.5, stand: 1.5, kneel: 1.5, crouch: 1, 'lie-down': 2,
  'walk-to': 3, 'run-to': 2, open: 1.5, close: 1, enter: 2, leave: 2, 'put-on': 4, 'take-off': 3, other: 3,
}
/** Words that chain one more step onto an action's words ("…, then lifts it off one foot then the other"): each adds a step. */
const STEP_WORDS = /\bthen\b|;|\bbefore\b|,\s*and\b/gi
const STEP_SECONDS = 1.5
/** Words that say an action goes on (a rhythm, again and again): it fills the time it is given, up to SUSTAIN_SECONDS more. */
const SUSTAINED = /\b(?:keeps?|keeps on|carries on|continues?|again and again|over and over|repeatedly|rhythm|rhythmically|thrusts?|thrusting|rides|riding|grinds|grinding|rocks|rocking|bounces|bouncing|pounds|pounding|strokes|stroking|kissing|making out)\b/i
const SUSTAIN_SECONDS = 6
/** How much faster than the estimate a packed shot may run before it is rushed: real time is an estimate, and packed is the aim. */
const BRISK = 1.15
/** Words that make H3 play a take in slow motion: it plays what the words say, and these say slow. */
const SLOW_WORDS = /\b(?:slow(?:ly|er|est)?|slow[- ]motion|slo-?mo|unhurried(?:ly)?|languid(?:ly)?|leisurely|lingering|lingers?|lingered|gradual(?:ly)?|stillness|at a crawl|in no hurry|takes (?:his|her|their) time)\b/i

/** The seconds an action takes in real time, and how much longer it may go on when its words say it does. */
export function actionTime(event: ShotEvent): { seconds: number; stretch: number } {
  if (event.kind !== 'action') return { seconds: 0, stretch: 0 }
  const steps = (event.text.match(STEP_WORDS) ?? []).length
  return { seconds: REAL_SECONDS[event.verb] + steps * STEP_SECONDS, stretch: SUSTAINED.test(event.text) ? SUSTAIN_SECONDS : 0 }
}

/**
 * How long a shot's events take in real time (`seconds`, to the half second) and how much longer its sustained actions may go on
 * (`stretch`): the actions back to back (an action done together, one per person with the words on the first, once) and the lines
 * at 2.5 words a second with a quiet second at each end, said while bodies move: half the actions' time carries speech.
 */
export function shotTime(events: readonly ShotEvent[]): { seconds: number; stretch: number } {
  const all = events.filter((event) => event.kind === 'action')
  const actions = all.filter((event, index) => {
    const before = all[index - 1]
    return !(event.kind === 'action' && before?.kind === 'action' && !event.text.trim() && before.verb === event.verb && before.to === event.to && before.object === event.object)
  })
  const words = events.reduce((count, event) => count + (event.kind === 'line' ? event.text.trim().split(/\s+/).filter(Boolean).length : 0), 0)
  // an action with no words after one with words is its bookkeeping (the hand that now holds what the words lifted, a second garment
  // set down with the first): the words already play it, so it adds only a moment
  const times = actions.map((event, index) => !event.text.trim() && actions.slice(0, index).some((one) => one.text.trim()) ? { seconds: 0.5, stretch: 0 } : actionTime(event))
  const acting = times.reduce((sum, one) => sum + one.seconds, 0)
  const speech = words ? words / H3_WORDS_PER_SECOND + 2 : 0
  const seconds = acting + Math.max(0, speech - acting / 2)
  return { seconds: Math.round(seconds * 2) / 2, stretch: times.reduce((sum, one) => sum + one.stretch, 0) }
}

/** The length a shot of these events gets when none is given: what they take in real time, within H3's shortest and the longest every card runs. */
export const fitSeconds = (events: readonly ShotEvent[]): number => Math.min(PACK_LONGEST, Math.max(SHORTEST, Math.ceil(shotTime(events).seconds)))

/**
 * Whether a shot's chosen take is one to keep: ready, passed its check and made from the events and seconds the shot has now. Its
 * pace is settled, and nothing folds it into another shot.
 */
function keptTake(shot: Shot, byId: Map<string, ScriptsItem>): boolean {
  const take = shot.chosenTake ? byId.get(shot.chosenTake) : undefined
  return take?.kind === 'take' && take.state === 'ready' && take.check?.ok === true && !!take.basis && take.basis.seconds === shot.seconds && canonical(take.basis.events) === canonical(shot.events)
}

type StoryShot = ReturnType<typeof storyShots>[number]

/** The first word that says slow in what a shot's take reads (its actions, how its lines are said, its scene's start, the story's style), with where it is and the call that rewrites it. */
function slowWordsOf(session: ScriptsSession, order: readonly StoryShot[], at: number, states: ShotStates): { word: string; where: string; call: string } | null {
  const { shot, number, sceneNumber } = order[at]!
  for (const event of shot.events) {
    const word = (event.kind === 'action' ? event.text : event.how).match(SLOW_WORDS)?.[0]
    if (word) return { word, where: event.kind === 'action' ? `the words of an action in shot ${number}` : `how a line of shot ${number} is said`, call: `set_events(shot=${number}, events=[<the same events, at natural speed>])` }
  }
  // a scene's start is said in every shot of it; it is rewritten once, at the scene's first shot
  if (at === 0 || order[at - 1]!.scene.id !== order[at]!.scene.id) {
    for (const state of Object.values(states.start)) {
      const word = state.present ? state.expression?.match(SLOW_WORDS)?.[0] : undefined
      if (!word) continue
      const name = nameOf(session, state.entity)
      return { word, where: `${name}'s expression as scene ${sceneNumber} starts`, call: `set_start(scene=${sceneNumber}, entity="${name}", expression="<the same, at natural speed>")` }
    }
  }
  const style = at === 0 ? session.story.style.match(SLOW_WORDS)?.[0] : undefined
  return style ? { word: style, where: "the story's style", call: 'set_story(style="<the same look, without it>")' } : null
}

/**
 * Whether a shot plays in real time, as warnings the drive acts on before anything is drawn for it (code "pacing", with the call that
 * fixes it): a shot whose actions take more than its seconds (the take rushes or drops them), one whose actions take much less (the
 * take stretches them into slow motion: it is packed with what happens next), a continued shot that fits into one take with the shot
 * before it (one take, no join), and words that say slow. A shot whose chosen take was made for it as it is now (`made`; else a
 * kept take, keptTake) stays as it is.
 */
function pacingOf(session: ScriptsSession, order: readonly StoryShot[], at: number, states: ShotStates, byId: Map<string, ScriptsItem>, made?: boolean): RuleProblem[] {
  const { shot, scene, number } = order[at]!
  if (!shot.events.length || (made ?? keptTake(shot, byId))) return []
  const problem = (message: string, fix: string, call: string): RuleProblem => ({ level: 'warning', code: 'pacing', scene: scene.id, shot: shot.id, entity: null, event: null, message, fix, call })
  const out: RuleProblem[] = []
  const time = shotTime(shot.events)
  const needs = Math.ceil(time.seconds)
  const next = order[at + 1]?.scene.id === scene.id ? order[at + 1]! : null
  const before = at > 0 && order[at - 1]!.scene.id === scene.id ? order[at - 1]! : null
  // fold the next shot in when one take holds both and it is not made yet
  const fold = next && !keptTake(next.shot, byId) && shotTime([...shot.events, ...next.shot.events]).seconds <= PACK_LONGEST ? next : null
  if (time.seconds > shot.seconds * BRISK + 0.5) {
    out.push(needs <= PACK_LONGEST
      ? problem(`Rushed: what happens in shot ${number} takes about ${needs} s in real time, but it runs ${shot.seconds} s, so the take rushes it or drops actions`, `Give it ${needs} seconds`, `set_shot(shot=${number}, seconds=${needs})`)
      : problem(
        `Rushed: what happens in shot ${number} takes about ${needs} s in real time, more than one take holds (${PACK_LONGEST} s)`,
        `Keep what fits in ${PACK_LONGEST} s: move the rest to the start of the next shot, or leave out the least important actions`,
        next ? `set_events(shot=${number}, events=[<what fits>]) then set_events(shot=${next.number}, events=[<the rest>, <its own>])` : `set_events(shot=${number}, events=[<what fits>]) then add_shot(after=${number}, events=[<the rest>])`,
      ))
  } else if (shot.seconds - time.seconds - time.stretch > Math.max(2.5, shot.seconds * 0.2)) {
    out.push(problem(
      `Slow: what happens in shot ${number} takes about ${Math.max(1, Math.round(time.seconds))} s in real time, but it runs ${shot.seconds} s, so the take plays it in slow motion`,
      `Pack it with what happens next, at natural speed${fold ? `: fold shot ${fold.number} into it` : ''}, or add the next actions and reactions to it; only when nothing happens next, give it ${fitSeconds(shot.events)} seconds`,
      fold ? `remove_shot(shot=${fold.number}, merge=true)` : `set_events(shot=${number}, append=true, events=[<what happens next, at natural speed>])`,
    ))
  } else if (before && continuesOf(session, shot, before.shot) && !keptTake(before.shot, byId)) {
    const both = shotTime([...before.shot.events, ...shot.events]).seconds
    if (both <= PACK_LONGEST) {
      out.push(problem(`Short: shots ${before.number} and ${number} play as one continuous take of about ${Math.ceil(both)} s, which one take holds`, `Fold shot ${number} into shot ${before.number}: one take, no join`, `remove_shot(shot=${number}, merge=true)`))
    }
  }
  const slow = slowWordsOf(session, order, at, states)
  if (slow) out.push(problem(`Slow words: "${slow.word}" in ${slow.where} makes the take play in slow motion`, `Say it at natural speed, without "${slow.word}"`, slow.call))
  return out
}

/**
 * Everyone who starts a scene wearing nothing (a character present and on screen with no outfit), as a warning write_script answers
 * with: a story that has them dressed lists their outfits in the scene's start.
 */
export function bareStarts(session: ScriptsSession): RuleProblem[] {
  const states = scriptStates(session)
  const order = storyShots(session)
  return session.scenes.flatMap((scene) => {
    const first = order.find((one) => one.scene.id === scene.id)
    const start = first ? states.get(first.shot.id)?.start : undefined
    if (!first || !start) return []
    return Object.values(start).flatMap((state): RuleProblem[] => {
      const entity = entityById(session, state.entity)
      if (entity?.kind !== 'character' || !state.present || state.offscreen || (state.wearing ?? []).length) return []
      return [{
        level: 'warning', code: 'bare', scene: scene.id, shot: first.shot.id, entity: entity.id, event: null, message: `${entity.name} starts this scene wearing nothing`,
        fix: `If the story has ${entity.name} dressed here, add the clothes as outfits and list them in ${entity.name}'s wearing in the scene's start`,
      }]
    })
  })
}

/**
 * A shot whose action is told word for word in an earlier shot (a copied line the take would play twice): a warning write_script
 * answers with, so the shot is rewritten with what is new in it or removed.
 */
export function repeatedShots(session: ScriptsSession): RuleProblem[] {
  const seen = new Map<string, number>()
  const out: RuleProblem[] = []
  for (const { shot, scene, number } of storyShots(session)) {
    for (const event of shot.events) {
      if (event.kind !== 'action') continue
      const words = event.text.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim()
      if (words.split(' ').length < 6) continue
      const first = seen.get(words)
      if (first === undefined) { seen.set(words, number); continue }
      out.push({
        level: 'warning', code: 'repeat', scene: scene.id, shot: shot.id, entity: null, event: event.id,
        message: `Shot ${number} tells the same action as shot ${first}, word for word`, fix: 'Write what is new in this shot, or remove it',
      })
    }
  }
  return out
}

/** The character whose name stands nearest a match in an action's words, else the action's subject. */
function nearestCharacter(session: ScriptsSession, text: string, at: number, subject: string): string {
  const lower = text.toLowerCase()
  let best: { id: string; distance: number } | null = null
  for (const entity of session.entities.filter((one) => one.kind === 'character')) {
    for (let from = lower.indexOf(entity.name.toLowerCase()); from >= 0; from = lower.indexOf(entity.name.toLowerCase(), from + 1)) {
      const distance = Math.abs(from - at)
      if (!best || distance < best.distance) best = { id: entity.id, distance }
    }
  }
  return best?.id ?? subject
}

/**
 * The clothes a shot's words take off that no take-off removes: each outfit an undressing action's words name, and everything the
 * one they say is naked wears, that someone on screen still wears as the shot ends. The rules engine would keep them dressed, so the
 * shot's pictures, its take and every shot after it would show the clothes again. A warning the drive fixes first (code "clothes",
 * with the call that adds the take-offs).
 */
function clothesOf(session: ScriptsSession, order: readonly StoryShot[], at: number, states: ShotStates): RuleProblem | null {
  const { shot, scene, number } = order[at]!
  const worn = new Map<string, string>()
  for (const state of Object.values(states.end)) {
    if (state.present && !state.offscreen) for (const id of state.wearing ?? []) worn.set(id, state.entity)
  }
  if (!worn.size) return null
  const off = new Set(shot.events.flatMap((event) => event.kind === 'action' && event.verb === 'take-off' && event.object ? [event.object] : []))
  const outfits = session.entities.filter((one) => one.kind === 'outfit')
  const left = new Map<string, { wearer: string; actor: string }>()
  for (const event of shot.events) {
    if (event.kind !== 'action' || !event.text.trim() || !undressingIn(event.text)) continue
    // a garment its words take off (said of it), never one only named near a loose "off"
    const named = garmentsChanging(event.text, outfits, 'off').map((one) => one.id)
    const bare = BARE_WORDS.exec(event.text)
    const naked = bare ? nearestCharacter(session, event.text, bare.index, event.subject) : null
    let all = naked ? [...worn].filter(([, wearer]) => wearer === naked).map(([garment]) => garment) : []
    // "Lena strips him naked": the one named is bare already, so the words strip whoever on screen is still dressed
    if (bare && !all.length && OFF_WORDS.test(event.text)) all = [...worn.keys()]
    for (const garment of [...named, ...all]) {
      const wearer = worn.get(garment)
      if (wearer && !off.has(garment) && !left.has(garment)) left.set(garment, { wearer, actor: event.subject })
    }
  }
  if (!left.size) return null
  const pieces = [...left.keys()].map((id) => nameOf(session, id))
  const wearers = [...new Set([...left.values()].map((one) => nameOf(session, one.wearer)))].join(' and ')
  return {
    level: 'warning', code: 'clothes', scene: scene.id, shot: shot.id, entity: null, event: null,
    message: `Shot ${number}'s words take off ${pieces.join(', ')}, but no take-off removes ${pieces.length === 1 ? 'it' : 'them'}, so ${wearers} still ${wearers.includes(' and ') ? 'wear' : 'wears'} ${pieces.length === 1 ? 'it' : 'them'} in its pictures, its take and every shot after it`,
    fix: 'Add a take-off for each piece (verb take-off, object the outfit)',
    call: `set_events(shot=${number}, append=true, events=[${[...left].map(([garment, one]) => `{subject:"${nameOf(session, one.actor)}", verb:"take-off", object:"${nameOf(session, garment)}"}`).join(', ')}])`,
  }
}

/** Every shot whose words take off clothes no take-off removes (clothesOf), in story order: what the shot tools answer with and the drive fixes first. */
export function clothesProblems(session: ScriptsSession): RuleProblem[] {
  const order = storyShots(session)
  const states = scriptStates(session)
  return order.flatMap((one, at) => clothesOf(session, order, at, states.get(one.shot.id)!) ?? [])
}

/** Who wears what at the end of each scene, in a line each ("Scene 2 ends: Lena wears nothing; Marco wears Marco's boxers"). */
export function wearingAtEnds(session: ScriptsSession): string[] {
  const states = scriptStates(session)
  const order = storyShots(session)
  return session.scenes.flatMap((scene, at) => {
    const last = order.filter((one) => one.scene.id === scene.id).at(-1)
    const end = last ? states.get(last.shot.id)?.end : undefined
    if (!end) return []
    const people = Object.values(end).filter((state) => state.present && entityById(session, state.entity)?.kind === 'character')
    if (!people.length) return []
    return [`Scene ${at + 1} ends: ${people.map((state) => `${nameOf(session, state.entity)} wears ${(state.wearing ?? []).length ? (state.wearing ?? []).map((id) => nameOf(session, id)).join(', ') : 'nothing'}`).join('; ')}`]
  })
}

/**
 * Shots whose actions name only some of the characters on screen (in a continuous script, or a shot that continues): the video model
 * knows only what the words say, so an unnamed person gets any body and position. A warning write_script answers with, matched by its
 * "Context: " prefix.
 */
const clip = (text: string, max: number) => text.length > max ? `${text.slice(0, max - 1).trimEnd()}…` : text

/** Words of an action told in words that move someone to another spot. */
const MOVE_WORDS_RE = /\b(enter|enters|entering|comes? in|came in|walks?|walking|crosses|crossing|steps?|stepping|goes|heads?|moves?|runs?|returns?)\b/i

/**
 * An action told in words that moves someone (she comes in, he crosses to the window) but names no zone it ends at: the states keep
 * them where they were, and every later take places them there. A note asking for the target, never a refusal.
 */
export function placeProblems(session: ScriptsSession): RuleProblem[] {
  return storyShots(session).flatMap(({ shot, scene, number }) => shot.events.flatMap((event): RuleProblem[] => {
    if (event.kind !== 'action' || event.verb !== 'other' || event.to || !MOVE_WORDS_RE.test(event.text)) return []
    const who = nameOf(session, event.subject)
    return [{
      level: 'warning', scene: scene.id, shot: shot.id, entity: event.subject, event: event.id,
      message: `Place: in shot ${number} "${clip(event.text, 60)}" moves ${who} but names no zone it ends at, so the states keep ${who} where they were`,
      fix: `Give the action the zone it ends at as its target (to), so every later shot places ${who} there`,
    }]
  }))
}

export function contextProblems(session: ScriptsSession): RuleProblem[] {
  const states = scriptStates(session)
  const continuous = flowOf(session) === 'continuous'
  return storyShots(session).flatMap(({ shot, scene, number }): RuleProblem[] => {
    if (!continuous && !shot.continues) return []
    const present = Object.values(states.get(shot.id)?.start ?? {})
      .filter((state) => state.present && !state.offscreen)
      .map((state) => entityById(session, state.entity))
      .filter((entity): entity is Entity => entity?.kind === 'character')
    if (present.length < 2) return []
    return shot.events.flatMap((event): RuleProblem[] => {
      if (event.kind !== 'action' || !event.text.trim()) return []
      const named = present.filter((entity) => new RegExp(`(?<![\\p{L}])${escapeRegExp(entity.name)}(?![\\p{L}])`, 'iu').test(event.text))
      if (named.length >= present.length) return []
      const other = present.find((entity) => !named.includes(entity))!
      const only = named.length ? named.map((entity) => entity.name).join(' and ') : 'nobody'
      return [{
        level: 'warning', scene: scene.id, shot: shot.id, entity: other.id, event: event.id,
        message: `Context: shot ${number} names only ${only} — say what ${other.name} does or where ${other.name} stays (the man lying on his back, the woman on top), since the video model only knows what the words say.`,
        fix: "Rewrite the action's words naming everyone present and their position.",
      }]
    })
  })
}

/**
 * What H3 would hear too little of, as warnings write_script answers with ("Sound: " and "Voice: " prefixes): H3 makes every sound from
 * the words, so a shot that says nothing about its sound, a scene with no soundscape (or only a faint one) and a speaker with no voice
 * come out as hiss, near silence or a stranger's voice.
 */
export function soundProblems(session: ScriptsSession): RuleProblem[] {
  const out: RuleProblem[] = []
  session.scenes.forEach((scene, at) => {
    const sound = scene.sound?.trim() ?? ''
    if (!sound) {
      out.push({ level: 'warning', scene: scene.id, shot: null, entity: null, event: null, message: `Sound: scene ${at + 1} "${scene.title}" has no soundscape — one close, clear sound first, then the room`, fix: "Write the scene's soundscape: one close, clear sound first (sheets rustling, rain on the glass), then the room" })
    } else if (faintSoundscape(sound)) {
      out.push({ level: 'warning', scene: scene.id, shot: null, entity: null, event: null, message: `Sound: scene ${at + 1}'s soundscape has only faint sounds and comes out nearly silent — put one close, clear sound first`, fix: 'Start the soundscape with one close, clear sound, then the room' })
    }
  })
  for (const { shot, scene, number } of storyShots(session)) {
    const speaking = shot.events.filter((event): event is Extract<ShotEvent, { kind: 'line' }> => event.kind === 'line' && !!event.text.trim())
    if (!shot.sound?.trim() && !speaking.length) {
      out.push({ level: 'warning', scene: scene.id, shot: shot.id, entity: null, event: null, message: `Sound: shot ${number} says nothing about what is heard — write its sound (what the actions sound like, breathing, voices without words) or its lines, since H3 makes every sound from the words`, fix: "Write the shot's sound: what its actions sound like, breathing, voices without words; or give it lines" })
    }
    const seen = new Set<string>()
    for (const line of speaking) {
      const entity = speakerEntity(session, line.speaker)
      if (!entity || seen.has(entity.id) || entity.voice.trim()) continue
      seen.add(entity.id)
      out.push({ level: 'warning', scene: scene.id, shot: shot.id, entity: entity.id, event: line.id, message: `Voice: ${entity.name} has no voice (age, gender, pitch, timbre, pace, accent) and speaks in shot ${number}`, fix: `set_entity ${entity.name} with a voice: age, gender, pitch, timbre, pace, accent` })
    }
  }
  return out
}

/** Every shot of the script that does not play in real time (pacingOf), in story order: what the shot tools answer with and the drive fixes first. */
export function pacingProblems(session: ScriptsSession, items: readonly ScriptsItem[] = []): RuleProblem[] {
  const order = storyShots(session)
  const states = scriptStates(session)
  const byId = itemIndex(items)
  return order.flatMap((one, at) => pacingOf(session, order, at, states.get(one.shot.id)!, byId))
}

// ---- deriveShot ---------------------------------------------------------------------------------------------------

function inputProblem(shot: Shot, scene: Scene, one: DerivedInput): RuleProblem {
  return { level: 'error', scene: scene.id, shot: shot.id, entity: one.entity, event: null, message: one.problem ?? '', fix: one.role === 'first' || one.role === 'last' ? 'Pin or compose another frame' : 'Pick another picture' }
}

export function deriveShot(session: ScriptsSession, items: readonly ScriptsItem[], shotId: string, states?: Map<string, ShotStates>, options: DeriveOptions = {}): DerivedShot {
  const order = storyShots(session)
  const at = order.findIndex((one) => one.shot.id === shotId)
  if (at < 0) throw new Error('That shot does not exist')
  const { shot, scene, number, sceneNumber } = order[at]
  const shotStates = (states ?? scriptStates(session)).get(shotId)
  if (!shotStates) throw new Error('That shot has no states')
  const byId = itemIndex(items)

  const before = at > 0 ? order[at - 1]! : null
  const continues = continuesOf(session, shot, before && before.scene.id === scene.id ? before.shot : null)
  // a plate from the camera's side only for a shot that composes its own first frame; a continued one starts from the take before
  const composes = !continues && !shot.pins.first && shot.model !== 'references'
  const cuts = !continues && !!before && before.scene.id === scene.id
  const beforeTake = cuts && before!.shot.chosenTake ? byId.get(before!.shot.chosenTake) : undefined
  const cutFrom = beforeTake && isReady(beforeTake) ? { take: beforeTake.id, rev: beforeTake.rev } : null
  // a side plate only for a scene's opening frame, and only for a side that is a side of the room
  const needs = needsOf(session, shot, scene, shotStates, byId, composes && !cuts ? plateSide(session, shot.camera.side) : null)
  const lastWanted = flowOf(session) !== 'continuous' && !shot.pins.last && shot.seconds >= 4 && endsElsewhere(shot, shotStates)
  // a shot that opens on its own frame of one person (a close still on its subject) needs only that person's looks: the take runs
  // from the frame, so nobody else's look is made for it
  const solo = composes && shot.model !== 'references' ? soloOf(session, { shot }, shotStates.start) : null
  const looks = shot.pins.references ? [] : dressedLooksOf(session, shot, scene, shotStates, items).filter((look) => !solo || look.entity === solo)
  const references = referencesOf(session, shot, scene, shotStates, needs, byId, looks)
  const first = firstOf(shot, continues, before, items, byId)
  const continuation = continuationOf(shot, continues, before, byId)
  const last = lastOf(shot, items, byId)
  const { voices, problems: voiceProblems } = voicesOf(session, shot, scene, byId)
  const blocking = blockingOf(session, shot, scene, shotStates)
  const loras = shotLoras(session, shot, shotStates, options)
  const continuedTake = continuation ? byId.get(continuation.take) : undefined
  const words = wordsOf(session, shot, scene, shotStates, references, loras.video, {
    continues, before: continues ? sceneSoFar(session, order, at) : [], ends: continuedTake?.check?.ends ?? null, frames: effectiveModel(shot, first, continuation) === 'frames',
  })
  const prompt = specPrompt(specFrom(session, { shot, first, continuation, last, references, voices, blocking, words }))

  const problems: RuleProblem[] = [
    ...shotStates.problems,
    ...plausibilityOf(session, scene, shot, shotStates),
    ...needs.filter((need) => need.state !== 'drawn').map((need) => needProblem(session, scene, shot, need)),
    // a dressed look its drawings are ready for but that is not made yet: the drive makes it
    ...looks.filter((look) => (look.uses.includes('start') || (lastWanted && look.uses.includes('end'))) && look.state !== 'ready').map((look): RuleProblem => ({
      level: 'error', scene: scene.id, shot: shot.id, entity: look.entity, event: null,
      message: look.state === 'making' ? `${nameOf(session, look.entity)}'s dressed look is still being made` : `${nameOf(session, look.entity)} has no dressed look in what they wear here yet`,
      fix: look.state === 'making' ? 'Wait for it to finish' : 'Make it (the drive makes it)',
    })),
    ...[first, last, ...references, ...voices].filter((one): one is DerivedInput => !!one?.problem).map((one) => inputProblem(shot, scene, one)),
    ...voiceProblems,
  ]
  // a continuous script composes no last frame: the take carries on into the next shot, which continues from its real end
  const wantsLast = lastWanted
  const wantsFrame = composes
  if (shot.model === 'frames' && !first) {
    problems.push({ level: 'error', scene: scene.id, shot: shot.id, entity: null, event: null, message: 'A frames shot needs a first frame', fix: 'Compose its scene drawing (the first frame), pin one, or continue the shot before' })
  } else if (wantsFrame && !first) {
    problems.push({ level: 'warning', scene: scene.id, shot: shot.id, entity: null, event: null, message: 'The shot has no first frame yet: a take that does not continue another starts from its scene drawing', fix: 'Compose the scene drawing (the first frame) so the take starts from it' })
  }
  // someone bare at a scene's very start may be a forgotten outfit; bare after undressing on screen is the story
  const opensScene = at === 0 || order[at - 1]!.scene.id !== scene.id
  for (const state of opensScene ? Object.values(shotStates.start) : []) {
    const entity = entityById(session, state.entity)
    if (entity?.kind === 'character' && state.present && !state.offscreen && !(state.wearing ?? []).length) {
      problems.push({ level: 'warning', scene: scene.id, shot: shot.id, entity: entity.id, event: null, message: `${entity.name} wears nothing in this shot`, fix: `Give ${entity.name} an outfit in the scene's start, unless the story has them bare` })
    }
  }

  const inputs = [first, last, ...references, ...voices].filter((one): one is DerivedInput => !!one).map((one) => [one.role, one.item, one.side, one.item ? byId.get(one.item)?.rev ?? null : null])
  const key = hashOf(canonical({
    start: shotStates.start, end: shotStates.end, events: shot.events, camera: shot.camera, seconds: shot.seconds, model: shot.model, continues: shot.continues, continued: continues, continuation, pins: shot.pins,
    inputs, prompt, preset: session.settings.preset, canvas: session.settings.canvas, loras,
  }))
  const clothes = clothesOf(session, order, at, shotStates)
  if (clothes) problems.push(clothes)
  // its pace, unless its chosen take was made for the shot as it is now
  const chosen = shot.chosenTake ? byId.get(shot.chosenTake) : undefined
  problems.push(...pacingOf(session, order, at, shotStates, byId, chosen?.kind === 'take' && chosen.state === 'ready' && chosen.key === key))

  return {
    shot, scene, number, sceneNumber, states: shotStates, needs, looks, references, first, continuation, continues, cuts, cutFrom, last, wantsLast, voices, blocking, wantsFrame, words, prompt, problems,
    ready: !problems.some((problem) => problem.level === 'error'), key, loras,
  }
}

export function deriveScript(session: ScriptsSession, items: readonly ScriptsItem[], options: DeriveOptions = {}): Map<string, DerivedShot> {
  const states = scriptStates(session)
  const derived = new Map<string, DerivedShot>()
  for (const { shot } of storyShots(session)) derived.set(shot.id, deriveShot(session, items, shot.id, states, options))
  return derived
}

/** A take made for other words, states or inputs than the shot has now (a scene drawing has its own: `frameStale`). */
export const isStale = (item: ScriptsItem, derived: DerivedShot) => item.kind === 'take' && item.key !== null && item.key !== derived.key

/**
 * The key of what a shot's scene drawing is composed from now: its words, the picture it is drawn on and its references at their
 * revisions, its LoRAs and the edit engine. A scene drawing keeps the key it was composed from (`recipe.frameKey`).
 */
export function frameKeyOf(session: ScriptsSession, items: readonly ScriptsItem[], derived: DerivedShot, role: 'first' | 'last', own: string | null): string {
  const engine = editEngineOf(session)
  const plan = frameInstruction(session, derived, role, { instruction: own, edit: editStyleOf(engine) })
  const byId = itemIndex(items)
  const rev = (id: string) => [id, byId.get(id)?.rev ?? null]
  return hashOf(canonical({ instruction: plan.instruction, base: plan.base ? [plan.base, rev(plan.base.replace(/#.*$/, ''))[1]] : null, references: plan.references.map(rev), loras: derived.loras.picture, engine }))
}

/**
 * Why a shot's scene drawing no longer matches the shot (its words, its people or their pictures changed since it was composed), or
 * null when it does or keeps no key (one composed before keys were kept).
 */
export function frameStale(session: ScriptsSession, items: readonly ScriptsItem[], item: ScriptsItem, derived: DerivedShot): string | null {
  if (item.kind !== 'frame' || item.state !== 'ready' || (item.for.role !== 'first' && item.for.role !== 'last')) return null
  const kept = typeof item.recipe?.frameKey === 'string' ? item.recipe.frameKey : null
  if (!kept) return null
  const own = typeof item.recipe?.own === 'string' ? item.recipe.own : null
  return frameKeyOf(session, items, derived, item.for.role, own) === kept ? null : 'The shot changed since this scene drawing (its words, its people or their pictures)'
}

// ---- What a take was made from ----------------------------------------------------------------------------------------

/** Every picture and sound the shot reads now, with the revision each has and how the page names it. */
function inputsOf(derived: DerivedShot, byId: Map<string, ScriptsItem>): TakeBasis['inputs'] {
  return [derived.first, derived.last, ...derived.references, ...derived.voices]
    .flatMap((one) => (one?.item ? [{ role: one.role, item: one.item, rev: byId.get(one.item)?.rev ?? 0, label: one.label }] : []))
}

/** What a take of the shot is made from now, kept on the take when it is queued (`ScriptsItem.basis`). */
export function basisOf(session: ScriptsSession, items: readonly ScriptsItem[], derived: DerivedShot): TakeBasis {
  const { shot } = derived
  return {
    events: structuredClone(shot.events), camera: { ...shot.camera }, seconds: shot.seconds, model: effectiveModel(shot, derived.first, derived.continuation), continues: derived.continues, continued: derived.continuation ? { ...derived.continuation } : null,
    ...(derived.loras.video.length ? { videoLoras: structuredClone(derived.loras.video) } : {}),
    prompt: derived.prompt, preset: session.settings.preset, canvas: { ...session.settings.canvas },
    inputs: inputsOf(derived, itemIndex(items)), start: structuredClone(derived.states.start), end: structuredClone(derived.states.end),
  }
}

/**
 * What changed in the shot since a take was made, as plain sentences in the order the shot reads them: its actions and lines, the
 * camera, length and model, who starts or ends differently, the pictures and sounds it reads (redrawn, replaced, added, dropped), the
 * preset and canvas. Empty: nothing changed; null: the take kept no record of what it was made from.
 */
export function takeChanges(session: ScriptsSession, items: readonly ScriptsItem[], take: ScriptsItem, derived: DerivedShot): string[] | null {
  const basis = take.basis
  if (!basis) return null
  const same = (a: unknown, b: unknown) => canonical(a) === canonical(b)
  const { shot } = derived
  const out: string[] = []
  if (!same(basis.events, shot.events)) out.push('What happens in the shot changed')
  if (!same(basis.camera, shot.camera)) out.push('The camera changed')
  if (basis.seconds !== shot.seconds) out.push(`The length changed from ${basis.seconds} s to ${shot.seconds} s`)
  const model = effectiveModel(shot, derived.first, derived.continuation)
  if (basis.model !== model) out.push(model === 'frames' ? 'It starts from a first frame now' : 'It renders from the reference pictures now')
  if (basis.continues !== derived.continues) out.push(derived.continues ? 'It continues the shot before now' : 'It no longer continues the shot before')
  if (!same(basis.continued ?? null, derived.continuation)) out.push('The take it continues changed')
  for (const [verb, then, now] of [['starts', basis.start, derived.states.start], ['ends', basis.end, derived.states.end]] as const) {
    for (const id of new Set([...Object.keys(then), ...Object.keys(now)])) {
      if (!same(then[id], now[id])) out.push(`${nameOf(session, id)} ${verb} differently`)
    }
  }
  const current = inputsOf(derived, itemIndex(items))
  for (const before of basis.inputs) {
    const kept = current.find((one) => one.role === before.role && one.item === before.item)
    if (kept) {
      if (kept.rev !== before.rev) out.push(`${before.label} was redrawn`)
      continue
    }
    out.push(current.some((one) => one.role === before.role && one.label === before.label) ? `${before.label} is another picture now` : `${before.label} is no longer used`)
  }
  for (const now of current) {
    if (!basis.inputs.some((before) => before.role === now.role && (before.item === now.item || before.label === now.label))) out.push(`${now.label} is used now`)
  }
  if (!same(basis.videoLoras ?? [], derived.loras.video)) out.push('The shot\'s LoRAs for its takes changed')
  if (basis.preset !== session.settings.preset) out.push('The take preset changed')
  if (!same(basis.canvas, session.settings.canvas)) out.push('The canvas changed')
  if (!out.length && basis.prompt !== derived.prompt) out.push('The words H3 is sent changed')
  return [...new Set(out)]
}

// ---- Drawings ---------------------------------------------------------------------------------------------------------

const VIEW_WORDS: Record<EntityKind, Partial<Record<DrawingView, string>>> = {
  character: {
    front: 'Full body from head to feet, standing straight in a relaxed neutral pose, arms a little away from the body, hands open and empty, seen from the front',
    'three-quarter': 'Full body from head to feet, standing straight in a relaxed neutral pose, hands open and empty, seen in three-quarter view',
    side: 'Full body from head to feet, standing straight in a relaxed neutral pose, hands open and empty, seen in profile from the side',
    back: 'Full body from head to feet, standing straight in a relaxed neutral pose, seen from behind',
    face: 'A close portrait of the head and shoulders, neutral expression, looking at the camera',
  },
  outfit: { front: 'Seen from the front', back: 'Seen from the back' },
  object: { front: 'Seen from the front', side: 'Seen from the side', detail: 'A close view of its detail' },
  place: { wide: 'A wide view across the place, from inside it where its scenes happen', close: 'A closer view of one part of the place' },
}

/** The medium a reference opens with when the story names no style: a clean studio picture, a place photographed as it is. */
const MEDIUM: Record<EntityKind, string> = { character: 'Studio photograph', outfit: 'Studio product photograph', object: 'Studio product photograph', place: 'Photograph' }

/** How a character's base references are dressed: bare, in plain underwear, or in plain everyday clothes; what they wear in the story is an outfit of its own. */
export type Body = 'bare' | 'underwear' | 'dressed'

/** The youngest age the story must state for a character to be drawn bare or in underwear. */
export const ADULT_AGE = 18
/** Whether the story states a character is an adult: an age of 18 or over. */
export const isStatedAdult = (entity: Pick<Entity, 'kind' | 'age'>): boolean => entity.kind === 'character' && typeof entity.age === 'number' && entity.age >= ADULT_AGE

/**
 * How a character's base references are drawn: bare only for a stated adult while adult content is on (`adult`: the workspace
 * allows it and the script is set adult, `adultOf`), in plain underwear for a stated adult otherwise, and in plain everyday clothes
 * for anyone else (under 18, or no age stated). Null for anything that is not a character.
 */
export function bodyOf(entity: Pick<Entity, 'kind' | 'age'>, adult: boolean): Body | null {
  if (entity.kind !== 'character') return null
  if (!isStatedAdult(entity)) return 'dressed'
  return adult ? 'bare' : 'underwear'
}

/**
 * Whether a picture showing these entities must run on the engine's standard text encoder with no LoRAs: it shows a character the
 * story does not state is an adult. The script's own text encoder and LoRAs are for pictures of stated adults and things only.
 */
export function needsStandardTools(session: ScriptsSession, entityIds: readonly (string | null)[]): boolean {
  return entityIds.some((id) => {
    const entity = entityById(session, id)
    return entity?.kind === 'character' && !isStatedAdult(entity)
  })
}

const BODY_WORDS: Record<Body, string> = {
  bare: 'Completely naked, full frontal nudity, the whole body visible, barefoot',
  underwear: 'Wearing only plain neutral underwear covering the chest and hips: a simple plain crop top and plain briefs, barefoot',
  dressed: 'Wearing a plain fitted grey t-shirt and plain grey knee-length shorts, barefoot',
}

const BODY_TAGS: Record<Body, string> = {
  bare: 'completely nude, nipples, pussy, barefoot',
  underwear: 'underwear, crop top, briefs, barefoot',
  dressed: 't-shirt, grey shirt, shorts, grey shorts, barefoot',
}

const lowerFirst = (text: string) => text.charAt(0).toLowerCase() + text.slice(1)

const MEDIUM_TAGS: Record<EntityKind, string> = { character: '', outfit: 'product shot', object: 'still life', place: 'scenery' }

const VIEW_TAGS: Record<EntityKind, Partial<Record<DrawingView, string>>> = {
  character: {
    front: 'solo, full body, standing, straight-on, looking at viewer, arms at sides, open hands',
    'three-quarter': 'solo, full body, standing, three-quarter view',
    side: 'solo, full body, standing, from side, profile',
    back: 'solo, full body, standing, from behind',
    face: 'solo, portrait, upper body, looking at viewer, close-up',
  },
  outfit: { front: 'no humans, still life, flat lay, from front', back: 'no humans, still life, flat lay, from behind' },
  object: { front: 'no humans, from front', side: 'no humans, from side', detail: 'no humans, close-up' },
  place: { wide: 'scenery, no humans, wide shot', close: 'scenery, no humans, close-up' },
}

/**
 * What a drawing must not become, per kind, after the engine preset's own negative (quality, watermark, signature): kept short, since
 * a crowded negative weakens every tag in it. A character is never drawn as a minor, whatever the card says.
 */
const DRAW_NEGATIVE: Record<EntityKind, string> = {
  character: 'multiple views, comic, text, multiple girls, multiple boys, loli, shota, child',
  outfit: 'multiple views, comic, text, person, mannequin, body, model',
  object: 'multiple views, comic, text',
  place: 'multiple views, comic, text, people',
}
const BODY_NEGATIVE: Record<Body, string> = { bare: 'clothes, shoes, jewelry', underwear: 'nude, topless, nipples, pussy, penis', dressed: 'nude, nipples, pussy, penis, underwear' }

/**
 * How a character's plain underwear is said, from the card's words: a woman in a plain crop top and briefs, a man in plain boxer briefs
 * and a plain undershirt, anyone else in both a top and briefs; chest and hips are always covered (a picture told only "underwear" came
 * out bare-chested).
 */
const UNDERWEAR_WORDS: Record<'woman' | 'man' | 'person', string> = {
  woman: 'Wearing only plain neutral underwear covering the chest and hips: a simple plain crop top and plain briefs, barefoot',
  man: 'Wearing only plain neutral underwear covering the chest and hips: a plain fitted undershirt and plain boxer briefs, barefoot',
  person: BODY_WORDS.underwear,
}
const UNDERWEAR_TAGS: Record<'woman' | 'man' | 'person', string> = { woman: 'underwear, crop top, briefs, barefoot', man: 'underwear, undershirt, boxer briefs, barefoot', person: BODY_TAGS.underwear }
const bodyWords = (body: Body, entity: Pick<Entity, 'card'>) => body === 'underwear' ? UNDERWEAR_WORDS[sexOf(entity)] : BODY_WORDS[body]
const bodyTags = (body: Body, entity: Pick<Entity, 'card'>) => body === 'underwear' ? UNDERWEAR_TAGS[sexOf(entity)] : BODY_TAGS[body]

const dedupeTags = (text: string): string => {
  const seen = new Set<string>()
  return text.split(',').map((tag) => tag.trim()).filter((tag) => tag && !seen.has(tag.toLowerCase()) && !!seen.add(tag.toLowerCase())).join(', ')
}

/**
 * The words a drawing is generated from: the medium (the story's style, else a studio picture), the card, the look, the body and
 * the view, as a clean reference and nothing else, plus the negative that keeps it one picture. `style` says how the engine reads
 * words: Danbooru tags (the entity's and look's own tags, else tags made from their words, `fromWords`), or sentences, which never
 * name what to leave out (that is the negative's). A character is drawn as `body` says, since what they wear is an outfit of its
 * own; a worn thing as a product photo of that one item alone (no other clothes, person, mannequin or hanger); a place empty.
 */
export function drawingPrompt(
  session: ScriptsSession, entityId: string, appearanceId: string, view: DrawingView, side: string | null, options: { body?: Body | null; style?: PromptStyle } = {},
): { prompt: string; negative: string; fromWords: boolean } {
  // a character's own drawings show the body and natural hair: what it wears anywhere in the story (a wig, a dress) is left out of its words
  const worn = wornWords(session, entityId)
  const entity = entityById(session, entityId)
  if (!entity) throw new Error('That entity does not exist')
  const appearance = entity.appearances.find((one) => one.id === appearanceId)
  if (!appearance) throw new Error(`${entity.name} has no such appearance`)
  const body = entity.kind === 'character' && options.body && view !== 'face' ? options.body : null
  const negative = dedupeTags([DRAW_NEGATIVE[entity.kind], body ? BODY_NEGATIVE[body] : ''].filter(Boolean).join(', '))
  const card = withoutWorn(entity.card.trim(), worn).text || entity.name
  const looks = withoutWorn(appearance.description.trim() || (/^as written$/i.test(appearance.label.trim()) ? '' : appearance.label.trim()), worn).text
  if ((options.style ?? 'prose') === 'tags') {
    // stored tags are read as the booru writes them: a chat reply or prose saved as tags before they were checked counts as none
    const ownTags = withoutWorn(normalizeTags(entity.tags ?? ''), worn, true).text
    const lookTags = withoutWorn(normalizeTags(appearance.tags ?? ''), worn, true).text
    const fromWords = !ownTags
    const entityTags = ownTags || tagsFromWords(card)
    const count = entity.kind === 'character' && !/\b[0-9](girl|boy)s?\b/.test(entityTags) ? countTag({ card, tags: entityTags }) : ''
    const tags = [
      (session.story.medium?.trim() ? tagsFromWords(session.story.medium) : '') || MEDIUM_TAGS[entity.kind],
      count, entityTags, body === 'bare' ? 'adult' : '', lookTags || tagsFromWords(looks), body ? bodyTags(body, entity) : '',
      VIEW_TAGS[entity.kind][view] ?? `${view} view`, entity.kind === 'place' ? '' : 'simple background, grey background',
    ].filter(Boolean).join(', ')
    return { prompt: dedupeTags(tags), negative, fromWords }
  }
  // a reference is rendered in the script's medium on neutral studio terms, never in the scenes' style (their light and lens)
  const medium = session.story.medium?.trim() || MEDIUM[entity.kind]
  const viewWords = VIEW_WORDS[entity.kind][view] ?? `Seen in ${view} view`
  const sideWords = side ? (view === 'close' ? ` showing ${nameOf(session, side)}` : `, ${sideSeen(nameOf(session, side))}`) : ''
  const kind = { character: 'Character reference of', outfit: 'Product photo of', object: 'Object reference of', place: '' }[entity.kind]
  const prompt = [medium, kind ? `${kind} ${lowerFirst(card)}` : card, looks, body ? bodyWords(body, entity) : '', `${viewWords}${entity.kind === 'place' ? sideWords : ''}`, ALONE[entity.kind]].filter(Boolean).map(sentence).join(' ')
  return { prompt, negative, fromWords: false }
}

/**
 * What keeps a drawing a reference and nothing more: a person, an outfit or an object alone on a plain background, a place empty
 * (people are put into it when a scene drawing is made), always one picture.
 */
const ALONE: Record<EntityKind, string> = {
  character: 'One person alone on a plain light grey background, even soft light, a single full picture',
  outfit: 'The single item alone, centred, on a plain light grey background in even soft light. Nothing else in the picture: no other clothes, no person, no mannequin, no body, no hanger',
  object: 'The object alone on a plain light grey background, even soft light, a single full picture',
  place: 'The place empty and quiet, a single full picture',
}

/**
 * A drawing told by a caption of Bit's (or the user's) own: the caption replaces the template's description, never its body. A
 * character's body words (underwear covering chest and hips, everyday clothes, or bare as `bodyOf` says), the alone-on-a-plain-
 * background sentence and the body's negative are added every time, so a caption can never draw someone bare the rules keep dressed.
 */
export function captionPrompt(session: ScriptsSession, entityId: string, caption: string, view: DrawingView, body: Body | null): { prompt: string; negative: string } {
  const entity = entityById(session, entityId)
  if (!entity) throw new Error('That entity does not exist')
  const worn = entity.kind === 'character' && body && view !== 'face' ? body : null
  const negative = dedupeTags([DRAW_NEGATIVE[entity.kind], worn ? BODY_NEGATIVE[worn] : ''].filter(Boolean).join(', '))
  const prompt = [caption.trim(), worn ? bodyWords(worn, entity) : '', ALONE[entity.kind]].filter(Boolean).map(sentence).join(' ')
  return { prompt, negative }
}

/** Edits keep the look of the picture they change: a drawing stays a drawing, a photograph a photograph. */
const keepStyle = (edit: EditStyle): string => {
  const source = pictureName(edit, 0)
  return `Keep the exact art style of ${source}: the same rendering, line work, shading and colours (do not make it photographic if it is drawn, nor drawn if it is a photograph).`
}

const VIEW_DIRECTION: Record<DrawingView, string> = {
  front: 'seen from the front', 'three-quarter': 'seen in three-quarter view', side: 'seen from the side', back: 'seen from behind', face: 'as a close portrait of the head and shoulders',
  detail: 'as a close view of its detail', wide: 'in a wide view', close: 'in a closer view',
}

/**
 * How a turned view is told, spelled out: an edit engine keeps the pose of the picture it is given unless the turn is said in full
 * (FLUX 3 Image Klein drew "a three-quarter view" facing front).
 */
const TURN: Partial<Record<DrawingView, string>> = {
  'three-quarter': 'turned 45 degrees toward the right edge of the picture, so the body and face are seen at a three-quarter angle: the shoulder on the left of the picture is nearer the camera and the other turned away, both eyes visible, the nose pointing toward the right edge of the picture',
  side: 'turned 90 degrees in full profile, facing the right edge of the picture: only one side of the body and face is visible, one eye, the nose and the chin in silhouette',
  back: 'turned all the way around with the back to the camera: the back of the head, the shoulders, the back and the legs are visible and the face is not',
}
const THING_TURN: Partial<Record<DrawingView, string>> = {
  side: 'turned 90 degrees so that its side faces the camera and its front points toward the right edge of the picture',
  back: 'turned all the way around so that its back faces the camera and its front is not visible',
  detail: 'seen up close, its most telling part filling the picture',
}

// How an edit engine is told what to make and names its pictures: one shared helper (src/lib/image-inference/edit-style.ts).
export { editStyleOf, pictureName, type EditStyle }

/**
 * The edit that turns a front (or wide) drawing into another view of the same thing, in the edit engine's style: an instruction
 * for Qwen-Image 2.1 Edit, a whole caption of the result for FLUX 3 Image Klein. The turn is spelled out, and what the front wears is
 * kept as it is (the words of the body are the front's, never restated here, so a view never dresses or undresses anyone). `style` is
 * the story's look.
 */
export function viewInstruction(view: DrawingView, kind: EntityKind = 'character', options: { side?: string | null; edit?: EditStyle; style?: string; body?: Body | null } = {}): string {
  const side = options.side ?? null
  const toward = `${VIEW_DIRECTION[view]}${side && kind === 'place' ? `, ${sideSeen(side)}` : ''}`
  const turn = kind === 'character' ? TURN[view] : kind === 'place' ? null : THING_TURN[view]
  if ((options.edit ?? 'instruction') === 'instruction') {
    switch (kind) {
      case 'character': return `The same person ${turn ?? toward}: the same body, face, skin and hair, the same neutral standing pose, dressed exactly the same, on the same plain light grey background. ${keepStyle('instruction')}`
      case 'outfit': return `The same single item alone, ${turn ?? toward}, centred on the same plain light grey background, with nothing else in the picture: no other clothes, no person, no mannequin, no body, no hanger. ${keepStyle('instruction')}`
      case 'object': return `The same object, ${turn ?? toward}, on the same plain light grey background. ${keepStyle('instruction')}`
      case 'place': return `The same place, ${toward}, the same dressing and light, empty, with no people in it. ${keepStyle('instruction')}`
    }
  }
  const medium = options.style?.trim() || MEDIUM[kind]
  const source = pictureName('caption', 0)
  switch (kind) {
    case 'character': return view === 'face'
      ? `${sentence(medium)} A close portrait of the head and shoulders of the same person as in ${source}, facing the camera with a neutral expression: the same face, eyes, skin and hair. A plain light grey background and even soft light. Their face and hair stay exactly as in ${source}. ${keepStyle('caption')}`
      : `${sentence(medium)} The same person as in ${source}, ${turn ?? toward}. The same face, body, skin, hair and build, wearing exactly what they wear in ${source} and nothing more, standing straight with the arms relaxed at the sides and the hands open and empty, the full body from head to feet in the picture. One person alone on a plain light grey background in even soft light. Only the direction the person faces changes; everything else stays exactly as in ${source}. ${keepStyle('caption')}`
    case 'outfit': return `${sentence(medium)} The same single item as in ${source}, alone, ${turn ?? toward}: the same cut, fabric, colours and details, centred on a plain light grey background in even soft light, with nothing else in the picture: no other clothes, no person, no mannequin, no body, no hanger. Only the direction the clothes face changes; they stay exactly as in ${source}. ${keepStyle('caption')}`
    case 'object': return `${sentence(medium)} The same object as in ${source}, ${turn ?? toward}: the same shape, size, materials, colours and marks, alone on a plain light grey background in even soft light. Only the direction it faces changes; it stays exactly as in ${source}. ${keepStyle('caption')}`
    case 'place': return `${sentence(medium)} The same place as in ${source}, ${toward}: the same layout, furniture, materials, dressing and light, empty, with no people in it. Everything in the place stays exactly as in ${source}; only the camera's position changes. ${keepStyle('caption')}`
  }
}

/**
 * An edit asked for in words (the user's or Bit's), in the edit engine's style: as given for an instruction engine; for a caption
 * engine, the change folded into a caption of the result that keeps everything else of the picture.
 */
export function editInstruction(instruction: string, kind: EntityKind, options: { edit?: EditStyle; style?: string } = {}): string {
  const words = instruction.trim()
  if ((options.edit ?? 'instruction') === 'instruction') return /\b(style|photograph|photographic|anime|cartoon|painting|illustration|sketch|render)/i.test(words) ? words : `${sentence(words)} ${keepStyle('instruction')}`
  const source = pictureName('caption', 0)
  const what = { character: 'person', outfit: 'clothes', object: 'object', place: 'place' }[kind]
  const medium = options.style?.trim()
  return `${medium ? `${sentence(medium)} ` : ''}The same ${what} as in ${source}, the same picture, with one change: ${sentence(lowerFirst(words))} Everything else stays exactly as in ${source}: the same ${kind === 'place' ? 'layout, light and camera' : 'look, pose, background and light'}.`
}

/** What a dressed look's edit says about the worn things, split as it tells them. */
export type LookChange = { takeOff: string[]; putOn: string[]; showing: string[]; stays: string[] }

/**
 * What changes between what a look is dressed from (`from`: null for the appearance's front, which wears nothing of the story's) and
 * what it wears: things that come off, things that go on, things worn in both that were hidden under another layer and show now,
 * and things that show in both and stay. What shows follows the layers with the whole body in the picture (`shownGarments`).
 */
export function lookChange(session: ScriptsSession, from: readonly string[] | null, wearing: readonly string[]): LookChange {
  const name = (id: string) => entityById(session, id)?.name ?? id
  const before = from ?? []
  const shownBefore = shownGarments(before, name)
  const shownNow = shownGarments(wearing, name)
  return {
    takeOff: before.filter((id) => !wearing.includes(id)),
    putOn: wearing.filter((id) => !before.includes(id)),
    showing: wearing.filter((id) => before.includes(id) && !shownBefore.includes(id) && shownNow.includes(id)),
    stays: wearing.filter((id) => before.includes(id) && shownBefore.includes(id) && shownNow.includes(id)),
  }
}

/**
 * The words of a dressed look's edit of its one picture (image 1), in the edit engine's style, from the worn things' names and cards:
 * what comes off, what goes on, what shows now underneath and what stays; the face, body, skin, build, pose, framing and the plain
 * background stay exactly, and the hair too unless a wig goes on or comes off. `medium` is the script's medium, never its style.
 */
export function lookInstruction(session: ScriptsSession, person: string, from: readonly string[] | null, wearing: readonly string[], options: { edit?: EditStyle; medium?: string } = {}): string {
  const edit = options.edit ?? 'instruction'
  const change = lookChange(session, from, wearing)
  const outfit = (id: string) => entityById(session, id)
  const named = (id: string) => outfit(id)?.name ?? id
  const described = (id: string) => { const card = outfit(id)?.card.trim(); return card ? `${named(id)} (${lowerFirst(card).replace(/[.\s]+$/, '')})` : named(id) }
  const list = (ids: readonly string[], words: (id: string) => string) => ids.map(words).join('; ')
  const picture = pictureName(edit, 0)
  const wig = (ids: readonly string[]) => ids.some((id) => /\bwig\b/i.test(named(id)))
  const hair = wig(change.putOn) ? 'the wig goes on over the hair and hides it completely' : wig(change.takeOff) ? 'with the wig off, their own natural hair shows' : 'the hair stays exactly the same'
  const under = ['under-top', 'under-bottom', 'under-both'] as GarmentPlace[]
  const ownUnder = wearing.some((id) => under.includes(garmentPlace(named(id))))
  const underwear = from === null ? (ownUnder ? 'Any plain underwear in the picture is replaced by what goes on.' : 'Any plain underwear in the picture stays under what goes on.') : ''
  const keep = `The face, body, skin, build, pose, framing and the plain light grey background stay exactly as in ${picture}; ${hair}.`
  if (edit === 'caption') {
    const medium = options.medium?.trim()
    const worn = [...change.putOn.map(described), ...[...change.showing, ...change.stays].map(named)]
    return [
      medium ? sentence(medium) : '', `The same person as in ${picture}, ${person}, wearing ${worn.join(', ') || 'nothing'}, each exactly as described.`,
      change.takeOff.length ? `${change.takeOff.map(named).join(', ')} no longer worn.` : '', underwear, keep, keepStyle(edit),
    ].filter(Boolean).join(' ')
  }
  return [
    `Change only what the person in ${picture}, ${person}, wears.`,
    change.takeOff.length ? `Take off: ${list(change.takeOff, named)}.` : '',
    change.putOn.length ? `Put on: ${list(change.putOn, described)}.` : '',
    change.showing.length ? `Now showing underneath: ${list(change.showing, described)}.` : '',
    change.stays.length ? `Stays exactly as in ${picture}: ${list(change.stays, named)}.` : '',
    underwear, keep, keepStyle(edit),
  ].filter(Boolean).join(' ')
}

/** How a scene drawing and a take look: the script's medium, then its style (light, lens, colour, mood); a reference uses the medium alone. */
export const sceneLook = (session: Pick<ScriptsSession, 'story'>): string =>
  [session.story.medium?.trim() ?? '', session.story.style.trim()].filter(Boolean).map((part) => part.replace(/[.\s]+$/, '')).join('. ')

/** Words of a garment's name that say nothing of what it is. */
const NAME_FILLER = new Set(['the', 'a', 'an', 'of', 'and', 'with', 'in', 'on', 'her', 'his', 'their', 'its', 'new', 'old', 'pair'])

/**
 * The words that give away something a character wears somewhere in the story: each worn thing's head noun ("wig", "dress", "boots")
 * and the compound words of its name and card the character's own card does not have ("silver-blonde"). A character's own drawings
 * are of the body and natural hair only, so these never enter them.
 */
export function wornWords(session: ScriptsSession, entityId: string): string[] {
  const entity = entityById(session, entityId)
  if (entity?.kind !== 'character') return []
  const worn = new Set<string>()
  for (const scene of session.scenes) for (const id of scene.start[entityId]?.wearing ?? []) worn.add(id)
  for (const states of scriptStates(session).values()) for (const state of [states.start[entityId], states.end[entityId]]) for (const id of state?.wearing ?? []) worn.add(id)
  const own = entity.card.toLowerCase()
  const first = entity.name.split(/\s+/)[0]!.toLowerCase()
  const words = new Set<string>()
  for (const id of worn) {
    const outfit = entityById(session, id)
    if (outfit?.kind !== 'outfit') continue
    const named = outfit.name.toLowerCase().replace(/['’]s\b/g, '').split(/[^a-z0-9-]+/).filter((word) => word && !NAME_FILLER.has(word) && word !== first)
    const head = named.at(-1)
    if (head && head.length > 2) words.add(head)
    for (const word of [...named, ...outfit.card.toLowerCase().split(/[^a-z0-9-]+/)]) if (word.includes('-') && word.length > 4 && !own.includes(word)) words.add(word)
  }
  return [...words]
}

/**
 * Text with what a character wears taken out: a bracketed aside that names a worn thing goes, then every sentence (or tag) that still
 * does. Answers the text and how many parts went.
 */
export function withoutWorn(text: string, words: readonly string[], tags = false): { text: string; dropped: number } {
  if (!words.length) return { text, dropped: 0 }
  const pattern = new RegExp(`(^|[^a-z0-9-])(${words.map((word) => word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')})(?=$|[^a-z0-9-])`, 'i')
  let dropped = 0
  const asides = text.replace(/\s*\(([^)]*)\)/g, (whole, inner: string) => (pattern.test(inner) ? (dropped++, '') : whole))
  const parts = tags ? asides.split(/\s*,\s*/) : asides.match(/[^.!?]+[.!?]*\s*/g) ?? [asides]
  const kept = parts.filter((part) => !(pattern.test(part) && ++dropped))
  return { text: (tags ? kept.join(', ') : kept.join('')).trim(), dropped }
}

/** The words a drawing is made from (the story's style, the entity's card and age, the look, the view), as a key kept on the drawing. */
export function drawingKeyOf(session: ScriptsSession, entity: Entity, appearance: Appearance, view: DrawingView, side: string | null): string {
  return hashOf(canonical({
    medium: session.story.medium?.trim() ?? '', kind: entity.kind, card: entity.card.trim(), age: entity.age ?? null, label: appearance.label.trim(), look: appearance.description.trim(), view, side,
    // tags count only once written, so a drawing made before tags existed keeps its key
    ...entity.tags?.trim() ? { tags: entity.tags.trim() } : {},
    ...appearance.tags?.trim() ? { lookTags: appearance.tags.trim() } : {},
  }))
}

/**
 * Why a drawing no longer matches the World, or null when it does (or nothing is known: an upload, an older drawing). A drawing made
 * from words is out of date when its entity's card, age, look or the story's style changed since; another view made from the front
 * is out of date when the front was redrawn or replaced since, or is itself out of date.
 */
export function drawingStale(session: ScriptsSession, items: readonly ScriptsItem[], item: ScriptsItem): string | null {
  if (item.kind !== 'drawing' || item.state !== 'ready') return null
  const entity = entityById(session, item.for.entity)
  const appearance = entity?.appearances.find((one) => one.id === item.for.appearance)
  const drawing = appearance?.drawings.find((one) => one.item === item.id)
  if (!entity || !appearance || !drawing) return null
  const recipe = (item.recipe ?? {}) as Record<string, unknown>
  if (recipe.made === 'view') {
    const source = item.inputs.find((one) => one.as === 'source')
    const front = source ? items.find((one) => one.id === source.item) : undefined
    if (!source || !front) return 'The front it was drawn from is gone'
    const slot = appearance.drawings.find((one) => one.view === (entity.kind === 'place' ? 'wide' : 'front') && one.side === null)
    if (slot?.item !== front.id) return 'The front it was drawn from was replaced'
    if (front.rev !== source.rev) return 'The front it was drawn from was redrawn'
    return drawingStale(session, items, front) ? 'The front it was drawn from is out of date' : null
  }
  const key = typeof recipe.drawingKey === 'string' ? recipe.drawingKey : null
  if (!key) return null
  return key === drawingKeyOf(session, entity, appearance, drawing.view, drawing.side) ? null : `${entity.name}'s card or look changed since it was drawn`
}

// ---- Frames -----------------------------------------------------------------------------------------------------------

/**
 * A shot's scene drawing (its first or last frame) in the edit engine's style: the place's wide plate with everyone placed as the
 * shot's state says, each from their reference drawing. Without a plate the first reference is the picture edited and the result is a
 * new frame around it (`reframe`), set where the place's card says. `entities` chooses whose references go in (else everyone present;
 * anyone in the World can be asked for) and `instruction` replaces the words of the state (Bit's or the user's own description of the
 * picture the story needs).
 */
export function frameInstruction(
  session: ScriptsSession, derived: DerivedShot, role: 'first' | 'last', options: { entities?: readonly string[] | null; instruction?: string | null; edit?: EditStyle } = {},
): { instruction: string; base: string | null; references: string[]; reframe: boolean; undrawn: string[] } {
  const edit = options.edit ?? 'instruction'
  const state = role === 'first' ? derived.states.start : derived.states.end
  const present = presentIn(session, state)
  const plate = derived.needs.find((need) => need.entity === derived.scene.place && need.view === 'wide' && need.state === 'drawn')
  const plateItem = plate?.drawing?.item ?? null

  // whose pictures go in: the ones asked for, else everyone present, one each: a character as its dressed look when it wears
  // something (its own drawing when it wears nothing), an object as its drawing; a worn garment never goes in on its own
  // a close still on one person shows that person alone (and what they hold): nobody else goes in as a picture or in the words
  const solo = options.entities?.length ? null : soloOf(session, derived, state)
  const wanted = (options.entities?.length ? options.entities : solo ? [solo, ...present.filter((id) => state[id]?.heldBy?.entity === solo)] : present).filter((id) => !isWorn(session, state, id))
  const shown: { item: string; entity: string }[] = []
  const undressed: string[] = []
  for (const id of wanted) {
    const entity = entityById(session, id)
    const dressed = entity?.kind === 'character' && state[id]?.present && !state[id]?.offscreen && (state[id]?.wearing ?? []).some((worn) => entityById(session, worn)?.kind === 'outfit')
    if (dressed) {
      const look = lookIn(derived.looks, id, role === 'first' ? 'start' : 'end')
      if (look?.item && !shown.some((one) => one.item === look.item)) shown.push({ item: look.item, entity: id })
      else if (!look?.item) undressed.push(id)
      continue
    }
    const need = referenceNeed(session, derived.shot, derived.scene, state, derived.needs, id)
    const any = entity?.appearances.flatMap((look) => look.drawings).find((drawing) => drawing.item && (drawing.view === 'front' || drawing.view === 'wide'))
    const item = (need?.state === 'drawn' ? need.drawing?.item : null) ?? any?.item ?? null
    if (item && item !== plateItem && !shown.some((one) => one.item === item)) shown.push({ item, entity: id })
  }
  // a last frame is drawn from the picture the shot carries on from or opens on: that keeps the camera, the room and the light
  // a first frame of a cut inside its scene is drawn from the end of the take before it: the room a moment earlier, never the plate again
  const cutEnd = role === 'first' && derived.cutFrom ? `${derived.cutFrom.take}#end` : null
  const carried = cutEnd ?? (role === 'last' ? (derived.continuation ? `${derived.continuation.take}#end` : derived.first?.item && !derived.first.problem ? keyOf(derived.first) : null) : null)
  const anchored = !!plateItem || !!carried
  // the pictures in the order the engine reads them: the base (the plate, else the first reference), then the references
  const pictures = shown.slice(0, anchored ? MAX_FRAME_REFERENCES : MAX_FRAME_REFERENCES + 1)
  const base = carried ?? plateItem ?? pictures[0]?.item ?? null
  const numberOf = (index: number) => (anchored ? index + 1 : index)
  const name = (index: number) => pictureName(edit, index)

  const storyStyle = sceneLook(session)
  const own = options.instruction?.trim()
  const place = entityById(session, derived.scene.place)
  const setting = cutEnd
    ? (edit === 'caption'
      ? `${name(0)} is the scene a moment earlier: this room, its furniture, its light and the time of day are exactly as there, seen now from a new camera position`
      : `${name(0)} is the scene a moment earlier: keep this room, its furniture, its light and the time of day exactly; show it from the new camera position`)
    : carried
    ? (edit === 'caption' ? `The camera, the room and the light are exactly as in ${name(0)}` : `Keep the camera, the room and the light exactly as ${name(0)} shows them`)
    : plateItem
    // the plate gives the place; a closer framing than the plate's wide view keeps the place and its light, not its camera
    ? (closer(derived.shot.camera.framing)
      ? (edit === 'caption'
        ? `The place is the one in ${name(0)}: the same walls, floor, furniture and light, seen with the camera closer than in ${name(0)}`
        : `The place is the one ${name(0)} shows: the same walls, floor, furniture and light. The camera stands closer than in ${name(0)}`)
      : (edit === 'caption' ? `The place is exactly the one in ${name(0)}, with its layout, camera angle and light kept` : `Keep the place, its camera angle and its light as ${name(0)} shows them`))
    : place ? `The scene is set in ${place.name}: ${lowerFirst(place.card.trim() || place.name)}` : ''
  const who = pictures.map(({ entity: id }, index) => {
    const entity = entityById(session, id)
    const picture = name(numberOf(index))
    // drawn from a picture they are already in (the end of the take before): the other pictures only show who they are
    if (entity?.kind === 'character' && carried && state[id]?.present && !state[id]?.offscreen) {
      const sex = sexOf(entity)
      const their = sex === 'woman' ? 'her' : sex === 'man' ? 'his' : 'their'
      return `${entity.name} is already in ${name(0)}; ${picture} shows ${their} face and clothes: the same one ${sex}, never a second`
    }
    if (entity?.kind === 'character') return edit === 'caption' ? `${entity.name} is the person in ${picture}, with the same face, body, skin and hair, shown once` : `${entity.name} is the person in ${picture}: keep them exactly as drawn there, once`
    if (entity?.kind === 'place') return `The place looks like ${picture}`
    return edit === 'caption' ? `${entity?.name ?? 'The object'} is the object in ${picture}, exactly as it looks there, shown once` : `${entity?.name ?? 'The object'} is the object in ${picture}: keep it exactly as drawn there, once`
  })
  // a shot told only in words: the picture is the moment its words open (or end) on, its people as those words place them
  const moment = own ? null : wordsMoment(session, derived.shot, role)
  const pictureOf = (id: string) => { const at = pictures.findIndex((one) => one.entity === id); return at < 0 ? null : name(numberOf(at)) }
  const people = pictures.filter((one) => entityById(session, one.entity)?.kind === 'character').map((one) => one.entity)
  // a person is dressed exactly as their look and no garment is named: the look carries the whole outfit
  const options2 = { framing: derived.shot.camera.framing, keep: keptClothes(derived.shot), dressedAs: (id: string) => people.includes(id) ? pictureOf(id) : null }
  // one sentence per person from the state: where (the zone and its description), how they stand, face and look, what they hold
  const placing = own ? [] : people.map((id) => {
    const said = momentSentences(session, state, moment, [id], options2).join(' ')
    const zone = state[id]?.where.zone ? place?.zones.find((one) => one.id === state[id]!.where.zone) : undefined
    const zoneWords = zone?.description.trim() ? ` (${zone.name}: ${lowerFirst(zone.description.trim().replace(/[.\s]+$/, ''))})` : ''
    const held = Object.values(state).filter((thing) => thing.present && thing.heldBy?.entity === id).flatMap((thing) => {
      const picture = pictureOf(thing.entity)
      return picture ? [`${nameOf(session, id)} holds ${mentionOf(session, thing.entity)} exactly as in ${picture}`] : []
    })
    return [said.replace(/\.$/, '') + zoneWords, ...held].filter(Boolean).map(sentence).join(' ')
  })
  // people at different spots are said to be apart, so the picture keeps them there instead of clustering them
  const zones = [...new Set(people.map((id) => state[id]?.where.zone).filter((zone): zone is string => !!zone))]
  const apart = !own && people.length > 1 && zones.length > 1 ? `${people.map((id) => nameOf(session, id)).join(' and ')} are several steps apart, each at their own place` : ''
  // things set down somewhere, said where they are
  const things = own || solo ? [] : stateSentences(session, state, present.filter((id) => entityById(session, id)?.kind === 'object' && !state[id]?.heldBy), [], options2)
  const momentWords = moment ? [`The picture is the moment the shot ${role === 'first' ? 'opens' : 'ends'} on: ${moment.text}`] : []
  const camera = stillCamera(session, derived.shot.camera, state, people)
  const environment = environmentWords(derived.scene, nameOf(session, derived.scene.place))
  // exactly the people the picture holds, so nobody is invented (a third person seen from behind in the foreground)
  const count = people.length ? `Exactly ${people.length === 1 ? 'this one person' : `these ${people.length} people`} and nobody else${solo ? ': nobody else is in the frame' : ''}` : 'Nobody is in the picture'
  // the words that wake the shot's picture LoRAs open the caption
  const triggers = triggerWords(derived.loras.picture)
  const lines = [
    ...triggers.length ? [triggers.join(', ')] : [], storyStyle || (edit === 'caption' ? 'Film still' : ''), setting, environment, ...who,
    ...own ? [own] : [...placing, apart, ...things, ...momentWords, camera, count],
    edit === 'caption' ? 'Everyone and everything keeps exactly the look of their picture, and nothing else is added' : '',
  ]
  // a person the picture shows with no drawing at all (or not yet in what they wear) would be made up by the engine
  const undrawn = wanted.filter((id) => entityById(session, id)?.kind === 'character' && (undressed.includes(id) || !shown.some((one) => one.entity === id)))
  if (base) lines.push(keepStyle(edit))
  return { instruction: lines.filter(Boolean).map(sentence).join(' '), base, references: (anchored ? pictures : pictures.slice(1)).map((one) => one.item), reframe: !anchored && !!base, undrawn }
}

/**
 * The one person a close still shows: a close or extreme-close shot whose camera's subject is a character present and seen in that
 * state. Null for any other framing (everyone present is in the picture).
 */
function soloOf(session: ScriptsSession, derived: Pick<DerivedShot, 'shot'>, state: StateSnapshot): string | null {
  const subject = derived.shot.camera.subject
  if (!isClose(derived.shot.camera.framing) || !subject || entityById(session, subject)?.kind !== 'character') return null
  return state[subject]?.present && !state[subject]?.offscreen ? subject : null
}

/**
 * The people a composed still of a shot can show: a close still on one person holds exactly that one (fewer is only noted); any other
 * still everyone its state has on screen, as a take's framing would.
 */
export function frameExpectation(session: ScriptsSession, derived: Pick<DerivedShot, 'shot' | 'states'>, role: 'first' | 'last'): PeopleExpectation {
  const state = role === 'first' ? derived.states.start : derived.states.end
  if (soloOf(session, derived, state)) return { min: 1, max: 1, partial: true }
  return expectationsOf(session, state, state, derived.shot.camera.framing)
}

/**
 * A still's camera as words: the framing and height, and the angle in what it shows; an over-the-shoulder angle says who is near the
 * camera with their back to it and who faces it, by name (a bare "over the shoulder" made the engine invent someone in the foreground).
 */
function stillCamera(session: ScriptsSession, camera: Camera, state: StateSnapshot, people: readonly string[]): string {
  const plain = `${FRAMING_WORDS[camera.framing]} ${HEIGHT_WORDS[camera.height]}`
  // what fills a closer frame, so the picture is drawn at the shot's framing, not the plate's
  const fills = FILLS[camera.framing]
  if (camera.angle !== 'over-shoulder') return fills ? `${cameraWords(session, camera, { still: true }).replace(/\.$/, '')}: ${fills}.` : cameraWords(session, camera, { still: true })
  const facing = camera.subject && people.includes(camera.subject) ? camera.subject : null
  const near = facing ? people.find((id) => id !== facing && !state[id]?.offscreen) : null
  if (!facing || !near) return `${plain}.`
  return `${plain}, over ${nameOf(session, near)}'s shoulder: ${nameOf(session, near)} is near the camera with their back to it, and ${nameOf(session, facing)} faces the camera.`
}

/** A framing closer than a place's wide view. */
const closer = (framing: Framing) => framing === 'medium' || framing === 'close' || framing === 'extreme-close'
/** What fills a closer still's frame. */
const FILLS: Partial<Record<Framing, string>> = { medium: 'the people fill the frame from the waist up', close: 'head and shoulders fill the frame', 'extreme-close': 'a face fills the frame' }

const mentionOf = (session: ScriptsSession, id: string) => { const named = nameOf(session, id); return /^(the|a|an)\b/i.test(named) || /['’]s\b/.test(named) ? named : `the ${lowerFirst(named)}` }

// ---- The H3 spec --------------------------------------------------------------------------------------------------------

/** A media key for an input: its item id, with `#end` (or the side's name) for a take's side picture. */
const keyOf = (one: DerivedInput | null): string | null => (one?.item ? (one.side ? `${one.item}#${one.side.replace(/\..*$/, '')}` : one.item) : null)

type SpecParts = Pick<DerivedShot, 'shot' | 'first' | 'continuation' | 'last' | 'references' | 'voices' | 'blocking' | 'words'>

const subjectOf = (session: ScriptsSession, id: string | null) => { const entity = entityById(session, id); return entity ? subjectNotes(entity) : '' }

/** The spec from a shot's parts: its references named by their entity (the words' `{{Name}}`), voice clips bound to their speaker ids. */
function specFrom(session: ScriptsSession, parts: SpecParts): Omit<H3Spec, 'sampling' | 'seed'> {
  const { shot } = parts
  const model = effectiveModel(shot, parts.first, parts.continuation)
  const references = model === 'references'
  const pictures: H3ReferencePicture[] = references
    ? parts.references.flatMap((one) => (one.item ? [{
      key: one.item, name: entityById(session, one.entity)?.name ?? one.label, notes: subjectOf(session, one.entity),
      retention: entityById(session, one.entity)?.kind === 'place' ? 'partially_preserved' as const : 'fully_preserved' as const,
    }] : []))
    : []
  const speakers = speakerIds(session, shot)
  const audios: H3ReferenceAudio[] = references
    ? parts.voices.flatMap((one) => (one.item && one.entity ? [{
      key: one.item, use: 'voice' as const, speaker: speakers.get(one.entity) ?? null, notes: entityById(session, one.entity)?.name ?? '', retention: 'reference' as const,
    }] : []))
    : []
  return {
    task: model,
    frames: framesForSeconds(shot.seconds),
    width: session.settings.canvas.width,
    height: session.settings.canvas.height,
    first: parts.continuation ? null : keyOf(parts.first),
    last: keyOf(parts.last),
    pins: [],
    audioPins: [],
    pictures,
    videos: [],
    audios,
    continueFrom: parts.continuation ? { key: parts.continuation.take, frames: parts.continuation.frames, sound: true } : null,
    control: null,
    blocking: parts.blocking,
    layout: null,
    words: parts.words,
  }
}

/** The H3 spec of a shot without its sampling and seed (the preset and the take supply them). */
export const specOf = (derived: DerivedShot, session: ScriptsSession): Omit<H3Spec, 'sampling' | 'seed'> => specFrom(session, derived)

// ---- Status -------------------------------------------------------------------------------------------------------------

/** Where a shot stands: blocked by problems or drawings it still needs, ready, rendering, with a chosen take, or with one made for older words. */
export function shotStatus(derived: DerivedShot, items: readonly ScriptsItem[], running: (itemId: string) => boolean): 'blocked' | 'ready' | 'rendering' | 'chosen' | 'stale' {
  const takes = items.filter((item) => item.kind === 'take' && item.for.shot === derived.shot.id)
  if (takes.some((take) => take.state === 'queued' || take.state === 'running' || running(take.id))) return 'rendering'
  const chosen = takes.find((take) => take.id === derived.shot.chosenTake && take.state === 'ready')
  if (chosen) return isStale(chosen, derived) ? 'stale' : 'chosen'
  return derived.problems.some((problem) => problem.level === 'error') ? 'blocked' : 'ready'
}
