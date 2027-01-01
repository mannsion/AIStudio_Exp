import type { Entity, EntityState, Framing, HandSide, ScriptsSession, ShotEvent, StateSnapshot } from '../contracts/types'
import { garmentsNamed, shownGarments } from './clothes'
import { propWords, wetnessOf, wetnessWords } from './conditions'
import { defaultState } from './defaults'

/**
 * The rules engine: applies a shot's events to a start state one by one, so the end state is a result of the events and
 * never typed twice, and reports what the physical world forbids (a third thing in two hands, a seated person walking, someone who is
 * not there). Pure: no clock, no ids, no storage. An event that breaks a rule is reported and not applied, so one mistake does not
 * invent a second one downstream; `other` is the exception, it applies its changes and then checks the result.
 */

/**
 * `code` names a kind of problem the drive acts on: `pacing`, a shot that does not play in real time (rushed, slow, short or said
 * slow); `call` is the call that fixes it as the model writes it, when one call does (the drive offers it).
 */
export type RuleProblem = { level: 'error' | 'warning'; scene: string | null; shot: string | null; entity: string | null; event: string | null; message: string; fix: string; code?: 'pacing' | 'bare' | 'repeat' | 'clothes' | 'plausibility' | 'conditions'; call?: string }
export type ShotStates = { start: StateSnapshot; end: StateSnapshot; problems: RuleProblem[] }

type Action = Extract<ShotEvent, { kind: 'action' }>
type Place = { scene: string; shot: string }

// ---- names -------------------------------------------------------------------------------------------------------

function entityOf(session: ScriptsSession, id: string | null): Entity | null {
  return id ? session.entities.find((entity) => entity.id === id) ?? null : null
}

function zoneOf(session: ScriptsSession, id: string | null) {
  if (!id) return null
  for (const entity of session.entities) {
    const zone = entity.zones.find((candidate) => candidate.id === id)
    if (zone) return zone
  }
  return null
}

/** A zone's name that is itself a place word ("Outside the roller door", "Behind the counter"): said as it is, never after "at". */
const PLACE_WORD = /^(outside|inside|by|near|under|behind|beside|next to|in front of|at|on|in|beneath|below|above|over|across)\b/i

/** Where someone or something is at a zone: "at the counter", or a zone named as a place word as it is ("outside the roller door"). */
function atZone(session: ScriptsSession, id: string): string {
  const name = nameOf(session, id).trim()
  return PLACE_WORD.test(name) ? name.charAt(0).toLowerCase() + name.slice(1) : `at ${mention(session, id)}`
}

/** Where someone goes: "to the counter", or a zone named as a place word as it is ("outside the roller door"). */
function toZone(session: ScriptsSession, id: string | null, to: string): string {
  const name = id && zoneOf(session, id) ? nameOf(session, id).trim() : ''
  return name && PLACE_WORD.test(name) ? name.charAt(0).toLowerCase() + name.slice(1) : `to ${to}`
}

/** The name of an entity or a zone; anything else (a body part, "down", "the door") is the words as written. */
export function nameOf(session: ScriptsSession, id: string | null): string {
  if (!id) return ''
  return entityOf(session, id)?.name ?? zoneOf(session, id)?.name ?? id
}

/**
 * "the cup", "the booth by the window", "June", "Joe's Diner": a name as a sentence mentions it. A character is its name; an object,
 * a place or a zone is a common noun with "the" ("Counter" reads "the counter"), unless its name starts with its own article or
 * possessive, or is a proper name (a possessive or a second capital in its first word: "Joe's Diner", "NASA").
 */
function mention(session: ScriptsSession, id: string | null): string {
  if (!id) return ''
  const entity = entityOf(session, id)
  if (entity?.kind === 'character') return entity.name
  const name = nameOf(session, id).trim()
  if (/^(the|a|an|his|her|their|my|your|its|this|that)\b/i.test(name)) return name.charAt(0).toLowerCase() + name.slice(1)
  const first = name.split(/\s+/)[0] ?? ''
  if (/^\d/.test(name) || /['’]s$/i.test(first) || /\p{Lu}.*\p{Lu}/u.test(first)) return name
  return `the ${name.charAt(0).toLowerCase()}${name.slice(1)}`
}

const upper = (text: string) => text.charAt(0).toUpperCase() + text.slice(1)
const handName = (hand: HandSide) => `the ${hand} hand`

// ---- helpers for state ---------------------------------------------------------------------------------------------

const cloneState = (state: StateSnapshot): StateSnapshot => structuredClone(state)

function equal(a: unknown, b: unknown): boolean {
  if (a === b) return true
  if (typeof a !== 'object' || typeof b !== 'object' || !a || !b) return false
  const left = a as Record<string, unknown>
  const right = b as Record<string, unknown>
  const keys = new Set([...Object.keys(left), ...Object.keys(right)])
  for (const key of keys) if (!equal(left[key], right[key])) return false
  return true
}

/** Entity ids whose state differs between two snapshots (one that is in only one of them counts as changed). */
export function changedEntities(start: StateSnapshot, end: StateSnapshot): string[] {
  const ids = new Set([...Object.keys(start), ...Object.keys(end)])
  return [...ids].filter((id) => !equal(start[id], end[id]))
}

const isPresent = (state: StateSnapshot, id: string) => state[id]?.present === true

/** The hands that hold something: the target ids by side. */
function holdings(person: EntityState): { side: HandSide; target: string }[] {
  const held: { side: HandSide; target: string }[] = []
  for (const side of ['right', 'left'] as const) {
    const hand = person.hands[side]
    if (hand.action === 'holding' && hand.target) held.push({ side, target: hand.target })
  }
  return held
}

const freeHand = () => ({ action: 'free' as const, target: null })

/** Everything a person holds follows them: it is in their zone. */
function carry(state: StateSnapshot, holderId: string) {
  const holder = state[holderId]
  if (!holder) return
  for (const target of [...holdings(holder).map((held) => held.target), ...holder.wearing ?? []]) {
    const thing = state[target]
    if (thing) thing.where = { zone: holder.where.zone, on: null }
  }
}

/** Who wears an outfit in a state, or null. */
export function wearerOf(state: StateSnapshot, outfitId: string): EntityState | null {
  return Object.values(state).find((person) => person.present && person.wearing?.includes(outfitId)) ?? null
}

// ---- applying one event --------------------------------------------------------------------------------------------

const ENTITY_OBJECT: ReadonlySet<string> = new Set(['pick-up', 'hand-to', 'open', 'close'])
const PLACE_TARGET: ReadonlySet<string> = new Set(['enter', 'walk-to', 'run-to'])
const FACE_WORDS: ReadonlySet<string> = new Set(['camera', 'away', 'left', 'right', 'up', 'down'])

type Context = {
  session: ScriptsSession
  at: Place
  event: Action
  problems: RuleProblem[]
  next: StateSnapshot
  subject: string
}

function report(context: Context, level: RuleProblem['level'], message: string, fix: string, entity: string | null = context.subject) {
  context.problems.push({ level, scene: context.at.scene, shot: context.at.shot, entity, event: context.event.id, message, fix })
}
const fail = (context: Context, message: string, fix: string, entity?: string | null) => report(context, 'error', message, fix, entity)
const hasError = (problems: readonly RuleProblem[]) => problems.some((problem) => problem.level === 'error')

/**
 * The hands an event uses. `both` needs both free of a held thing; a named hand must not hold anything; with no hand the right one
 * is preferred, then the left; none free is an error. Touching and resting hands count as free (they can let go to pick up).
 */
function chooseHands(context: Context, hand: Action['hand'], doing: string): HandSide[] | null {
  const person = context.next[context.subject]
  const who = nameOf(context.session, context.subject)
  const busy = (side: HandSide) => person.hands[side].action === 'holding'
  const describe = (side: HandSide) => `${handName(side)} already holds ${mention(context.session, person.hands[side].target)}`
  if (hand === 'both') {
    const blocked = (['right', 'left'] as const).filter(busy)
    if (blocked.length === 0) return ['right', 'left']
    fail(context, `${who} cannot ${doing} with both hands: ${describe(blocked[0])}.`, 'Let go or set that down first, or use only the free hand.')
    return null
  }
  if (hand) {
    if (!busy(hand)) return [hand]
    fail(context, `${who} cannot ${doing} with ${handName(hand)}: it already holds ${mention(context.session, person.hands[hand].target)}.`,
      'Let go or set that down first, or use the other hand.')
    return null
  }
  const side = (['right', 'left'] as const).find((candidate) => !busy(candidate))
  if (side) return [side]
  fail(context, `${who} cannot ${doing}: both hands are full (${mention(context.session, person.hands.right.target)} and ${mention(context.session, person.hands.left.target)}).`,
    'Let go or set one thing down first.')
  return null
}

/** Frees the hands of `holder` that hold `thing`. */
function releaseHands(holder: EntityState, thing: string) {
  for (const side of ['right', 'left'] as const) if (holder.hands[side].action === 'holding' && holder.hands[side].target === thing) holder.hands[side] = freeHand()
}

function pickUp(context: Context, object: Entity) {
  const { session, next, subject } = context
  const person = next[subject]
  const thing = next[object.id]
  if (object.kind !== 'object') return fail(context, `${nameOf(session, subject)} cannot pick up ${mention(session, object.id)}: it is not an object.`, 'Pick up an object from the World.')
  if (thing.heldBy) {
    const holder = thing.heldBy.entity === subject ? 'already holds it' : `is held by ${nameOf(session, thing.heldBy.entity)}`
    return fail(context, `${upper(mention(session, object.id))} ${holder}.`, thing.heldBy.entity === subject ? 'Remove this pick up.' : 'Have them hand it over or set it down first.', object.id)
  }
  const sides = chooseHands(context, context.event.hand, `pick up ${mention(session, object.id)}`)
  if (!sides) return
  for (const side of sides) person.hands[side] = { action: 'holding', target: object.id }
  thing.heldBy = { entity: subject, hand: sides[0] }
  thing.where = { zone: person.where.zone, on: null }
}

/** The thing a person holds that an event is about: the object it names, else the one in the hand it names, else the only one held. */
function heldThing(context: Context, verb: string): string | null {
  const { session, event, next, subject } = context
  const person = next[subject]
  const held = holdings(person)
  if (event.object) {
    if (held.some((hand) => hand.target === event.object)) return event.object
    fail(context, `${nameOf(session, subject)} is not holding ${mention(session, event.object)}.`, `Pick it up before you ${verb} it.`)
    return null
  }
  const chosen = event.hand && event.hand !== 'both' ? held.filter((hand) => hand.side === event.hand) : held
  const targets = [...new Set(chosen.map((hand) => hand.target))]
  if (targets.length === 1) return targets[0]
  fail(context, targets.length === 0 ? `${nameOf(session, subject)} is not holding anything to ${verb}.` : `${nameOf(session, subject)} holds two things: say which to ${verb}.`,
    targets.length === 0 ? 'Pick something up first.' : 'Name the object or the hand.')
  return null
}

function setDown(context: Context) {
  const { session, event, next, subject } = context
  const id = heldThing(context, 'set down')
  if (!id) return
  const person = next[subject]
  const thing = next[id]
  releaseHands(person, id)
  thing.heldBy = null
  const surface = entityOf(session, event.to)
  if (surface) thing.where = { zone: next[surface.id]?.where.zone ?? person.where.zone, on: surface.id }
  else thing.where = { zone: zoneOf(session, event.to)?.id ?? person.where.zone, on: null }
}

function handTo(context: Context, object: Entity) {
  const { session, event, next, subject } = context
  const receiverId = event.to
  const receiver = entityOf(session, receiverId)
  if (!receiver || receiver.kind !== 'character') return fail(context, `${nameOf(session, subject)} must hand ${mention(session, object.id)} to a person.`, 'Name a character in "to".')
  if (receiver.id === subject) return fail(context, `${nameOf(session, subject)} cannot hand something to themself.`, 'Use pick up or set down instead.')
  const giver = next[subject]
  if (!holdings(giver).some((hand) => hand.target === object.id)) {
    return fail(context, `${nameOf(session, subject)} is not holding ${mention(session, object.id)}.`, 'Pick it up before handing it over.')
  }
  const taker = next[receiver.id]
  const both = holdings(giver).filter((hand) => hand.target === object.id).length === 2
  const free = (['right', 'left'] as const).filter((side) => taker.hands[side].action !== 'holding')
  if (free.length < (both ? 2 : 1)) {
    return fail(context, `${receiver.name} has no free hand to take ${mention(session, object.id)}.`, `Have ${receiver.name} set something down or let go first.`, receiver.id)
  }
  releaseHands(giver, object.id)
  const sides = both ? free : [free[0]]
  for (const side of sides) taker.hands[side] = { action: 'holding', target: object.id }
  next[object.id].heldBy = { entity: receiver.id, hand: sides[0] }
  next[object.id].where = { zone: taker.where.zone, on: null }
}

/** Touching or resting a hand on something: the hand is chosen like a pick up's, but it only needs to be free of a held thing. */
function touch(context: Context, action: 'touching' | 'resting') {
  const { event, next, subject } = context
  if (!event.object) return fail(context, `${nameOf(context.session, subject)} must touch something.`, 'Name what is touched in "object".')
  const sides = chooseHands(context, event.hand, `${action === 'touching' ? 'touch' : 'rest on'} ${mention(context.session, event.object)}`)
  if (!sides) return
  for (const side of sides) next[subject].hands[side] = { action, target: event.object }
}

function letGo(context: Context) {
  const { session, event, next, subject } = context
  const person = next[subject]
  let released = false
  for (const side of ['right', 'left'] as const) {
    const hand = person.hands[side]
    if (hand.action === 'free') continue
    if (event.hand && event.hand !== 'both' && event.hand !== side) continue
    if (event.object && hand.target !== event.object) continue
    if (hand.action === 'holding' && hand.target && next[hand.target]) {
      next[hand.target].heldBy = null
      next[hand.target].where = { zone: person.where.zone, on: null }
    }
    person.hands[side] = freeHand()
    released = true
  }
  if (!released) report(context, 'warning', `${nameOf(session, subject)} has nothing in the hand to let go of.`, 'Remove this event or name the right object.')
}

function posture(context: Context, value: EntityState['posture']) {
  const { session, event, next, subject } = context
  const person = next[subject]
  person.posture = value
  const spot = entityOf(session, event.object) ?? entityOf(session, event.to)
  if (value === 'sitting' || value === 'lying') {
    person.where = { zone: spot ? next[spot.id]?.where.zone ?? person.where.zone : zoneOf(session, event.to)?.id ?? person.where.zone, on: spot?.id ?? null }
  } else if (value === 'standing') {
    person.where = { zone: person.where.zone, on: null }
  } else if (spot || zoneOf(session, event.to)) {
    person.where = { zone: spot ? next[spot.id]?.where.zone ?? person.where.zone : zoneOf(session, event.to)?.id ?? person.where.zone, on: null }
  }
  carry(next, subject)
}

function travel(context: Context, verb: 'walk-to' | 'run-to') {
  const { session, event, next, subject } = context
  const person = next[subject]
  if (person.posture === 'sitting' || person.posture === 'lying' || person.posture === 'kneeling') {
    return fail(context, `${nameOf(session, subject)} is ${person.posture} and cannot ${verb === 'walk-to' ? 'walk' : 'run'}.`, `Add a stand event for ${nameOf(session, subject)} first.`)
  }
  const target = entityOf(session, event.to)
  person.where = { zone: target ? next[target.id]?.where.zone ?? person.where.zone : event.to, on: null }
  person.posture = 'standing'
  carry(next, subject)
}

function leave(context: Context) {
  const { next, subject } = context
  const person = next[subject]
  // what they hold goes with them
  for (const { target } of holdings(person)) {
    if (!next[target]) continue
    next[target].present = false
    next[target].heldBy = null
    next[target].where = { zone: null, on: null }
  }
  next[subject] = { ...person, present: false, where: { zone: null, on: null }, hands: { left: freeHand(), right: freeHand() } }
}

function enter(context: Context) {
  const { session, event, next, subject } = context
  const entity = entityOf(session, subject)
  if (!entity) return
  if (next[subject]?.present) report(context, 'warning', `${entity.name} is already in the scene.`, 'Remove this enter event.')
  const target = entityOf(session, event.to)
  const zone = target ? next[target.id]?.where.zone ?? null : event.to
  next[subject] = { ...(next[subject] ?? defaultState(entity)), present: true, where: { zone, on: null } }
}

function turnTo(context: Context) {
  const { session, event, next, subject } = context
  const target = event.object ?? event.to
  if (!target) return fail(context, `${nameOf(session, subject)} must turn to something.`, 'Name an entity, or camera, away, left or right.')
  if (FACE_WORDS.has(target)) next[subject].facing = target as 'camera' | 'away' | 'left' | 'right' | 'up' | 'down'
  else next[subject].facing = { toward: target }
}

/** The appearance id a put on or take off names, from the subject's own appearances (an id or a label). */
function appearanceNamed(context: Context): string | null {
  const { session, event, subject } = context
  const entity = entityOf(session, subject)
  const wanted = event.object ?? event.to
  if (!entity || !wanted) return null
  return entity.appearances.find((appearance) => appearance.id === wanted)?.id
    ?? entity.appearances.find((appearance) => appearance.label.toLowerCase() === wanted.toLowerCase())?.id ?? null
}

function dress(context: Context, verb: 'put-on' | 'take-off') {
  const { session, event, next, subject } = context
  const wanted = event.object ?? event.to
  const outfit = entityOf(session, wanted)
  if (outfit?.kind === 'outfit') return wear(context, outfit, verb)
  const found = appearanceNamed(context)
  if (verb === 'put-on') {
    if (!wanted) return fail(context, `${nameOf(session, subject)} must put something on.`, 'Name one of their appearances in "object".')
    if (!found) return fail(context, `${nameOf(session, subject)} has no appearance "${nameOf(session, wanted)}".`, 'Add the appearance to the character in the World first.')
    next[subject].appearance = found
    return
  }
  if (wanted && !found) return fail(context, `${nameOf(session, subject)} has no appearance "${nameOf(session, wanted)}".`, 'Name one of their appearances.')
  if (found && next[subject].appearance && next[subject].appearance !== found) {
    report(context, 'warning', `${nameOf(session, subject)} is not wearing ${nameOf(session, found)}.`, 'Check which appearance is in force.')
  }
  next[subject].appearance = null
}

/**
 * Puts an outfit on or takes it off: who wears it is in the wearer's `wearing`; a taken-off outfit stays where they are. Someone can
 * dress or undress another: a take-off takes it off whoever has it on, and a put-on puts it on the person in `to` (else the subject).
 */
function wear(context: Context, outfit: Entity, verb: 'put-on' | 'take-off') {
  const { session, next, subject, event } = context
  const onto = verb === 'put-on' && event.to && next[event.to] && entityOf(session, event.to)?.kind === 'character' ? event.to : subject
  const wearer = verb === 'take-off' ? Object.values(next).find((one) => one.present && one.wearing?.includes(outfit.id))?.entity ?? subject : onto
  const person = next[wearer]
  if (!person) return fail(context, `${nameOf(session, wearer)} is not in the scene.`, 'Put them in the scene first.', outfit.id)
  const wearing = person.wearing ?? []
  const other = Object.values(next).find((one) => one.entity !== wearer && one.wearing?.includes(outfit.id))
  if (verb === 'put-on') {
    if (other) return fail(context, `${nameOf(session, other.entity)} is wearing ${mention(session, outfit.id)}.`, `Have ${nameOf(session, other.entity)} take it off first.`, outfit.id)
    if (wearing.includes(outfit.id)) return report(context, 'warning', `${nameOf(session, wearer)} is already wearing ${mention(session, outfit.id)}.`, 'Remove this put on.')
    person.wearing = [...wearing, outfit.id]
    // a held outfit leaves the hand that held it
    for (const holder of new Set([subject, wearer])) {
      const hands = next[holder]?.hands
      if (hands) for (const side of ['left', 'right'] as const) if (hands[side].target === outfit.id) hands[side] = { action: 'free', target: null }
    }
    next[outfit.id] = { ...(next[outfit.id] ?? defaultState(outfit)), present: true, heldBy: null, where: { zone: person.where.zone, on: null } }
    return
  }
  // nobody has it on: it is off already, which the story may simply say again
  if (!wearing.includes(outfit.id)) return report(context, 'warning', `Nobody is wearing ${mention(session, outfit.id)} here: it is off already.`, 'Remove this take off, or put it on someone earlier.')
  person.wearing = wearing.filter((id) => id !== outfit.id)
  next[outfit.id] = { ...(next[outfit.id] ?? defaultState(outfit)), present: true, heldBy: null, where: { zone: person.where.zone, on: null } }
  // taken off and kept: in the hand the event names, or one its words say keeps it, else a free hand; no free hand leaves it where they are
  const holder = next[subject]
  if (!holder || !(event.hand || KEEPS_HOLD.test(event.text))) return
  const free = (['right', 'left'] as const).filter((side) => holder.hands[side].action === 'free')
  const named = event.hand === 'left' || event.hand === 'right' ? event.hand : null
  const side = named && holder.hands[named].action === 'free' ? named : free[0]
  if (!side) return
  holder.hands[side] = { action: 'holding', target: outfit.id }
  next[outfit.id] = { ...next[outfit.id]!, heldBy: { entity: subject, hand: side }, where: { zone: holder.where.zone, on: null } }
}

/** Words that say a thing taken off stays with the person who took it off. */
const KEEPS_HOLD = /\b(holds? it|holding it|in (?:his|her|their|one) hands?|carr(?:y|ies|ying) it|under (?:his|her|their) arm|keeps? hold of it|keeps? it in (?:his|her|their) hand|tucks? it under)\b/i

/** Opens or closes an object by switching to its appearance whose label says so, when it has one. */
function openClose(context: Context, object: Entity, verb: 'open' | 'close') {
  const pattern = verb === 'open' ? /\bopen/i : /\b(closed|shut|close)/i
  const appearance = object.appearances.find((candidate) => pattern.test(candidate.label))
  if (appearance) context.next[object.id].appearance = appearance.id
  // the physical state follows too: an umbrella, a door or a lid is open or closed, whatever its look is called
  context.next[object.id].prop = { ...context.next[object.id].prop, open: verb === 'open' }
}

/** The rules every state must keep, checked on what `other` produced. */
function checkConsistency(context: Context) {
  const { session, next } = context
  for (const id of Object.keys(next)) {
    const state = next[id]
    if (!state.present) continue
    const name = nameOf(session, id)
    for (const { side, target } of holdings(state)) {
      const thing = next[target]
      if (!thing || !thing.present) fail(context, `${name} holds ${mention(session, target)} in ${handName(side)} but it is not in the scene.`, 'Bring it into the scene or free the hand.', id)
      else if (thing.heldBy?.entity !== id) fail(context, `${name} holds ${mention(session, target)} in ${handName(side)} but it is ${thing.heldBy ? `held by ${nameOf(session, thing.heldBy.entity)}` : 'not marked as held'}.`, 'Set "held by" to match the hand.', id)
    }
    if (state.heldBy) {
      const holder = next[state.heldBy.entity]
      if (!holder?.present || holder.hands[state.heldBy.hand].target !== id || holder.hands[state.heldBy.hand].action !== 'holding') {
        fail(context, `${upper(mention(session, id))} is held by ${nameOf(session, state.heldBy.entity)} but is not in their ${state.heldBy.hand} hand.`, 'Put it in that hand or clear "held by".', id)
      }
    }
    if (state.present && state.where.on && !isPresent(next, state.where.on)) fail(context, `${name} is on ${mention(session, state.where.on)}, which is not in the scene.`, 'Bring it into the scene.', id)
  }
}

function other(context: Context) {
  const { event, next, subject } = context
  const changes = event.changes
  // an action told in words that moves nothing the script tracks (she wipes her hands, he laughs) is the story's own: nothing to apply
  if (!changes) return event.text.trim() ? undefined : report(context, 'warning', 'This event says nothing and changes nothing.', 'Write what happens or remove it.')
  const person = next[subject]
  if (changes.present !== undefined) person.present = changes.present
  if (changes.where) person.where = { ...person.where, ...changes.where }
  if (changes.posture) person.posture = changes.posture
  if (changes.facing !== undefined) person.facing = changes.facing
  if (changes.hands) person.hands = { left: changes.hands.left ?? person.hands.left, right: changes.hands.right ?? person.hands.right }
  if (changes.gaze !== undefined) person.gaze = changes.gaze
  if (changes.expression !== undefined) person.expression = changes.expression
  if (changes.appearance !== undefined) person.appearance = changes.appearance
  if (changes.heldBy !== undefined) person.heldBy = changes.heldBy
  if (changes.wearing !== undefined) person.wearing = changes.wearing
  if (changes.wetness !== undefined) person.wetness = changes.wetness
  if (changes.prop !== undefined) person.prop = { ...person.prop, ...changes.prop }
  if (changes.offscreen !== undefined) person.offscreen = changes.offscreen
  checkConsistency(context)
}

/** Does every entity this action names exist in the World and in the scene? Stops the event when not. */
function checkNames(context: Context): boolean {
  const { session, event, next } = context
  const named: { id: string; why: string }[] = []
  if (!entityOf(session, event.subject)) {
    fail(context, `The subject "${nameOf(session, event.subject)}" is not in the World.`, 'Add it to the World or choose someone who is.', null)
    return false
  }
  if (event.verb !== 'enter') named.push({ id: event.subject, why: 'the subject' })
  const verb = event.verb
  for (const [id, role] of [[event.object, 'object'], [event.to, 'to']] as const) {
    if (!id) continue
    const entity = entityOf(session, id)
    // an outfit put on or taken off comes with the person (from a wardrobe, a bag, off screen): it need not be in the scene first
    if (entity && !(entity.kind === 'outfit' && (verb === 'put-on' || verb === 'take-off'))) named.push({ id, why: role })
    // anything else is words as written ("the window", "the sink"): allowed
  }
  if (verb === 'pick-up' && !event.object) fail(context, `${nameOf(session, event.subject)} must pick something up.`, 'Name the object.')
  if ((verb === 'hand-to' || verb === 'open' || verb === 'close') && !event.object) fail(context, `${nameOf(session, event.subject)} must ${verb.replace('-to', '')} something.`, 'Name the object.')
  if (PLACE_TARGET.has(verb) && !event.to && verb !== 'enter') fail(context, `Where does ${nameOf(session, event.subject)} go?`, 'Name a zone in "to".')
  for (const { id, why } of named) {
    if (isPresent(next, id)) continue
    const entity = entityOf(session, id)
    // the scene's place, and a thing of the World an action uses (the wrench on the bench, the cup on the counter), are in the scene
    // from then on, where the one using it is; only a person must be listed in the scene or enter it
    if (entity?.kind === 'place') continue
    if (entity && entity.kind !== 'character') {
      next[id] = { ...defaultState(entity), present: true, where: { zone: next[event.subject]?.where.zone ?? null, on: null } }
      continue
    }
    fail(context, `${nameOf(session, id)} (${why}) is not in the scene.`, `Add ${nameOf(session, id)} to the scene's present list or add an enter event.`, id)
  }
  return !hasError(context.problems)
}

/**
 * Applies one event to a state and returns the new state with the problems found. The input state is never changed; an event with an
 * error returns the state as it was (except `other`, whose result is kept so the table shows what the changes made).
 */
export function applyEvent(
  session: ScriptsSession,
  state: StateSnapshot,
  event: ShotEvent,
  at: { scene: string; shot: string },
): { state: StateSnapshot; problems: RuleProblem[] } {
  const problems: RuleProblem[] = []
  if (event.kind === 'line') {
    const speaker = entityOf(session, event.speaker)
    const base = { scene: at.scene, shot: at.shot, entity: event.speaker, event: event.id }
    if (!speaker) problems.push({ ...base, level: 'error', message: `The speaker "${nameOf(session, event.speaker)}" is not in the World.`, fix: 'Add the character to the World or choose a speaker who is.' })
    else if (speaker.kind !== 'character') problems.push({ ...base, level: 'error', message: `${speaker.name} is not a character and cannot speak.`, fix: 'Choose a character as the speaker.' })
    else if (!isPresent(state, speaker.id)) problems.push({ ...base, level: 'error', message: `${speaker.name} speaks but is not in the scene.`, fix: `Add ${speaker.name} to the scene or add an enter event first.` })
    return { state, problems }
  }
  const context: Context = { session, at, event, problems, next: cloneState(state), subject: event.subject }
  if (!checkNames(context)) return { state, problems }

  const object = entityOf(session, event.object)
  try {
    applyAction(context, object)
  } catch (error) {
    // a rule that breaks on an event it did not expect is that event's problem, never the page's: the script stays readable
    fail(context, `The rules could not follow this event (${error instanceof Error ? error.message : String(error)}).`, 'Rewrite the event with a verb and the names of the World, or as "other" with its words.')
  }
  if (event.verb !== 'other' && hasError(problems)) return { state, problems }
  endAtZone(context)
  return { state: context.next, problems }
}

/** Verbs whose target is where a look, a turn or an expression goes, never a place anyone moves to. */
const NOT_A_MOVE: ReadonlySet<string> = new Set(['look-at', 'turn-to', 'express', 'hand-to', 'leave'])

/**
 * Whatever the verb, an action whose target is a zone ends there: its object, when it has one nobody holds or wears afterwards (a
 * coat hung on the hooks), is at that zone with its subject beside it; else its subject is (she walks in to the counter). So the
 * states follow the story even when the action is told in words.
 */
function endAtZone(context: Context) {
  const { session, event, next, subject } = context
  if (event.kind !== 'action' || NOT_A_MOVE.has(event.verb) || !event.to || !zoneOf(session, event.to)) return
  const zone = event.to
  const thing = event.object ? next[event.object] : undefined
  const placed = !!thing && thing.present && !thing.heldBy && !wearerOf(next, thing.entity)
  if (placed) thing.where = { zone, on: null }
  const person = next[subject]
  if (!person?.present) return
  person.where = { zone, on: person.where.zone === zone ? person.where.on : null }
  carry(next, subject)
}

/** One action's rule: what it changes in `context.next` and the problems it finds. */
function applyAction(context: Context, object: Entity | null): void {
  const { session, event } = context
  switch (event.verb) {
    case 'pick-up': pickUp(context, object!); break
    case 'set-down': setDown(context); break
    case 'hand-to': handTo(context, object!); break
    case 'let-go': letGo(context); break
    case 'touch': touch(context, 'touching'); break
    case 'rest-on': touch(context, 'resting'); break
    case 'sit': posture(context, 'sitting'); break
    case 'lie-down': posture(context, 'lying'); break
    case 'kneel': posture(context, 'kneeling'); break
    case 'crouch': posture(context, 'crouching'); break
    case 'stand': case 'stop': posture(context, 'standing'); break
    case 'walk-to': case 'run-to': travel(context, event.verb); break
    case 'turn-to': turnTo(context); break
    case 'look-at':
      if (event.object ?? event.to) context.next[event.subject].gaze = event.object ?? event.to
      else fail(context, `${nameOf(session, event.subject)} must look at something.`, 'Name what they look at.')
      break
    case 'express': {
      const expression = event.to ?? event.object ?? event.changes?.expression
      if (expression) context.next[event.subject].expression = expression
      else fail(context, `${nameOf(session, event.subject)}'s expression is not named.`, 'Say which expression in "to".')
      break
    }
    case 'put-on': case 'take-off': dress(context, event.verb); break
    // a thing opened that the World does not have (a door named in words) changes nothing the rules follow
    case 'open': case 'close': if (object) openClose(context, object, event.verb); break
    case 'enter': enter(context); break
    case 'leave': leave(context); break
    case 'other': other(context); break
  }
}

// ---- scene starts and the whole script ---------------------------------------------------------------------------

const withHands = (base: EntityState, over: Partial<EntityState>): EntityState => ({
  ...base,
  ...over,
  where: { ...base.where, ...over.where },
  hands: { left: over.hands?.left ?? base.hands.left, right: over.hands?.right ?? base.hands.right },
})

/**
 * Where everyone is when a scene opens: the end of the scene before (unless time passed) overlaid with the scene's own start,
 * else the defaults; each entity wears the appearance the scene gives it.
 */
export function sceneStart(session: ScriptsSession, sceneId: string, previousEnd: StateSnapshot | null): { state: StateSnapshot; problems: RuleProblem[] } {
  const problems: RuleProblem[] = []
  const scene = session.scenes.find((candidate) => candidate.id === sceneId)
  if (!scene) {
    problems.push({ level: 'error', scene: sceneId, shot: null, entity: null, event: null, message: 'The scene does not exist.', fix: 'Remove what refers to it.' })
    return { state: {}, problems }
  }
  const place = entityOf(session, scene.place)
  const state: StateSnapshot = {}
  // who and what is in the scene: its present list, and anything its start says something about (the script wrote where it is)
  for (const id of new Set([...scene.present, ...Object.keys(scene.start).filter((one) => entityOf(session, one)?.kind !== 'place')])) {
    const entity = entityOf(session, id)
    if (!entity) {
      problems.push({ level: 'error', scene: scene.id, shot: null, entity: id, event: null, message: `"${id}" is present in the scene but is not in the World.`, fix: 'Remove it from the scene.' })
      continue
    }
    const carried = !scene.timePassed && previousEnd?.[id] ? structuredClone(previousEnd[id]) : defaultState(entity)
    const begun = withHands(carried, { ...(scene.start[id] ?? {}), present: true })
    const appearance = scene.appearances[id] ?? entity.appearances.find((candidate) => candidate.scenes.includes(scene.id))?.id ?? begun.appearance
    state[id] = { ...begun, entity: id, appearance }
    if (entity.kind === 'character' && !begun.where.zone && !begun.offscreen) {
      problems.push({ level: 'warning', scene: scene.id, shot: null, entity: id, message: `${entity.name} is not placed anywhere in the scene.`, event: null, fix: `Give ${entity.name} a zone in the scene's start.` })
    } else if (begun.where.zone && place && place.zones.length > 0 && !place.zones.some((zone) => zone.id === begun.where.zone)) {
      problems.push({ level: 'warning', scene: scene.id, shot: null, entity: id, message: `${entity.name} starts in ${nameOf(session, begun.where.zone)}, which is not part of ${place.name}.`, event: null, fix: `Set where ${entity.name} starts in this scene.` })
    }
  }
  // what someone wears comes with them: a worn outfit is present without being listed
  for (const person of Object.values(state)) {
    for (const id of person.wearing ?? []) {
      const outfit = entityOf(session, id)
      if (!outfit) continue
      const others = Object.values(state).filter((one) => one.entity !== person.entity && one.wearing?.includes(id))
      if (others.length) problems.push({ level: 'error', scene: scene.id, shot: null, entity: id, event: null, message: `${nameOf(session, person.entity)} and ${nameOf(session, others[0]!.entity)} both start wearing ${mention(session, id)}.`, fix: 'Give one of them another outfit.' })
      state[id] = { ...(state[id] ?? defaultState(outfit)), entity: id, present: true, heldBy: null, where: { zone: person.where.zone, on: null } }
    }
  }
  // what someone holds comes with them too: a thing a present hand holds is present without being listed
  for (const person of Object.values(state)) {
    for (const side of ['left', 'right'] as const) {
      const hand = person.hands?.[side]
      const thing = hand?.action === 'holding' && hand.target ? entityOf(session, hand.target) : null
      if (!thing || thing.kind === 'character' || thing.kind === 'place' || state[thing.id]) continue
      state[thing.id] = { ...defaultState(thing), entity: thing.id, present: true, where: { zone: person.where.zone, on: null }, heldBy: { entity: person.entity, hand: side } }
    }
  }
  heldInStep(session, scene.id, state, problems)
  // someone turned toward a thing told in words that is somewhere else: a picture would draw a second one beside them
  for (const person of Object.values(state)) {
    for (const [what, words] of [['faces', typeof person.facing === 'object' ? person.facing.toward : null], ['looks at', person.gaze]] as const) {
      const far = words ? farThing(session, state, person, words) : null
      if (!far) continue
      const where = far.holder ? `with ${nameOf(session, far.holder)} ${atZone(session, far.zone)}` : atZone(session, far.zone)
      problems.push({
        level: 'warning', scene: scene.id, shot: null, entity: person.entity, event: null,
        message: `${nameOf(session, person.entity)} ${what} ${words!.trim()}, but ${mention(session, far.thing)} is ${where}`,
        fix: `Set where ${nameOf(session, person.entity)} faces in the scene's start to ${far.holder ? nameOf(session, far.holder) : zoneWords(session, far.zone)} (set_start), or bring ${mention(session, far.thing)} to them first`,
      })
    }
  }
  return { state, problems }
}

/**
 * A thing of the script that free words name (by its last word: "bicycle" for "Tomas's blue bicycle") which is at another zone than
 * the person, or held or worn by someone there: said where it is, never drawn again beside them. Null when the words name nothing
 * of the script, or it is at the person's own zone.
 */
export function farThing(session: ScriptsSession, state: StateSnapshot, person: EntityState, words: string): { thing: string; zone: string; holder: string | null } | null {
  if (entityOf(session, words) || zoneOf(session, words)) return null
  const things = session.entities.filter((one) => (one.kind === 'object' || one.kind === 'outfit') && state[one.id]?.present)
  for (const thing of garmentsNamed(words, things)) {
    const it = state[thing.id]!
    const holder = it.heldBy?.entity ?? wearerOf(state, thing.id)?.entity ?? null
    const zone = holder ? state[holder]?.where.zone ?? null : it.where.zone
    if (zone && zone !== person.where.zone && holder !== person.entity) return { thing: thing.id, zone, holder }
  }
  return null
}

/** A zone as the place words say it: "the roller door", or as it is when its name is a place word ("outside the door"). */
function zoneWords(session: ScriptsSession, id: string): string {
  const name = nameOf(session, id).trim()
  return PLACE_WORD.test(name) ? name.charAt(0).toLowerCase() + name.slice(1) : mention(session, id)
}

/**
 * Hands say who holds what: an object a present hand holds is held by that hand, and an object said to be held by a hand that does
 * not hold it is an error the user or Bit fixes (it would be drawn in a hand and described as free at once).
 */
function heldInStep(session: ScriptsSession, sceneId: string, state: StateSnapshot, problems: RuleProblem[]) {
  for (const [id, person] of Object.entries(state)) {
    for (const side of ['left', 'right'] as const) {
      const hand = person.hands?.[side]
      const thing = hand?.action === 'holding' && hand.target ? state[hand.target] : undefined
      if (thing && !thing.heldBy) thing.heldBy = { entity: id, hand: side }
    }
  }
  for (const [id, thing] of Object.entries(state)) {
    const held = thing.heldBy
    if (!held) continue
    const holds = Object.values(state[held.entity]?.hands ?? {}).some((hand) => hand.action === 'holding' && hand.target === id)
    if (holds) continue
    problems.push({
      level: 'error', scene: sceneId, shot: null, entity: id, event: null,
      message: `${upper(mention(session, id))} starts in ${nameOf(session, held.entity)}'s ${held.hand} hand, but that hand does not hold it.`,
      fix: `Put ${mention(session, id)} where the story has it when the scene opens (a zone, or on something), or have ${nameOf(session, held.entity)}'s ${held.hand} hand hold it.`,
    })
  }
}

/** Every shot's start and end state with the problems, walking scenes and shots in order. */
export function scriptStates(session: ScriptsSession): Map<string, ShotStates> {
  const result = new Map<string, ShotStates>()
  // what the story knows of everyone so far: later scenes pick up whoever an earlier one left (they stay where they were)
  let carried: StateSnapshot = {}
  let first = true
  for (const scene of session.scenes) {
    const opening = sceneStart(session, scene.id, first ? null : carried)
    first = false
    const shots = session.shots.filter((shot) => shot.scene === scene.id)
    let previous: StateSnapshot | null = null
    for (const [index, shot] of shots.entries()) {
      const problems = index === 0 ? [...opening.problems] : []
      if (index === 0 && shot.continues) {
        problems.push({ level: 'warning', scene: scene.id, shot: shot.id, entity: null, event: null, message: 'This shot continues the one before, but it opens a new scene.', fix: 'Turn off continues, or move the shot into the scene before.' })
      }
      const start: StateSnapshot = previous ? cloneState(previous) : cloneState(opening.state)
      let current = start
      for (const event of shot.events) {
        const applied = applyEvent(session, current, event, { scene: scene.id, shot: shot.id })
        current = applied.state
        problems.push(...applied.problems)
      }
      result.set(shot.id, { start, end: current, problems })
      previous = current
    }
    carried = { ...carried, ...(previous ?? opening.state) }
  }
  for (const shot of session.shots) {
    if (result.has(shot.id)) continue
    result.set(shot.id, { start: {}, end: {}, problems: [{ level: 'error', scene: shot.scene, shot: shot.id, entity: null, event: null, message: 'The shot belongs to a scene that does not exist.', fix: 'Move the shot into a scene.' }] })
  }
  return result
}

// ---- sentences ---------------------------------------------------------------------------------------------------

const POSTURE_VERB: Record<EntityState['posture'], string> = {
  standing: 'stands', sitting: 'sits', lying: 'lies', kneeling: 'kneels', crouching: 'crouches', walking: 'walks', running: 'runs',
}
const GAZE_DIRECTIONS: ReadonlySet<string> = new Set(['down', 'up', 'away', 'left', 'right', 'ahead', 'aside', 'around', 'sideways'])

/** What the hands do, as clauses: "holding the cup in both hands", "touching the door with the left hand". */
function handClauses(session: ScriptsSession, person: EntityState): string[] {
  const { left, right } = person.hands
  const word = (action: EntityState['hands']['left']) => action.target ? mention(session, action.target) : 'something'
  if (left.action !== 'free' && left.action === right.action && left.target === right.target) {
    if (left.action === 'holding') return [`holding ${word(left)} in both hands`]
    if (left.action === 'touching') return [`touching ${word(left)} with both hands`]
    return [`resting both hands on ${word(left)}`]
  }
  const clauses: string[] = []
  for (const side of ['left', 'right'] as const) {
    const hand = person.hands[side]
    if (hand.action === 'holding') clauses.push(`holding ${word(hand)} in ${handName(side)}`)
    else if (hand.action === 'touching') clauses.push(`touching ${word(hand)} with ${handName(side)}`)
    else if (hand.action === 'resting') clauses.push(`resting ${handName(side)} on ${word(hand)}`)
  }
  if (left.action === 'holding' && right.action === 'holding') return [`holding ${word(left)} in ${handName('left')} and ${word(right)} in ${handName('right')}`]
  return clauses
}

const article = (word: string) => (/^[aeiou]/i.test(word) ? 'an' : 'a')

function gazeClause(session: ScriptsSession, gaze: string): string {
  if (!entityOf(session, gaze) && GAZE_DIRECTIONS.has(gaze.toLowerCase())) return `looking ${gaze.toLowerCase()}`
  // free words that open with a place word are said as they are ("looking out of the window")
  if (!entityOf(session, gaze) && !zoneOf(session, gaze) && FREE_PHRASE.test(gaze.trim())) return `looking ${lowerFirst(gaze.trim())}`
  return `looking at ${mention(session, gaze)}`
}

/** Free words (not an entity or a zone) that open with a place or direction word: said as they are, never after "the". */
const FREE_PHRASE = /^(outside|inside|into|onto|towards?|out|through|along|across|away|by|near|under|behind|beside|next to|in front of|at|on|in|beneath|below|above|over|up|down|from|to)\b/i
const lowerFirst = (text: string) => text.charAt(0).toLowerCase() + text.slice(1)

/** What someone faces, by its name: an entity or a zone as mentioned, free words opening with a place word as they are ("into the kitchen"). */
function phraseOf(session: ScriptsSession, id: string): string {
  if (!entityOf(session, id) && !zoneOf(session, id) && FREE_PHRASE.test(id.trim())) return lowerFirst(id.trim())
  const zone = zoneOf(session, id)
  return zone && PLACE_WORD.test(zone.name.trim()) ? lowerFirst(zone.name.trim()) : mention(session, id)
}

/** What a picture shows of what someone wears: by name, framing and layers (see `shownGarments`), as mentions. */
/**
 * `dressedAs`: in a composed picture, the picture a person's clothes come from ("image 2"): they are dressed exactly as there and no
 * garment is named (a list of what the framing shows made the edit draw a wider picture and invent the rest).
 */
type WornOptions = { framing?: Framing; keep?: readonly string[]; dressedAs?: (id: string) => string | null }
const shownWorn = (session: ScriptsSession, person: EntityState, options: WornOptions) =>
  shownGarments(person.wearing ?? [], (id) => nameOf(session, id), { framing: options.framing, keep: options.keep }).map((id) => garmentMention(session, id))

/**
 * A worn thing as its wearer's sentence says it: its name without an owner's possessive and with an article ("a mustard-yellow
 * raincoat", "grey jeans"), so a video's words never read "<Subject 1> wears <Subject 1>'s raincoat".
 */
export function garmentMention(session: ScriptsSession, id: string): string {
  const name = nameOf(session, id).trim().replace(/^[^'’\s]+(?:\s+[^'’\s]+)?['’]s\s+/, '')
  if (!name) return mention(session, id)
  const lower = name.charAt(0).toLowerCase() + name.slice(1)
  if (/^(the|a|an|his|her|their|my|your|its|this|that|some)\b/i.test(name)) return lower
  // a pair word or a plural (jeans, boots, briefs) takes no article; "dress" and "glass" are one thing
  if (/(?<!s)s$/i.test(name.split(/\s+/).at(-1) ?? '')) return lower
  return `${/^[aeiou]/i.test(name) ? 'an' : 'a'} ${lower}`
}

/**
 * Where things lie that someone put down or took off (a coat on the hooks, a cup on the table): one positive sentence each, from the
 * rules' state (its zone, what it is on, who holds it). For a continued take, so the model keeps them where they are.
 */
export function leftThingSentences(session: ScriptsSession, state: StateSnapshot): string[] {
  return Object.values(state).flatMap((thing) => {
    const kind = entityOf(session, thing.entity)?.kind
    // one held is said in its holder's sentence
    if (!thing.present || kind !== 'outfit' || wearerOf(state, thing.entity) || thing.heldBy) return []
    const sentence = objectSentence(session, thing, state)
    return sentence ? [sentence] : []
  })
}

function personSentence(session: ScriptsSession, person: EntityState, options: WornOptions = {}, snapshot?: StateSnapshot): string {
  const name = nameOf(session, person.entity)
  let place = POSTURE_VERB[person.posture]
  if (person.where.on) place += ` on ${mention(session, person.where.on)}`
  // a zone is a spot: someone is at it ("at the counter", "at the booth by the window")
  if (person.where.zone) place += ` ${atZone(session, person.where.zone)}`
  const clauses = [place]
  const dressed = (person.wearing ?? []).length ? options.dressedAs?.(person.entity) : null
  const worn = dressed ? [] : shownWorn(session, person, options)
  if (dressed) clauses.push(`dressed exactly as in ${dressed}, every piece of clothing`)
  else if (worn.length) clauses.push(`wearing ${worn.length > 1 ? `${worn.slice(0, -1).join(', ')} and ${worn[worn.length - 1]}` : worn[0]}`)
  const wet = wetnessWords(wetnessOf(person))
  if (wet) clauses.push(wet === 'soaked through' ? wet : `clothes ${wet}`)
  const facing = person.facing
  if (typeof facing === 'object') {
    // a thing told in words that is somewhere else is faced where it is, never drawn again beside them
    const far = snapshot ? farThing(session, snapshot, person, facing.toward) : null
    clauses.push(`facing ${far ? (far.holder ? nameOf(session, far.holder) : zoneWords(session, far.zone)) : phraseOf(session, facing.toward)}`)
  }
  else if (facing === 'away') clauses.push('facing away from the camera')
  else if (facing === 'left' || facing === 'right') clauses.push(`facing ${facing}`)
  else if (facing === 'up' || facing === 'down') clauses.push(`facing ${facing}`)
  clauses.push(...handClauses(session, person))
  // what a held thing physically is (umbrella open, cup half full, coat soaked) belongs to the person's sentence too
  for (const { target } of holdings(person)) {
    const held = snapshot?.[target]
    if (!held) continue
    const state = [propWords(held.prop), wetnessWords(wetnessOf(held))].filter(Boolean).join(', ')
    if (state) clauses.push(`${mention(session, target)} is ${state}`)
  }
  const farGaze = person.gaze && snapshot ? farThing(session, snapshot, person, person.gaze) : null
  if (farGaze) clauses.push(`looking at ${farGaze.holder ? nameOf(session, farGaze.holder) : zoneWords(session, farGaze.zone)}`)
  else if (person.gaze) clauses.push(gazeClause(session, person.gaze))
  const expression = person.expression.trim()
  if (expression) clauses.push(/^(a|an|the)\s/i.test(expression) ? `with ${expression}` : `with ${article(expression)} ${expression} expression`)
  return `${name} ${clauses[0]}${clauses.length > 1 ? `, ${clauses.slice(1).join(', ')}` : ''}.`
}

function objectSentence(session: ScriptsSession, thing: EntityState, holders: StateSnapshot): string | null {
  const name = upper(mention(session, thing.entity))
  const label = session.entities.find((entity) => entity.id === thing.entity)?.appearances.find((appearance) => appearance.id === thing.appearance)?.label
  const prop = propWords(thing.prop)
  // a look named like its state ("Open" and open) is said once
  const state = [...new Set([label && !/^as written$/i.test(label.trim()) ? label.toLowerCase() : '', ...prop.split(', ')].filter(Boolean))].join(', ')
  const suffix = state ? `, ${state}` : ''
  // a thing put down is said to be one, so a picture or take never doubles it (two straw hats on the post)
  const one = `One ${oneName(session, thing.entity)}`
  if (thing.heldBy) {
    const holder = holders[thing.heldBy.entity]
    const both = holder && holder.hands.left.target === thing.entity && holder.hands.right.target === thing.entity
    return `${name} is in ${nameOf(session, thing.heldBy.entity)}'s ${both ? 'hands' : `${thing.heldBy.hand} hand`}${suffix}.`
  }
  if (thing.where.on) return `${one} is on ${mention(session, thing.where.on)}${suffix}.`
  if (thing.where.zone) return `${one} is ${atZone(session, thing.where.zone)}${suffix}.`
  return null
}

/** A thing's name as one of it: no owner's possessive, no article ("Marta's wide straw sun hat" is "wide straw sun hat"). */
function oneName(session: ScriptsSession, id: string): string {
  const name = nameOf(session, id).trim().replace(/^[^'’\s]+(?:\s+[^'’\s]+)?['’]s\s+/, '').replace(/^(the|a|an|some)\s+/i, '')
  return name.charAt(0).toLowerCase() + name.slice(1)
}

/**
 * The state as plain sentences, characters first and then objects that are not in anyone's hands (those show in the hand clause).
 * `only` limits it to some entity ids, and then held objects are described too.
 */
export function stateSentences(session: ScriptsSession, state: StateSnapshot, only?: readonly string[], skip: readonly string[] = [], options: WornOptions = {}): string[] {
  const wanted = (id: string) => (!only || only.includes(id)) && !skip.includes(id)
  const ids = Object.keys(state).filter((id) => state[id].present && wanted(id))
  const kind = (id: string) => entityOf(session, id)?.kind
  // someone off screen is heard, never seen: no sentence places them in the picture
  const people = ids.filter((id) => kind(id) === 'character' && !state[id].offscreen)
  // a held object shows in its holder's sentence, a worn outfit in its wearer's; clothes lying where they came off get no sentence of
  // their own (named in a video's words, the model puts them back on someone)
  const things = ids.filter((id) => kind(id) === 'object' && (only || !state[id].heldBy))
  return [
    ...people.map((id) => personSentence(session, state[id], options, state)),
    ...things.map((id) => objectSentence(session, state[id], state)).filter((sentence): sentence is string => sentence !== null),
  ]
}

/** What someone wears, as a sentence ("Lena wears Lena's black dress and Lena's heels."), or null when they wear nothing: where they are and how they stand is left to the shot's own words. */
export function wornSentence(session: ScriptsSession, person: EntityState, options: WornOptions = {}): string | null {
  const dressed = (person.wearing ?? []).length ? options.dressedAs?.(person.entity) : null
  if (dressed) return `${nameOf(session, person.entity)} is dressed exactly as in ${dressed}, every piece of clothing.`
  const worn = shownWorn(session, person, options)
  if (!worn.length) return null
  return `${nameOf(session, person.entity)} wears ${worn.length > 1 ? `${worn.slice(0, -1).join(', ')} and ${worn[worn.length - 1]}` : worn[0]}.`
}

/** The sentence an action or line reads as when its own text is empty: "June sets down the cup on the table." */
export function eventSentence(session: ScriptsSession, event: ShotEvent): string {
  if (event.kind === 'line') {
    const who = nameOf(session, event.speaker)
    return `${who} says${event.how.trim() ? ` ${event.how.trim()}` : ''}: "${event.text}"`
  }
  const who = nameOf(session, event.subject)
  const object = event.object ? mention(session, event.object) : ''
  const to = event.to ? mention(session, event.to) : ''
  const hand = event.hand === 'both' ? ' with both hands' : event.hand ? ` with ${handName(event.hand)}` : ''
  switch (event.verb) {
    case 'pick-up': return `${who} picks up ${object}${hand}.`
    case 'set-down': {
      const surface = entityOf(session, event.to)
      const where = !to ? '' : surface ? ` on ${to}` : ` in ${to}`
      return `${who} sets ${object || 'it'} down${where}.`
    }
    case 'hand-to': return `${who} hands ${object} to ${to}.`
    case 'let-go': return `${who} lets go${object ? ` of ${object}` : ''}.`
    case 'touch': return `${who} touches ${object}${hand}.`
    case 'rest-on': return `${who} rests ${event.hand === 'both' ? 'both hands' : event.hand ? handName(event.hand) : 'a hand'} on ${object}.`
    case 'sit': return `${who} sits${object ? ` on ${object}` : to ? ` at ${to}` : ' down'}.`
    case 'stand': return `${who} stands up.`
    case 'lie-down': return `${who} lies down${object ? ` on ${object}` : ''}.`
    case 'kneel': return `${who} kneels${to ? ` at ${to}` : ''}.`
    case 'crouch': return `${who} crouches${to ? ` at ${to}` : ''}.`
    case 'walk-to': return `${who} walks ${toZone(session, event.to, to)}.`
    case 'run-to': return `${who} runs ${toZone(session, event.to, to)}.`
    case 'stop': return `${who} stops.`
    case 'turn-to': {
      const target = event.object ?? event.to
      if (!target) return `${who} turns.`
      if (target === 'camera') return `${who} turns to face the camera.`
      if (target === 'away') return `${who} turns away.`
      if (target === 'left' || target === 'right') return `${who} turns ${target}.`
      return `${who} turns to ${mention(session, target)}.`
    }
    case 'look-at': {
      const target = event.object ?? event.to ?? ''
      return !entityOf(session, target) && GAZE_DIRECTIONS.has(target.toLowerCase()) ? `${who} looks ${target.toLowerCase()}.` : `${who} looks at ${mention(session, target)}.`
    }
    case 'put-on': return `${who} puts on ${wornName(session, event)}.`
    case 'take-off': return `${who} takes off ${wornName(session, event)}.`
    case 'open': return `${who} opens ${object}.`
    case 'close': return `${who} closes ${object}.`
    case 'enter': return `${who} enters${to ? ` ${to}` : ''}.`
    case 'leave': return `${who} leaves.`
    case 'express': return `${who} looks ${event.to ?? event.object ?? event.changes?.expression ?? 'different'}.`
    case 'other': return `${who} changes.`
  }
}

function wornName(session: ScriptsSession, event: Action): string {
  const wanted = event.object ?? event.to
  const appearance = entityOf(session, event.subject)?.appearances.find((candidate) => candidate.id === wanted)
  return appearance ? `the ${appearance.label.toLowerCase()}` : wanted ? mention(session, wanted) : 'something'
}
