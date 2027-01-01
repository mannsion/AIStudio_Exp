import { test } from 'bun:test'
import type { Entity, EntityKind, EntityState, ScriptsSession, Shot, ShotEvent, StateSnapshot } from '../../src/plugins/video/scripts/contracts/types.ts'
import { defaultState } from '../../src/plugins/video/scripts/domain/defaults.ts'
import {
  leftThingSentences,
  applyEvent, changedEntities, eventSentence, nameOf, sceneStart, scriptStates, stateSentences, wornSentence, type RuleProblem,
} from '../../src/plugins/video/scripts/domain/state.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
function equal<T>(actual: T, expected: T, message = '') {
  const a = JSON.stringify(actual)
  const b = JSON.stringify(expected)
  if (a !== b) throw new Error(`${message} expected ${b}, got ${a}`)
}

// ---- fixtures ----------------------------------------------------------------------------------------------------

function entity(id: string, kind: EntityKind, name: string, extra: Partial<Entity> = {}): Entity {
  return { id, kind, name, card: '', voice: '', voiceItem: null, appearances: [], zones: [], createdAt: 0, updatedAt: 0, ...extra }
}
const appearance = (id: string, label: string, scenes: string[] = []) => ({ id, label, description: '', scenes, drawings: [] })

const june = entity('june', 'character', 'June', { appearances: [appearance('work', 'Work clothes', ['s1']), appearance('soaked', 'Soaked', ['s2'])] })
const tom = entity('tom', 'character', 'Tom')
const cup = entity('cup', 'object', 'cup')
const key = entity('key', 'object', 'key')
const bench = entity('bench', 'object', 'bench')
const table = entity('table', 'object', 'table')
const door = entity('door', 'object', 'door', { appearances: [appearance('door-shut', 'Shut'), appearance('door-open', 'Open')] })
const diner = entity('diner', 'place', 'Joe’s Diner', {
  zones: [
    { id: 'booth', name: 'booth by the window', description: '', x: 200, y: 500 },
    { id: 'counter', name: 'counter', description: '', x: 700, y: 500 },
  ],
})

function scene(id: string, extra: Partial<ScriptsSession['scenes'][number]> = {}) {
  return {
    id, title: id, place: 'diner', time: '', prose: '', present: ['june', 'tom', 'cup', 'key', 'bench', 'table', 'door'], appearances: {}, start: {},
    timePassed: false, createdAt: 0, updatedAt: 0, ...extra,
  }
}

function shot(id: string, sceneId: string, events: ShotEvent[], extra: Partial<Shot> = {}): Shot {
  return {
    id, scene: sceneId, name: id, seconds: 5, events, model: 'references', continues: false, chosenTake: null, rev: 0, createdAt: 0, updatedAt: 0,
    camera: { angle: 'three-quarter', height: 'eye', framing: 'medium', move: 'static', side: null, subject: null },
    pins: { first: null, last: null, references: null }, promptOverride: null, ...extra,
  }
}

function makeSession(scenes = [scene('s1')], shots: Shot[] = []): ScriptsSession {
  return {
    id: 'session', name: 'Test', revision: 1, story: { logline: '', premise: '', style: '' },
    entities: [june, tom, cup, key, bench, table, door, diner], scenes, shots,
    settings: { imageEngine: 'qwen-image', imageModel: null, preset: 'default', canvas: { width: 1344, height: 768 }, waitForApproval: true },
    drive: null, overrides: null, createdAt: 0, updatedAt: 0,
  }
}

const AT = { scene: 's1', shot: 'a' }
let counter = 0
function act(subject: string, verb: Extract<ShotEvent, { kind: 'action' }>['verb'], extra: Partial<Extract<ShotEvent, { kind: 'action' }>> = {}): ShotEvent {
  return { kind: 'action', id: `e${++counter}`, subject, verb, object: null, to: null, hand: null, text: '', changes: null, ...extra }
}

/** The scene's start with a few overrides: June in the booth, Tom at the counter. */
function opening(session: ScriptsSession, over: Record<string, Partial<EntityState>> = {}): StateSnapshot {
  const start = sceneStart(session, 's1', null).state
  start.june.where = { zone: 'booth', on: null }
  start.tom.where = { zone: 'counter', on: null }
  for (const id of ['cup', 'key', 'bench', 'table', 'door']) start[id].where = { zone: 'booth', on: null }
  for (const [id, patch] of Object.entries(over)) Object.assign(start[id], patch)
  return start
}

function run(session: ScriptsSession, state: StateSnapshot, ...events: ShotEvent[]) {
  let current = state
  const problems: RuleProblem[] = []
  for (const event of events) {
    const applied = applyEvent(session, current, event, AT)
    current = applied.state
    problems.push(...applied.problems)
  }
  return { state: current, problems }
}
const errors = (problems: RuleProblem[]) => problems.filter((problem) => problem.level === 'error')

// ---- hands -----------------------------------------------------------------------------------------------------------

test('a free hand picks up, preferring the right', () => {
  const session = makeSession()
  const { state, problems } = run(session, opening(session), act('june', 'pick-up', { object: 'cup' }))
  equal(problems, [])
  equal(state.june.hands.right, { action: 'holding', target: 'cup' })
  equal(state.june.hands.left.action, 'free')
  equal(state.cup.heldBy, { entity: 'june', hand: 'right' })
})

test('picking up with a hand that already holds something is an error with a fix', () => {
  const session = makeSession()
  const held = run(session, opening(session), act('june', 'pick-up', { object: 'cup', hand: 'right' })).state
  const result = run(session, held, act('june', 'pick-up', { object: 'key', hand: 'right' }))
  assert(errors(result.problems).length === 1, 'one error')
  assert(/right hand/.test(result.problems[0].message) && /cup/.test(result.problems[0].message), result.problems[0].message)
  assert(/other hand|Let go/.test(result.problems[0].fix))
  assert(result.state.june.hands.right.target === 'cup', 'the event is not applied')
  equal(result.state.key.heldBy, null)
})

test('with no hand named the free one is used, and none free is an error', () => {
  const session = makeSession()
  const one = run(session, opening(session), act('june', 'pick-up', { object: 'cup' })).state
  const two = run(session, one, act('june', 'pick-up', { object: 'key' }))
  equal(errors(two.problems), [])
  equal(two.state.june.hands.left, { action: 'holding', target: 'key' })
  const three = run(session, two.state, act('june', 'touch', { object: 'table' }))
  assert(errors(three.problems).length === 1, 'both hands full')
  assert(/both hands are full/.test(three.problems[0].message), three.problems[0].message)
})

test('both hands hold one thing, and need both free', () => {
  const session = makeSession()
  const both = run(session, opening(session), act('june', 'pick-up', { object: 'cup', hand: 'both' }))
  equal(errors(both.problems), [])
  equal(both.state.june.hands.left.target, 'cup')
  equal(both.state.june.hands.right.target, 'cup')
  const busy = run(session, run(session, opening(session), act('june', 'pick-up', { object: 'key', hand: 'left' })).state, act('june', 'pick-up', { object: 'cup', hand: 'both' }))
  assert(errors(busy.problems).length === 1, 'left hand is busy')
})

test('a thing held by someone cannot be picked up by another', () => {
  const session = makeSession()
  const held = run(session, opening(session), act('june', 'pick-up', { object: 'cup' })).state
  const result = run(session, held, act('tom', 'pick-up', { object: 'cup' }))
  assert(errors(result.problems).length === 1)
  assert(/held by June/.test(result.problems[0].message), result.problems[0].message)
})

test('touching with a hand that holds something is an error; a free hand touches', () => {
  const session = makeSession()
  const held = run(session, opening(session), act('june', 'pick-up', { object: 'cup', hand: 'right' })).state
  assert(errors(run(session, held, act('june', 'touch', { object: 'table', hand: 'right' })).problems).length === 1)
  const ok = run(session, held, act('june', 'touch', { object: 'table', hand: 'left' }))
  equal(errors(ok.problems), [])
  equal(ok.state.june.hands.left, { action: 'touching', target: 'table' })
  const words = run(session, held, act('june', 'touch', { object: 'her hair' }))
  equal(errors(words.problems), [])
  equal(words.state.june.hands.left, { action: 'touching', target: 'her hair' })
})

test('set-down frees the hand and puts the thing on an entity or in a zone', () => {
  const session = makeSession()
  const held = run(session, opening(session), act('june', 'pick-up', { object: 'cup' })).state
  const onTable = run(session, held, act('june', 'set-down', { to: 'table' }))
  equal(errors(onTable.problems), [])
  equal(onTable.state.june.hands.right, { action: 'free', target: null })
  equal(onTable.state.cup.heldBy, null)
  equal(onTable.state.cup.where, { zone: 'booth', on: 'table' })
  const inZone = run(session, held, act('june', 'set-down', { object: 'cup', to: 'counter' }))
  equal(inZone.state.cup.where, { zone: 'counter', on: null })
  const nothing = run(session, opening(session), act('june', 'set-down', { object: 'cup' }))
  assert(errors(nothing.problems).length === 1, 'not holding it')
})

test('hand-to moves the thing between hands and needs a free hand to take it', () => {
  const session = makeSession()
  const held = run(session, opening(session), act('june', 'pick-up', { object: 'cup' })).state
  const given = run(session, held, act('june', 'hand-to', { object: 'cup', to: 'tom' }))
  equal(errors(given.problems), [])
  equal(given.state.june.hands.right.action, 'free')
  equal(given.state.tom.hands.right, { action: 'holding', target: 'cup' })
  equal(given.state.cup.heldBy, { entity: 'tom', hand: 'right' })
  const full = run(session, opening(session), act('tom', 'pick-up', { object: 'key', hand: 'both' }), act('june', 'pick-up', { object: 'cup' }), act('june', 'hand-to', { object: 'cup', to: 'tom' }))
  assert(errors(full.problems).length === 1, 'Tom has no free hand')
  assert(/no free hand/.test(full.problems[0].message))
  equal(full.state.june.hands.right.target, 'cup')
})

test('let-go frees the hand and leaves the thing where the holder is', () => {
  const session = makeSession()
  const held = run(session, opening(session), act('june', 'pick-up', { object: 'cup' })).state
  const result = run(session, held, act('june', 'let-go'))
  equal(result.problems, [])
  equal(result.state.june.hands.right.action, 'free')
  equal(result.state.cup.heldBy, null)
  assert(run(session, opening(session), act('june', 'let-go')).problems[0].level === 'warning')
})

test('what a person holds moves with them and leaves with them', () => {
  const session = makeSession()
  const held = run(session, opening(session), act('june', 'pick-up', { object: 'cup' })).state
  const walked = run(session, held, act('june', 'walk-to', { to: 'counter' }))
  equal(walked.state.june.where.zone, 'counter')
  equal(walked.state.cup.where.zone, 'counter')
  const gone = run(session, held, act('june', 'leave'))
  equal(gone.state.june.present, false)
  equal(gone.state.cup.present, false)
  equal(gone.state.june.hands.right.action, 'free')
})

// ---- posture and places ------------------------------------------------------------------------------------------------

test('a seated person cannot walk until they stand', () => {
  const session = makeSession()
  const seated = run(session, opening(session), act('june', 'sit', { object: 'bench' }))
  equal(seated.problems, [])
  equal(seated.state.june.posture, 'sitting')
  equal(seated.state.june.where.on, 'bench')
  const walk = run(session, seated.state, act('june', 'walk-to', { to: 'counter' }))
  assert(errors(walk.problems).length === 1)
  assert(/sitting and cannot walk/.test(walk.problems[0].message))
  assert(/stand/.test(walk.problems[0].fix))
  equal(walk.state.june.where.zone, 'booth')
  const stood = run(session, seated.state, act('june', 'stand'), act('june', 'walk-to', { to: 'counter' }))
  equal(stood.problems, [])
  equal(stood.state.june.posture, 'standing')
  equal(stood.state.june.where, { zone: 'counter', on: null })
  for (const verb of ['lie-down', 'kneel'] as const) {
    assert(errors(run(session, run(session, opening(session), act('june', verb)).state, act('june', 'run-to', { to: 'counter' })).problems).length === 1, verb)
  }
})

test('a person is in one place: enter puts them there, leave takes them out', () => {
  const session = makeSession()
  const start = opening(session)
  const out = run(session, start, act('june', 'leave'))
  equal(out.state.june.present, false)
  equal(out.state.june.where, { zone: null, on: null })
  const back = run(session, out.state, act('june', 'enter', { to: 'counter' }))
  equal(back.problems, [])
  equal(back.state.june.present, true)
  equal(back.state.june.where.zone, 'counter')
  const unknown = run(session, out.state, act('june', 'enter', { to: 'by the sink' }))
  equal(errors(unknown.problems), [], 'a spot the place has no zone for is kept as words')
  const again = run(session, start, act('june', 'enter', { to: 'counter' }))
  assert(again.problems[0].level === 'warning', 'already there')
})

// ---- the rest of the verbs ---------------------------------------------------------------------------------------------

test('turn, look, express, dress and open change their fields', () => {
  const session = makeSession()
  const start = opening(session)
  equal(run(session, start, act('june', 'turn-to', { object: 'tom' })).state.june.facing, { toward: 'tom' })
  equal(run(session, start, act('june', 'turn-to', { to: 'away' })).state.june.facing, 'away')
  equal(run(session, start, act('june', 'turn-to', { to: 'the sky' })).state.june.facing, { toward: 'the sky' })
  equal(run(session, start, act('june', 'turn-to', { to: 'up' })).state.june.facing, 'up')
  equal(run(session, start, act('june', 'look-at', { object: 'door' })).state.june.gaze, 'door')
  equal(run(session, start, act('june', 'look-at', { to: 'down' })).state.june.gaze, 'down')
  equal(run(session, start, act('june', 'express', { to: 'worried' })).state.june.expression, 'worried')
  equal(run(session, start, act('june', 'put-on', { object: 'soaked' })).state.june.appearance, 'soaked')
  equal(run(session, start, act('june', 'put-on', { object: 'Soaked' })).state.june.appearance, 'soaked', 'by label')
  assert(errors(run(session, start, act('june', 'put-on', { object: 'cape' })).problems).length === 1)
  const worn = run(session, start, act('june', 'put-on', { object: 'soaked' }), act('june', 'take-off', { object: 'soaked' }))
  equal(worn.state.june.appearance, null)
  equal(run(session, start, act('june', 'open', { object: 'door' })).state.door.appearance, 'door-open')
  equal(run(session, start, act('june', 'open', { object: 'door' }), act('tom', 'close', { object: 'door' })).state.door.appearance, 'door-shut')
  equal(run(session, start, act('june', 'open', { object: 'cup' })).state.cup.appearance, null, 'no matching appearance changes nothing')
})

test('other applies the changes and checks the rules on the result', () => {
  const session = makeSession()
  const start = opening(session)
  const good = run(session, start, act('june', 'other', { changes: { expression: 'tired', posture: 'kneeling' } }))
  equal(good.problems, [])
  equal(good.state.june.expression, 'tired')
  equal(good.state.june.posture, 'kneeling')
  const bad = run(session, start, act('june', 'other', { changes: { hands: { left: { action: 'holding', target: 'cup' }, right: { action: 'free', target: null } } } }))
  assert(errors(bad.problems).length === 1, 'the cup does not say it is held')
  equal(bad.state.june.hands.left.target, 'cup', 'the result is kept')
  const words = run(session, start, act('june', 'other', { changes: { where: { zone: 'by the sink', on: null } } }))
  equal(errors(words.problems), [], 'a place in words is allowed')
})

// ---- who is there ----------------------------------------------------------------------------------------------------

test('an event may only name entities that are in the World and in the scene', () => {
  const session = makeSession()
  const start = opening(session)
  const ghost = run(session, start, act('ghost', 'stand'))
  assert(errors(ghost.problems).length === 1 && /not in the World/.test(ghost.problems[0].message))
  const away = run(session, run(session, start, act('tom', 'leave')).state, act('june', 'hand-to', { object: 'cup', to: 'tom' }))
  assert(errors(away.problems).length >= 1, 'Tom is gone')
  const absent = run(session, run(session, start, act('june', 'leave')).state, act('june', 'stand'))
  assert(errors(absent.problems).length === 1 && /not in the scene/.test(absent.problems[0].message))
  equal(errors(run(session, run(session, start, act('june', 'leave')).state, act('june', 'enter', { to: 'booth' })).problems), [], 'enter needs no presence')
})

test('a line needs a present character and changes nothing', () => {
  const session = makeSession()
  const start = opening(session)
  const line = (speaker: string): ShotEvent => ({ kind: 'line', id: 'l', speaker, text: 'Hello.', how: 'quietly' })
  const said = run(session, start, line('june'))
  equal(said.problems, [])
  equal(said.state, start)
  assert(errors(run(session, start, line('ghost')).problems).length === 1)
  assert(errors(run(session, start, line('cup')).problems).length === 1, 'an object does not speak')
  assert(errors(run(session, run(session, start, act('june', 'leave')).state, line('june')).problems).length === 1)
})

test('applyEvent never changes the state it is given', () => {
  const session = makeSession()
  const start = opening(session)
  const before = JSON.stringify(start)
  run(session, start, act('june', 'pick-up', { object: 'cup' }), act('june', 'sit', { object: 'bench' }))
  equal(JSON.stringify(start), before)
})

// ---- scene starts and the whole script -------------------------------------------------------------------------------

test('a scene starts from the scene before unless time passed', () => {
  const session = makeSession([scene('s1'), scene('s2')])
  const end = opening(session)
  end.june.posture = 'sitting'
  end.june.expression = 'tired'
  const carried = sceneStart(session, 's2', end).state
  equal(carried.june.posture, 'sitting')
  equal(carried.june.where.zone, 'booth')
  const fresh = sceneStart(makeSession([scene('s1'), scene('s2', { timePassed: true })]), 's2', end).state
  equal(fresh.june.posture, 'standing')
  equal(fresh.june.expression, '')
  equal(fresh.june.where.zone, null)
  equal(sceneStart(session, 's1', null).state.june, { ...defaultState(june), appearance: 'work' })
})

test('a scene start entry overlays the carried state, and the scene sets the appearance', () => {
  const session = makeSession([scene('s1'), scene('s2', { start: { june: { ...defaultState(june), posture: 'kneeling' } } })])
  const end = opening(session)
  const state = sceneStart(session, 's2', end).state
  equal(state.june.posture, 'kneeling')
  equal(state.june.appearance, 'soaked', 'the appearance whose scenes include s2')
  const given = sceneStart(makeSession([scene('s1', { appearances: { june: 'soaked' } })]), 's1', null).state
  equal(given.june.appearance, 'soaked')
  equal(sceneStart(makeSession([scene('s1')]), 's1', null).state.june.appearance, 'work')
})

test('a present character with no zone is a warning; only those in the scene are in the start', () => {
  const session = makeSession([scene('s1', { present: ['june'] })])
  const start = sceneStart(session, 's1', null)
  equal(Object.keys(start.state), ['june'])
  assert(start.problems.some((problem) => problem.level === 'warning' && problem.entity === 'june'))
  assert(sceneStart(makeSession([scene('s1', { present: ['ghost'] })]), 's1', null).problems[0].level === 'error')
})

test('scriptStates walks shots in order and each starts where the one before ended', () => {
  const shots = [
    shot('a', 's1', [act('june', 'pick-up', { object: 'cup' }), act('june', 'sit', { object: 'bench' })]),
    shot('b', 's1', [act('june', 'set-down', { to: 'table' })]),
    shot('c', 's2', [act('june', 'stand')]),
  ]
  const session = makeSession([scene('s1', { start: { june: { ...defaultState(june), where: { zone: 'booth', on: null } } } }), scene('s2')], shots)
  const states = scriptStates(session)
  equal([...states.keys()], ['a', 'b', 'c'])
  equal(states.get('a')!.end.june.hands.right.target, 'cup')
  equal(states.get('b')!.start, states.get('a')!.end)
  equal(states.get('b')!.end.cup.where.on, 'table')
  equal(states.get('b')!.end.june.hands.right.action, 'free')
  equal(states.get('c')!.start.june.posture, 'sitting', 'the next scene continues')
  equal(states.get('c')!.end.june.posture, 'standing')
  equal(changedEntities(states.get('b')!.start, states.get('b')!.end).sort(), ['cup', 'june'])
  equal(errors(states.get('c')!.problems), [])
})

test('a problem in a shot reaches its states with the ids; a continues shot in a new scene is a warning', () => {
  const shots = [
    shot('a', 's1', [act('june', 'sit', { object: 'bench' }), act('june', 'walk-to', { to: 'counter' })]),
    shot('b', 's2', [], { continues: true }),
    shot('c', 's2', [], { continues: true }),
  ]
  const states = scriptStates(makeSession([scene('s1'), scene('s2')], shots))
  const problem = states.get('a')!.problems.find((candidate) => candidate.level === 'error')
  assert(problem && problem.shot === 'a' && problem.scene === 's1' && problem.entity === 'june' && problem.event !== null)
  equal(states.get('b')!.problems.filter((candidate) => candidate.level === 'warning').length > 0, true)
  equal(states.get('c')!.problems.filter((candidate) => /continues/.test(candidate.message)).length, 0, 'only the first shot of a scene')
})

// ---- sentences -------------------------------------------------------------------------------------------------------------

test('state sentences read naturally', () => {
  const session = makeSession()
  const start = opening(session)
  const sat = run(session, start, act('june', 'sit', { object: 'bench' }), act('june', 'pick-up', { object: 'cup', hand: 'both' }), act('june', 'look-at', { object: 'door' })).state
  equal(stateSentences(session, sat, ['june']), ['June sits on the bench at the booth by the window, holding the cup in both hands, looking at the door.'])
  const all = stateSentences(session, sat)
  assert(all.includes('Tom stands at the counter.'), all.join(' | '))
  assert(!all.some((sentence) => sentence.startsWith('The cup')), 'the held cup is in June’s hands')
  assert(all.includes('One table is at the booth by the window.'), all.join(' | '))
  const mixed = run(session, start, act('june', 'pick-up', { object: 'cup', hand: 'left' }), act('june', 'touch', { object: 'her hair', hand: 'right' }), act('june', 'turn-to', { to: 'away' }), act('june', 'express', { to: 'worried' }), act('june', 'look-at', { to: 'down' })).state
  equal(stateSentences(session, mixed, ['june']), ['June stands at the booth by the window, facing away from the camera, holding the cup in the left hand, touching her hair with the right hand, looking down, with a worried expression.'])
  const placed = run(session, start, act('june', 'pick-up', { object: 'cup' }), act('june', 'set-down', { to: 'table' }), act('june', 'open', { object: 'door' })).state
  equal(stateSentences(session, placed, ['cup'])[0], 'One cup is on the table.')
  equal(stateSentences(session, placed, ['door'])[0], 'One door is at the booth by the window, open.')
  equal(stateSentences(session, run(session, start, act('june', 'leave')).state, ['june']), [])
  const two = run(session, start, act('june', 'pick-up', { object: 'cup', hand: 'left' }), act('june', 'pick-up', { object: 'key', hand: 'right' })).state
  assert(stateSentences(session, two, ['june'])[0].includes('holding the cup in the left hand and the key in the right hand'))
  assert(stateSentences(session, two, ['cup'])[0] === 'The cup is in June\'s left hand.')
})

test('event sentences and names', () => {
  const session = makeSession()
  equal(eventSentence(session, act('june', 'set-down', { object: 'cup', to: 'table' })), 'June sets the cup down on the table.')
  equal(eventSentence(session, act('june', 'pick-up', { object: 'cup', hand: 'both' })), 'June picks up the cup with both hands.')
  equal(eventSentence(session, act('june', 'hand-to', { object: 'cup', to: 'tom' })), 'June hands the cup to Tom.')
  equal(eventSentence(session, act('june', 'walk-to', { to: 'counter' })), 'June walks to the counter.')
  equal(eventSentence(session, act('june', 'turn-to', { to: 'away' })), 'June turns away.')
  equal(eventSentence(session, act('june', 'look-at', { to: 'down' })), 'June looks down.')
  equal(eventSentence(session, act('june', 'put-on', { object: 'soaked' })), 'June puts on the soaked.')
  equal(eventSentence(session, act('june', 'enter', { to: 'booth' })), 'June enters the booth by the window.')
  equal(eventSentence(session, { kind: 'line', id: 'l', speaker: 'tom', text: 'Take it.', how: 'quietly' }), 'Tom says quietly: "Take it."')
  equal(eventSentence(session, { kind: 'line', id: 'l', speaker: 'tom', text: 'Take it.', how: '' }), 'Tom says: "Take it."')
  equal(nameOf(session, 'june'), 'June')
  equal(nameOf(session, 'booth'), 'booth by the window')
  equal(nameOf(session, 'her hair'), 'her hair')
  equal(nameOf(session, null), '')
})

test('changedEntities lists entities whose state differs, including ones in only one snapshot', () => {
  const session = makeSession()
  const start = opening(session)
  const end = run(session, start, act('june', 'pick-up', { object: 'cup' })).state
  equal(changedEntities(start, end).sort(), ['cup', 'june'])
  equal(changedEntities(start, start), [])
  equal(changedEntities({ june: start.june }, start).length, Object.keys(start).length - 1)
})

test('worn sentences name only what the framing shows and what no layer hides', () => {
  const outfit = (id: string, name: string) => entity(id, 'object', name)
  const pieces = [outfit('dress', 'emerald dress'), outfit('bra', 'bralette'), outfit('stk', 'stockings'), outfit('kn', 'knickers'), outfit('hl', 'heels')]
  const session = makeSession()
  session.entities.push(...pieces)
  const person = (wearing: string[]) => ({ ...opening(session).june, wearing })
  const all = person(['dress', 'bra', 'stk', 'kn', 'hl'])
  equal(wornSentence(session, all, { framing: 'close' }), 'June wears an emerald dress.')
  equal(wornSentence(session, all, { framing: 'wide' }), 'June wears an emerald dress, stockings and heels.')
  equal(wornSentence(session, all, { framing: 'close', keep: ['stk'] }), 'June wears an emerald dress and stockings.')
  equal(wornSentence(session, person(['bra', 'kn', 'stk', 'hl']), { framing: 'wide' }), 'June wears a bralette, knickers, stockings and heels.')
  // an owner's possessive never reaches a video's words: "<Subject 1> wears <Subject 1>'s raincoat"
  session.entities.push(outfit('coat', "June's mustard-yellow raincoat"), outfit('jeans', "June's grey jeans"))
  equal(wornSentence(session, person(['coat', 'jeans']), { framing: 'wide' }), 'June wears a mustard-yellow raincoat and grey jeans.')
  equal(wornSentence(session, person([]), { framing: 'wide' }), null)
  const said = stateSentences(session, { june: all }, ['june'], [], { framing: 'close' })[0]
  assert(said.includes('wearing an emerald dress') && !said.includes('stockings'))
})

test('a thing taken off and left is said where it is, positively, and a worn one is not', () => {
  const coat = entity('coat', 'outfit', "June's mustard-yellow raincoat")
  const session = makeSession()
  session.entities.push(coat)
  const start = opening(session)
  const hung = { ...start, coat: { ...defaultState(coat), where: { zone: 'counter', on: null } } }
  equal(leftThingSentences(session, hung), ['One mustard-yellow raincoat is at the counter.'])
  const worn = { ...start, june: { ...start.june!, wearing: ['coat'] }, coat: { ...defaultState(coat) } }
  equal(leftThingSentences(session, worn), [])
})

test('an action whose target is a zone ends there: its object when nobody holds it after, with its subject; else its subject', () => {
  const coat = entity('coat', 'outfit', "June's raincoat")
  const session = makeSession()
  session.entities.push(coat)
  const start = opening(session)
  // June comes in to the counter, told in words: she is at the counter after
  const walked = run(session, start, act('june', 'other', { text: 'June comes in from the rain.', to: 'counter' })).state
  equal(walked.june!.where.zone, 'counter')
  // she hangs her raincoat at the booth, told in words: the coat is there, and so is she
  const holding = { ...start, coat: { ...defaultState(coat), heldBy: null, where: { zone: 'counter', on: null } } }
  const hung = run(session, holding, act('june', 'other', { text: 'June hangs her raincoat on a hook.', object: 'coat', to: 'booth' })).state
  equal(hung.coat!.where.zone, 'booth')
  equal(hung.june!.where.zone, 'booth')
  // a thing still held after is not left there; only its holder moves
  const carried = run(session, start, act('june', 'pick-up', { object: 'cup', hand: 'right' }), act('june', 'other', { text: 'June carries the cup over.', object: 'cup', to: 'counter' })).state
  equal(carried.june!.where.zone, 'counter')
  equal(carried.cup!.heldBy?.entity, 'june')
  // a look or a turn toward a zone moves nobody
  const looked = run(session, start, act('june', 'look-at', { to: 'counter' })).state
  equal(looked.june!.where.zone, 'booth')
})

test('a take-off the person keeps holding ends in their hand; a zone named as a place word is said as it is', () => {
  const helmet = entity('helmet', 'outfit', "June's helmet")
  const session = makeSession()
  session.entities.push(helmet)
  const start = { ...opening(session), june: { ...opening(session).june!, wearing: ['helmet'] }, helmet: { ...defaultState(helmet) } }
  const kept = run(session, start, act('june', 'take-off', { object: 'helmet', text: 'June pulls off her helmet and holds it at her side.' })).state
  equal(kept.helmet!.heldBy?.entity, 'june')
  equal(leftThingSentences(session, kept), [])
  const handed = run(session, start, act('june', 'take-off', { object: 'helmet', hand: 'left' })).state
  equal(handed.helmet!.heldBy?.hand, 'left')
  const left = run(session, start, act('june', 'take-off', { object: 'helmet' })).state
  equal(left.helmet!.heldBy, null)
  // a zone whose name opens with a place word
  const place = session.entities.find((one) => one.id === 'diner')!
  place.zones.push({ id: 'outside', name: 'Outside the roller door', description: '', x: 0, y: 0 })
  const out = { ...start, june: { ...start.june!, where: { zone: 'outside', on: null } } }
  const said = stateSentences(session, out, ['june'])[0]!
  assert(said.startsWith('June stands outside the roller door') && !/at the outside/.test(said), said)
})

test('free facing and gaze words that open with a place word are said as they are', () => {
  const session = makeSession()
  const start = opening(session)
  const turned = { ...start, june: { ...start.june!, facing: { toward: 'into the kitchen' }, gaze: 'out of the window' } }
  const said = stateSentences(session, turned, ['june'])[0]!
  assert(said.includes('facing into the kitchen') && said.includes('looking out of the window') && !/the into|at out/.test(said), said)
})

test('someone facing a thing that is with someone at another zone faces them; the rules warn with the fix', () => {
  const bicycle = entity('bike', 'object', "Tom's blue bicycle")
  const session = makeSession([scene('s1', {
    present: ['june', 'tom', 'bike'],
    start: {
      june: { where: { zone: 'booth', on: null }, posture: 'crouching', facing: { toward: "the rear wheel of Tom's blue bicycle" } },
      tom: { where: { zone: 'counter', on: null }, hands: { left: { action: 'holding', target: 'bike' }, right: { action: 'free', target: null } } },
    },
  } as never)])
  session.entities.push(bicycle)
  const { state, problems } = sceneStart(session, 's1', null)
  const said = stateSentences(session, state, ['june'])[0]!
  assert(said.includes('facing Tom') && !/rear wheel/.test(said), said)
  const warned = problems.find((one) => /June faces the rear wheel of Tom's blue bicycle, but/.test(one.message))
  assert(warned && warned.level === 'warning' && /with Tom at the counter/.test(warned.message) && /set_start/.test(warned.fix), JSON.stringify(problems))
  // at her own zone, or naming nothing of the script: the words stay
  const near = { ...state, bike: { ...state.bike!, heldBy: null, where: { zone: 'booth', on: null } }, tom: { ...state.tom!, hands: { left: { action: 'free' as const, target: null }, right: { action: 'free' as const, target: null } } } }
  assert(stateSentences(session, near, ['june'])[0]!.includes("facing the rear wheel of Tom's blue bicycle"))
  const plain = { ...state, june: { ...state.june!, facing: { toward: 'into the kitchen' } } }
  assert(stateSentences(session, plain, ['june'])[0]!.includes('facing into the kitchen'))
})
