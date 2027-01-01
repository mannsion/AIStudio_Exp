import { test } from 'bun:test'
import { driveFlags, driveNext, driveNote, endlessAsked, JOB_TRIES, MORE_SHOTS_TRIES, shortOfAsked, stoppedByUser } from '../../src/plugins/video/scripts/domain/drive.ts'
import { deriveScript } from '../../src/plugins/video/scripts/domain/derive.ts'
import { newEntity, newScene, newSession, newShot } from '../../src/plugins/video/scripts/domain/defaults.ts'
import type { Drive, ScriptsItem, ScriptsSession } from '../../src/plugins/video/scripts/contracts/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

let counter = 0
const nextId = () => `id${++counter}`
const none = () => false

const base = (over: Partial<ScriptsSession> = {}): ScriptsSession => ({ ...withMedium(newSession({ id: 's', name: 'Test', now: 1, preset: 'draft', imageEngine: 'qwen-image' })), ...over })
const withMedium = (session: ScriptsSession): ScriptsSession => ({ ...session, story: { ...session.story, medium: 'realistic photograph' } })
/** The same script with its checks on: every scene drawing and take looked at and judged. */
const checked = (session: ScriptsSession): ScriptsSession => ({ ...session, settings: { ...session.settings, checks: true } })
const driving = (session: ScriptsSession, over: Partial<Drive> = {}): ScriptsSession =>
  ({ ...session, drive: { goal: 'make it', until: 'takes', scenes: null, startedAt: 1, halted: null, ...over } })

/** A character with a card, a place with a card, one scene with both and one shot where June says one word. */
function story(over: { card?: string } = {}): ScriptsSession {
  const june = newEntity({ id: 'june', kind: 'character', name: 'June', now: 1, card: over.card ?? 'A woman in her thirties, short dark hair.' }, nextId)
  const diner = newEntity({ id: 'diner', kind: 'place', name: 'Diner', now: 1, card: 'A narrow diner with a long counter.' }, nextId)
  const scene = newScene({ id: 'sc1', title: 'Night shift', now: 1, place: 'diner', present: ['june'] })
  // set to References, so these tests start from the references alone; a shot left on auto starts from its composed first frame
  const shot = { ...newShot({ id: 'sh1', scene: 'sc1', now: 1 }), model: 'references' as const, seconds: 4, events: [{ kind: 'line' as const, id: 'e1', speaker: 'june', text: 'Evening.', how: 'quietly' }] }
  return base({ entities: [june, diner], scenes: [scene], shots: [shot] })
}

/** A full take of scene 1 where June talks the whole way through: too long to fold into the shot before it. */
const longLine = (id: string) => ({ ...newShot({ id, scene: 'sc1', now: 1 }), model: 'references' as const, seconds: 13.6, events: [{ kind: 'line' as const, id: `${id}-e`, speaker: 'june', text: 'Evening. I came straight here from the station in the rain, and I have been waiting by that door for an hour, so tell me now what you want.', how: 'quietly' }] })

/** A shot of scene 1 where June says one word: something happens in it, in the shortest take. */
const shotWithEvent = (id: string) => ({ ...newShot({ id, scene: 'sc1', now: 1 }), model: 'references' as const, seconds: 4, events: [{ kind: 'line' as const, id: `${id}-e`, speaker: 'june', text: 'Evening.', how: 'quietly' }] })

const item = (id: string, over: Partial<ScriptsItem>): ScriptsItem => ({
  id, kind: 'drawing', state: 'ready', label: id, rev: 1, error: null, media: null,
  for: { entity: null, appearance: null, drawing: null, view: null, shot: null, role: null },
  recipe: null, inputs: [], key: null, createdAt: 1, updatedAt: 1, ...over,
})

/** Every drawing the first shot needs, made and (when `approved`) approved. */
function drawn(session: ScriptsSession, approved: boolean): { session: ScriptsSession; items: ScriptsItem[] } {
  const items: ScriptsItem[] = []
  const entities = session.entities.map((entity) => ({
    ...entity,
    appearances: entity.appearances.map((appearance) => ({
      ...appearance,
      drawings: appearance.drawings.map((drawing) => {
        const id = `d-${drawing.id}`
        items.push(item(id, { for: { entity: entity.id, appearance: appearance.id, drawing: drawing.id, view: drawing.view, shot: null, role: null } }))
        return { ...drawing, item: id, approved }
      }),
    })),
  }))
  return { session: { ...session, entities }, items }
}

const shotRef = (shot: string) => ({ entity: null, appearance: null, drawing: null, view: null, shot, role: null })
const takeOf = (id: string, shot: string, key: string, over: Partial<ScriptsItem> = {}) => item(id, { kind: 'take', state: 'ready', key, for: shotRef(shot), ...over })

test('a halted drive has no next step and the note says what halted', () => {
  const session = driving(story(), { halted: 'the render failed' })
  assert(driveNext(session, [], none) === null)
  assert(driveNote(session, [], none)?.includes('the render failed'))
})

test('no scenes: plan, build the World, add a scene; a scene without shots: add shots; all of it is Bit\'s', () => {
  const empty = driving(base())
  const plan = driveNext(empty, [], none)
  assert(plan?.tools.join() === 'plan' && plan.act.kind === 'bit')
  const planned = driving(base({ memory: { plan: [{ id: 'p1', text: 'Write the World', done: false }], notes: [], outline: [{ id: 'o1', title: 'Night shift', what: 'June waits.' }] } }))
  assert(driveNext(planned, [], none)?.tools.join() === 'add_entity')
  const june = newEntity({ id: 'june', kind: 'character', name: 'June', now: 1, card: 'A woman.' }, nextId)
  assert(driveNext({ ...planned, entities: [june] }, [], none)?.tools.join() === 'add_scene')
  const bare = driving({ ...story(), shots: [] })
  const step = driveNext(bare, [], none)
  assert(step?.scope === 'story' && step.tools.join() === 'add_shot' && step.act.kind === 'bit')
  assert(driveNote(bare, [], none)?.includes('add_shot'), 'Bit\'s note names his step')
})

test('a shot with nothing happening in it gets its events before anything is drawn for it', () => {
  const session = story()
  const empty = driving({ ...session, shots: session.shots.map((shot) => ({ ...shot, events: [] })) })
  const step = driveNext(empty, [], none)
  assert(step?.scope === 'story' && step.tools.join() === 'set_events' && step.hint.startsWith('set_events(shot=1'), JSON.stringify(step))
})

test('an empty card is written before any drawing', () => {
  const step = driveNext(driving(story({ card: '' })), [], none)
  assert(step?.scope === 'world' && step.tools.join() === 'set_entity' && step.hint.includes('June'))
})

test('a drive that stops at the story does not go on to the World', () => {
  assert(driveNext(driving(story({ card: '' }), { until: 'story' }), [], none) === null)
})

test('the code draws only the views a shot needs, the front first, and no reference sheet up front', () => {
  const session = driving(story())
  const first = driveNext(session, [], none)
  assert(first?.act.kind === 'draw' && first.act.entity === 'june' && first.act.view === 'front', JSON.stringify(first))
  assert(driveNote(session, [], none) === null, 'a code step is not Bit\'s')
  // June's front queued: the place's plate is drawn meanwhile, then the drive waits for both
  const june = session.entities[0]!
  const front = june.appearances[0]!.drawings.find((drawing) => drawing.view === 'front')!
  const withFront = (state: ScriptsItem['state']) => {
    const entities = session.entities.map((entity) => entity.id !== 'june' ? entity : { ...entity, appearances: entity.appearances.map((look) => ({ ...look, drawings: look.drawings.map((drawing) => drawing.id === front.id ? { ...drawing, item: 'df' } : drawing) })) })
    return { session: { ...session, entities }, items: [item('df', { state, for: { entity: 'june', appearance: june.appearances[0]!.id, drawing: front.id, view: 'front', shot: null, role: null } })] }
  }
  const queued = withFront('queued')
  const place = driveNext(queued.session, queued.items, none)
  assert(place?.act.kind === 'draw' && place.act.entity === 'diner' && place.act.view === 'wide', JSON.stringify(place))
  // a close-up needs the face too: drawn only once the front is drawn, as an edit of it
  const close = (made: { session: ScriptsSession; items: ScriptsItem[] }) => ({ ...made, session: { ...made.session, shots: made.session.shots.map((shot) => ({ ...shot, camera: { ...shot.camera, framing: 'close' as const } })) } })
  const waiting = close(queued)
  const steps = driveNext(waiting.session, waiting.items, none)
  assert(steps?.act.kind === 'draw' && steps.act.entity === 'diner', 'while the front is drawn, the face waits for it: ' + JSON.stringify(steps))
  const ready = close(withFront('ready'))
  const face = driveNext(ready.session, ready.items, none)
  assert(face?.act.kind === 'draw' && face.act.entity === 'june' && face.act.view === 'face', JSON.stringify(face))
  const sheet = [face, place, first].some((step) => step?.tools.includes('draw_sheet'))
  assert(!sheet, 'no reference sheet is drawn by the drive')
})

test('drawn drawings go straight on to the take, which the code renders', () => {
  const made = drawn(story(), false)
  const step = driveNext(driving(made.session), made.items, none)
  assert(step?.act.kind === 'render' && step.act.shot === 'sh1' && step.scope === 'takes', JSON.stringify(step))
})

test('checks off: a running take is waited for on its completion, and a ready take is done unjudged', () => {
  const made = drawn(story(), true)
  const session = driving(made.session)
  const key = deriveScript(session, made.items).get('sh1')!.key
  const running = driveNext(session, [...made.items, takeOf('t1', 'sh1', key, { state: 'running' })], none)
  assert(running?.act.kind === 'wait' && running.act.items.join() === 't1', JSON.stringify(running))
  assert(driveNext(driving(made.session, { shots: ['sh1'] }), [...made.items, takeOf('t1', 'sh1', key)], none) === null, 'an unchecked take is done')
  const old = driveNext(session, [...made.items, takeOf('t1', 'sh1', 'old')], none)
  assert(old?.act.kind === 'render', JSON.stringify(old))
})

test('a take that failed once is rendered again; failed JOB_TRIES times it goes to Bit with the engine\'s reason', () => {
  const made = drawn(story(), true)
  const session = driving(made.session)
  const key = deriveScript(session, made.items).get('sh1')!.key
  const failed = (id: string) => takeOf(id, 'sh1', key, { state: 'failed', error: 'out of memory', createdAt: 5 })
  assert(driveNext(session, [...made.items, failed('t1')], none)?.act.kind === 'render')
  const twice = Array.from({ length: JOB_TRIES }, (_, at) => failed(`t${at + 1}`))
  const fix = driveNext(session, [...made.items, ...twice], none)
  assert(fix?.act.kind === 'bit' && fix.step.includes('out of memory') && fix.step.startsWith('fix'), JSON.stringify(fix))
  assert(driveNext(session, [...made.items, ...twice], none, { failedSince: 10 })?.act.kind === 'render', 'after Bit\'s fix the take gets its tries again')
})

test('warnings never stop the drive: a rushed shot is rendered as it is', () => {
  const made = drawn(story(), true)
  const rushed = { ...made.session, shots: made.session.shots.map((shot) => ({ ...shot, seconds: 4, events: [{ kind: 'line' as const, id: 'e1', speaker: 'june', text: 'Evening. I came straight here from the station in the rain, and I have been waiting by that door for an hour, so tell me now.', how: 'quietly' }] })) }
  const derived = deriveScript(rushed, made.items).get('sh1')!
  assert(derived.problems.some((problem) => problem.code === 'pacing'), 'the shot is warned')
  assert(driveNext(driving(rushed), made.items, none)?.act.kind === 'render')
})

test('past the until scope the drive is done and Bit gets no note', () => {
  const made = drawn(story(), true)
  const session = driving(made.session, { until: 'drawings' })
  assert(driveNext(session, made.items, none) === null)
  assert(driveNote(session, made.items, none) === null)
  assert(driveNote(base(), [], none) === null)
})

test('a drive for one shot draws and renders only that shot', () => {
  const made = drawn(story(), true)
  const two = { ...made.session, shots: [...made.session.shots, shotWithEvent('sh2')] }
  const key = deriveScript(two, made.items).get('sh1')!.key
  const take = takeOf('t1', 'sh1', key)
  assert(driveNext(driving(two, { shots: ['sh1'] }), [...made.items, take], none) === null, 'shot 1 is done, and shot 2 is not the drive\'s')
  assert(driveNext(driving(two), [...made.items, take], none)?.shot === 'sh2', 'without shots the drive goes on to shot 2')
})

test('while a take renders the drive starts the next shot\'s work, and a continued shot waits for the take before it', () => {
  const made = drawn(story(), true)
  const two = { ...made.session, shots: [...made.session.shots, longLine('sh2')] }
  const key = deriveScript(two, made.items).get('sh1')!.key
  const ahead = driveNext(driving(two), [...made.items, takeOf('t1', 'sh1', key, { state: 'running' })], none)
  assert(ahead?.act.kind === 'render' && ahead.act.shot === 'sh2', 'a fresh shot renders in line: ' + JSON.stringify(ahead))
  const continuous = { ...two, settings: { ...two.settings, flow: 'continuous' as const } }
  const waits = driveNext(driving(continuous), [...made.items, takeOf('t1', 'sh1', deriveScript(continuous, made.items).get('sh1')!.key, { state: 'running' })], none)
  assert(waits?.act.kind === 'wait', JSON.stringify(waits))
})

test('a continuous script renders one take at a time, each shot continuing the take before it, with no last frame', () => {
  const made = drawn(story(), true)
  const two = { ...made.session, settings: { ...made.session.settings, flow: 'continuous' as const }, shots: [...made.session.shots, longLine('sh2')] }
  const key = deriveScript(two, made.items).get('sh1')!.key
  const session = driving(two)
  const first = driveNext(session, made.items, none)
  assert(first?.shot === 'sh1' && first.act.kind === 'render', JSON.stringify(first))
  const chosen = { ...two, shots: two.shots.map((shot) => shot.id === 'sh1' ? { ...shot, chosenTake: 't1' } : shot) }
  const derived = deriveScript(chosen, [...made.items, takeOf('t1', 'sh1', key)]).get('sh2')!
  assert(!derived.wantsLast, 'a continuous script composes no last frame')
  const next = driveNext(driving(chosen), [...made.items, takeOf('t1', 'sh1', key)], none)
  assert(next?.shot === 'sh2' && next.act.kind === 'render', JSON.stringify(next))
})

test('a drive for shot 2 alone asks Bit to render shot 1 first when shot 1 has no take', () => {
  const made = drawn(story(), true)
  const two = { ...made.session, settings: { ...made.session.settings, flow: 'continuous' as const }, shots: [...made.session.shots, longLine('sh2')] }
  const step = driveNext(driving(two, { shots: ['sh2'] }), made.items, none)
  assert(step?.scope === 'takes' && step.act.kind === 'bit' && step.hint === 'render(shots=[1])', JSON.stringify(step))
})

test('checks on: a ready chosen take with no check is looked at and judged by Bit', () => {
  const made = drawn(story(), true)
  const session = driving(checked(made.session))
  const key = deriveScript(session, made.items).get('sh1')!.key
  const step = driveNext(session, [...made.items, takeOf('t1', 'sh1', key)], none)
  assert(step?.act.kind === 'bit' && step.tools.join() === 'look,judge' && step.hint.includes('what="take"'), JSON.stringify(step))
})

test('checks on: a bad take is rendered again by the code, and after CHECK_TRIES remakes Bit fixes the words', () => {
  const made = drawn(story(), true)
  const session = driving(checked(made.session))
  const key = deriveScript(session, made.items).get('sh1')!.key
  const bad = { by: 'model' as const, ok: false, problems: ['a second woman'], at: 1 }
  const take = (id: string) => takeOf(id, 'sh1', key, { check: bad })
  const once = driveNext(session, [...made.items, take('t1')], none)
  assert(once?.act.kind === 'render' && once.step.includes('a second woman'), JSON.stringify(once))
  const thrice = driveNext(session, [...made.items, take('t1'), take('t2'), take('t3')], none)
  assert(thrice?.act.kind === 'bit' && thrice.tools.join() === 'set_events,compose_frame,render' && thrice.step.includes('failed its check'), JSON.stringify(thrice))
  assert(driveNext(driving(made.session, { shots: ['sh1'] }), [...made.items, take('t1')], none) === null, 'checks off: a verdict does not matter')
})

/** A two-shot script whose takes are chosen, for the film step (checked when `ok`). */
function finished(extra: ScriptsItem[] = [], chosen: Record<string, string> = { sh1: 't1', sh2: 't2' }, check: ScriptsItem['check'] = null) {
  const made = drawn(story(), true)
  const two = { ...made.session, shots: [...made.session.shots, shotWithEvent('sh2')].map((shot) => ({ ...shot, chosenTake: chosen[shot.id] ?? null })) }
  const derived = deriveScript(two, made.items)
  const take = (id: string, shot: string) => takeOf(id, shot, derived.get(shot)!.key, { check })
  return { session: driving(two), items: [...made.items, take('t1', 'sh1'), take('t2', 'sh2'), ...extra] }
}

test('checks off: chosen takes go straight to the film, stitched by the code, and a running film waits', () => {
  const plain = finished()
  assert(driveNext(plain.session, plain.items, none)?.act.kind === 'stitch', JSON.stringify(driveNext(plain.session, plain.items, none)))
  const film = item('fi1', { kind: 'film', state: 'running' })
  assert(driveNext(plain.session, [...plain.items, film], none)?.act.kind === 'wait')
  const unchecked = { ...plain, session: checked(plain.session) }
  assert(driveNext(unchecked.session, unchecked.items, none)?.tools.join() === 'look,judge', 'checks on: unchecked takes are judged before the film')
})

test('a drive over some shots makes no film step', () => {
  const plain = finished()
  assert(driveNext({ ...plain.session, drive: { ...plain.session.drive!, shots: ['sh1'] } }, plain.items, none) === null)
})

test('a drive that keeps going asks Bit for the next scene once the film is made', () => {
  const plain = finished()
  const takes = plain.items.filter((one) => one.kind === 'take')
  const film = item('fi1', { kind: 'film', state: 'ready', recipe: { takes: takes.map((take) => ({ shot: take.for.shot, item: take.id, rev: take.rev })) } })
  const endless = { ...plain.session, drive: { ...plain.session.drive!, endless: true } }
  const next = driveNext(endless, [...plain.items, film], none)
  assert(next?.act.kind === 'bit' && next.step.startsWith('write scene 2') && next.tools.includes('add_scene'), JSON.stringify(next))
  assert(driveNext(plain.session, [...plain.items, film], none) === null, 'a drive that does not keep going is done')
})

const act = (id: string, text: string): ScriptsSession['shots'][number]['events'][number] =>
  ({ kind: 'action', id, subject: 'june', verb: 'other', object: null, to: null, hand: null, text, changes: null })
const frameOf = (id: string, shot: string, role: 'first' | 'last', over: Partial<ScriptsItem> = {}) =>
  item(id, { kind: 'frame', label: `Frame ${id}`, for: { ...shotRef(shot), role }, ...over })
const good = { by: 'model' as const, ok: true, problems: [], at: 1 }

/** One 6 s shot of two actions on frames (what they take in real time): a first frame and, since it ends elsewhere, a last frame. */
function twoActions() {
  const made = drawn(story(), true)
  const shots = made.session.shots.map((shot) => ({ ...shot, seconds: 6, model: 'frames' as const, events: [act('e1', 'June looks up from the counter.'), act('e2', 'June walks to the door.')] }))
  return { session: driving({ ...made.session, shots }), items: made.items }
}

test('checks off: a fresh two-action shot goes first frame, last frame, render, all by the code', () => {
  const { session, items } = twoActions()
  const first = driveNext(session, items, none)
  assert(first?.act.kind === 'frame' && first.act.role === 'first', JSON.stringify(first))
  const f1 = frameOf('f1', 'sh1', 'first')
  const last = driveNext(session, [...items, f1], none)
  assert(last?.act.kind === 'frame' && last.act.role === 'last', JSON.stringify(last))
  assert(driveNext(session, [...items, f1, frameOf('f2', 'sh1', 'last', { state: 'running' })], none)?.act.kind === 'wait', 'a running last frame waits')
  const render = driveNext(session, [...items, f1, frameOf('f2', 'sh1', 'last')], none)
  assert(render?.act.kind === 'render', JSON.stringify(render))
})

test('checks on: a fresh two-action shot goes first frame, judge, last frame, judge, render', () => {
  const plain = twoActions()
  const session = checked(plain.session)
  const items = plain.items
  const derived = deriveScript(session, items).get('sh1')!
  assert(derived.wantsFrame && derived.wantsLast, 'the shot wants both frames')
  const f1 = frameOf('f1', 'sh1', 'first')
  assert(driveNext(session, [...items, f1], none)?.tools.join() === 'look,judge')
  const f1ok = { ...f1, check: good }
  const last = driveNext(session, [...items, f1ok], none)
  assert(last?.act.kind === 'frame' && last.hint === 'compose_frame(shot=1, role="last")', JSON.stringify(last))
  const f2 = frameOf('f2', 'sh1', 'last')
  const judgeLast = driveNext(session, [...items, f1ok, f2], none)
  assert(judgeLast?.tools.join() === 'look,judge' && judgeLast.hint.includes('item="Frame f2"'), JSON.stringify(judgeLast))
  assert(driveNext(session, [...items, f1ok, { ...f2, check: good }], none)?.act.kind === 'render')
})

test('checks on: a bad last frame is composed again with the first problem as the instruction', () => {
  const { session, items } = twoActions()
  const f1 = frameOf('f1', 'sh1', 'first', { check: good })
  const bad = frameOf('f2', 'sh1', 'last', { check: { by: 'model', ok: false, problems: ['two heads'], at: 1 } })
  const step = driveNext(checked(session), [...items, f1, bad], none)
  assert(step?.act.kind === 'frame' && step.act.instruction === 'two heads' && step.hint === 'compose_frame(shot=1, role="last", instruction="two heads")', JSON.stringify(step))
})

test('a shot that does not continue a take starts from its composed first frame; a continued one does not', () => {
  const made = drawn(story(), true)
  const auto = { ...made.session, settings: { ...made.session.settings, flow: 'continuous' as const }, shots: [{ ...made.session.shots[0]!, model: 'auto' as const }, { ...longLine('sh2'), model: 'auto' as const }] }
  const derived = deriveScript(auto, made.items)
  assert(derived.get('sh1')!.wantsFrame && !derived.get('sh2')!.wantsFrame, 'the scene\'s first wants its frame, the continued one does not')
  const step = driveNext(driving(auto), made.items, none)
  assert(step?.act.kind === 'frame' && step.act.shot === 'sh1' && step.act.role === 'first', JSON.stringify(step))
  const fresh = { ...auto, shots: auto.shots.map((shot) => shot.id === 'sh2' ? { ...shot, fresh: true } : shot) }
  assert(deriveScript(fresh, made.items).get('sh2')!.wantsFrame, 'a shot set fresh gets its own first frame')
})

test('a drive over a scene ends with the film stitched, unless it was asked for the takes alone', () => {
  const plain = finished()
  const scene = { ...plain.session, drive: { ...plain.session.drive!, scenes: ['sc1'] } }
  assert(driveNext(scene, plain.items, none)?.act.kind === 'stitch', JSON.stringify(driveNext(scene, plain.items, none)))
  const takesOnly = { ...plain.session, drive: { ...plain.session.drive!, noFilm: true } }
  assert(driveNext(takesOnly, plain.items, none) === null)
  const takes = plain.items.filter((one) => one.kind === 'take')
  const film = item('fi1', { kind: 'film', state: 'ready', recipe: { takes: takes.map((take) => ({ shot: take.for.shot, item: take.id, rev: take.rev })) } })
  assert(driveNext(scene, [...plain.items, film], none) === null, 'a film of these takes is the end')
})

test('while a shot\'s frame is being made nothing ahead starts beside it; once its take renders the next shot\'s work starts', () => {
  const made = drawn(story(), true)
  const two = { ...made.session, shots: [{ ...made.session.shots[0]!, model: 'auto' as const }, shotWithEvent('sh2')] }
  const frame = item('f1', { kind: 'frame', state: 'running', for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh1', role: 'first' } })
  const waiting = driveNext(driving(two), [...made.items, frame], none)
  assert(waiting?.act.kind === 'wait' && waiting.shot === 'sh1', 'the frame first, nothing ahead: ' + JSON.stringify(waiting))
  const ready = { ...frame, state: 'ready' as const }
  const key = deriveScript(two, [...made.items, ready]).get('sh1')!.key
  const rendering = item('t1', { kind: 'take', state: 'running', key, for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh1', role: null } })
  const ahead = driveNext(driving(two), [...made.items, ready, rendering], none)
  assert(ahead?.act.kind === 'render' && ahead.shot === 'sh2', JSON.stringify(ahead))
})

test('a take whose last frame shows too many people gets up to two more tries, the best of three kept and flagged', () => {
  const made = drawn(story(), true)
  const session = driving(made.session)
  const key = deriveScript(session, made.items).get('sh1')!.key
  const counted = (people: number, ok: boolean) => ({ by: 'rules' as const, ok, problems: [ok ? '' : `1 person expected, ${people} people found`], at: 1, rules: { ok, problems: [] }, signals: { frames: 1, counted: 1, people: [people], expected: { min: 1, max: 1, partial: false } } })
  const take = (id: string, people: number, at: number) => takeOf(id, 'sh1', key, { check: counted(people, people <= 1), createdAt: at })
  const chose = (id: string) => ({ ...made.session, shots: made.session.shots.map((shot) => ({ ...shot, chosenTake: id })) })
  const once = driveNext(driving(made.session, { shots: ['sh1'] }), [...made.items, take('t1', 2, 1)], none)
  assert(once?.act.kind === 'render' && once.step.includes('second try: its last frame shows 2 people where 1 fits'), JSON.stringify(once))
  const third = driveNext(driving(chose('t2'), { shots: ['sh1'] }), [...made.items, take('t1', 2, 1), take('t2', 3, 2)], none)
  assert(third?.act.kind === 'render' && third.step.includes('third and last try: its last frame shows 2 people where 1 fits'), JSON.stringify(third))
  // a second take that fixes it is kept, no third
  assert(driveNext(driving(chose('t2'), { shots: ['sh1'] }), [...made.items, take('t1', 2, 1), take('t2', 1, 2)], none) === null)
  // after the third, the best of three is the shot's take; never a fourth
  const best = driveNext(driving(chose('t3'), { shots: ['sh1'] }), [...made.items, take('t1', 2, 1), take('t2', 3, 2), take('t3', 3, 3)], none)
  assert(best?.act.kind === 'choose' && best.act.take === 't1', JSON.stringify(best))
  const kept = chose('t1')
  const all = [...made.items, take('t1', 2, 1), take('t2', 3, 2), take('t3', 3, 3)]
  assert(driveNext(driving(kept, { shots: ['sh1'] }), all, none) === null, 'no fourth render')
  const flags = driveFlags(kept, all)
  assert(flags.some((one) => /scene 1 shot 1: 2 people where 1 fits, in all three takes/.test(one)), JSON.stringify(flags))
})

test('a wide take whose last frame lost someone is rendered once more; a medium one is only noted', () => {
  const made = drawn(story(), true)
  const wide = { ...made.session, shots: made.session.shots.map((shot) => ({ ...shot, camera: { ...shot.camera, framing: 'wide' as const } })) }
  const key = deriveScript(wide, made.items).get('sh1')!.key
  const short = { by: 'rules' as const, ok: true, problems: ['only noted'], at: 1, rules: { ok: true, problems: [] }, signals: { frames: 1, counted: 1, people: [0], expected: { min: 1, max: 1, partial: false } } }
  const first = takeOf('t1', 'sh1', key, { check: short })
  const once = driveNext(driving(wide, { shots: ['sh1'] }), [...made.items, first], none)
  assert(once?.act.kind === 'render' && once.step.includes('its last frame shows 0 people where 1 is expected'), JSON.stringify(once))
  const wideChose = { ...wide, shots: wide.shots.map((shot) => ({ ...shot, chosenTake: 't2' })) }
  assert(driveNext(driving(wideChose, { shots: ['sh1'] }), [...made.items, first, takeOf('t2', 'sh1', key, { check: short, createdAt: 2 })], none) === null, 'never twice')
  const medium = { ...wide, shots: wide.shots.map((shot) => ({ ...shot, camera: { ...shot.camera, framing: 'medium' as const } })) }
  const mediumKey = deriveScript(medium, made.items).get('sh1')!.key
  assert(driveNext(driving(medium, { shots: ['sh1'] }), [...made.items, takeOf('t1', 'sh1', mediumKey, { check: short })], none) === null, 'a medium shot is only noted')
})

test('after the extra render the better take is the shot\'s take; a moving camera\'s short end is only noted', () => {
  const made = drawn(story(), true)
  const wide = { ...made.session, shots: made.session.shots.map((shot) => ({ ...shot, camera: { ...shot.camera, framing: 'wide' as const }, chosenTake: 't2' })) }
  const key = deriveScript(wide, made.items).get('sh1')!.key
  const signals = (people: number) => ({ frames: 1, counted: 1, people: [people], expected: { min: 2, max: 2, partial: false } })
  const short = takeOf('t1', 'sh1', key, { check: { by: 'rules', ok: true, problems: ['only noted'], at: 1, rules: { ok: true, problems: [] }, signals: signals(1) } })
  const over = takeOf('t2', 'sh1', key, { createdAt: 2, check: { by: 'rules', ok: false, problems: ['3 found'], at: 2, rules: { ok: false, problems: [] }, signals: signals(3) } })
  const step = driveNext(driving(wide, { shots: ['sh1'] }), [...made.items, short, over], none)
  assert(step?.act.kind === 'choose' && step.act.take === 't1' && /newer take: its last frame shows 3 people where 2 fit; the earlier take stays/.test(step.act.reason), JSON.stringify(step))
  // a camera that moves ends on its own framing: a short end is only noted
  const moving = { ...wide, shots: wide.shots.map((shot) => ({ ...shot, chosenTake: 't1', camera: { ...shot.camera, move: 'push-in' as const } })) }
  const movingKey = deriveScript(moving, made.items).get('sh1')!.key
  assert(driveNext(driving(moving, { shots: ['sh1'] }), [...made.items, { ...short, key: movingKey }], none) === null)
})

test('a drive keeps going only on the user\'s own words, and never when they say to stop', () => {
  assert(endlessAsked(['Make the story and keep going until I stop you']))
  assert(endlessAsked(['Tell it scene after scene']))
  assert(!endlessAsked(['Write and make these two scenes, then stop: no more scenes after them.', 'keep going']))
  assert(!endlessAsked(['Make the diner story']))
  assert(!endlessAsked(['Keep going, but only these three scenes']))
})

test('a whole-script drive plans the outline first; a drive over some scenes or shots does not ask for it', () => {
  const planOnly = { plan: [{ id: 'p1', text: 'Write the World', done: false }], notes: [] }
  const whole = driveNext(driving(base({ memory: planOnly })), [], none)
  assert(whole?.tools.join() === 'plan' && whole.hint.includes('scenes='), JSON.stringify(whole))
  const asked = driveNext(driving(base({ memory: { ...planOnly, asked: { scenes: 8, shots: null, seconds: null, words: '8 scenes' } } })), [], none)
  assert(asked?.step.includes('all 8 scenes'), JSON.stringify(asked))
  // one shot asked before the script exists: the story is planned as before, with no outline required
  assert(driveNext(driving(base({ memory: planOnly }), { shotNumbers: [1] }), [], none)?.tools.join() === 'add_entity')
})

test('every outlined scene is written, in order, before anything is drawn; a script without an outline behaves as before', () => {
  const outline = [{ id: 'o1', title: 'Night shift', what: 'June waits.' }, { id: 'o2', title: 'The call', what: 'The phone rings.' }, { id: 'o3', title: 'Dawn', what: 'She leaves.' }]
  const written = drawn(story(), true)
  const session = driving({ ...written.session, memory: { plan: [], notes: [], outline } })
  const next = driveNext(session, written.items, none)
  assert(next?.act.kind === 'bit' && next.step.startsWith('write scene 2 of 3, "The call": The phone rings.') && next.tools.join() === 'add_scene,add_shot', JSON.stringify(next))
  // a drive over scene 1 alone makes it
  assert(driveNext(driving({ ...written.session, memory: { plan: [], notes: [], outline } }, { scenes: ['sc1'] }), written.items, none)?.act.kind === 'render')
  // no outline: as today
  assert(driveNext(driving(written.session), written.items, none)?.act.kind === 'render')
  // the first scene of an outline is named when it is added
  const june = newEntity({ id: 'june', kind: 'character', name: 'June', now: 1, card: 'A woman.' }, nextId)
  const first = driveNext(driving(base({ entities: [june], memory: { plan: [{ id: 'p', text: 'x', done: false }], notes: [], outline } })), [], none)
  assert(first?.step.includes('scene 1 of 3, "Night shift"') && first.hint.includes('title="Night shift"'), JSON.stringify(first))
})

test('shorter than asked: Bit is asked for more shots at most twice, then the drive goes on and the flags say what is short', () => {
  const made = drawn(story(), true)
  const memory = { plan: [], notes: [], asked: { scenes: null, shots: 6, seconds: 60, words: '6 shots, a minute' } }
  const session = driving({ ...made.session, memory })
  const short = shortOfAsked(session)
  assert(short.length === 2 && short[0] === 'the script has 1 shot; you asked for 6' && short[1] === 'the script runs 4 s; you asked for 60 s', JSON.stringify(short))
  const ask = driveNext(session, made.items, none)
  assert(ask?.act.kind === 'bit' && ask.act.more === true && ask.tools.includes('add_shot') && ask.step.includes('you asked for 6'), JSON.stringify(ask))
  const after = driving({ ...made.session, memory }, { more: MORE_SHOTS_TRIES })
  assert(driveNext(after, made.items, none)?.act.kind === 'render', 'after two asks the drive goes on')
  assert(driveFlags(after, made.items).some((flag) => flag === 'The script runs 4 s; you asked for 60 s'), JSON.stringify(driveFlags(after, made.items)))
  // within 90% of the time asked is enough
  assert(shortOfAsked({ shots: made.session.shots, memory: { plan: [], notes: [], asked: { scenes: null, shots: null, seconds: 4.4, words: '' } } }).length === 0)
  // a drive over one shot never asks for more
  assert(driveNext(driving({ ...made.session, memory }, { shots: ['sh1'] }), made.items, none)?.act.kind === 'render')
})

test('a take the user stopped while the drive made it halts the drive with the reason; a restart\'s leftover is made again', () => {
  const made = drawn(story(), true)
  const session = driving(made.session, { startedAt: 5 })
  const key = deriveScript(session, made.items).get('sh1')!.key
  const stopped = takeOf('t1', 'sh1', key, { state: 'cancelled', createdAt: 6, updatedAt: 7 })
  const halt = driveNext(session, [...made.items, stopped], none)
  assert(halt?.act.kind === 'halt' && halt.act.reason === 'You stopped shot 1\'s take.', JSON.stringify(halt))
  assert(stoppedByUser(session, [...made.items, stopped], deriveScript(session, made.items), 5) === 'You stopped shot 1\'s take.')
  // stopped before this drive started ("Go on" starts it again from now): made again
  assert(driveNext(driving(made.session, { startedAt: 10 }), [...made.items, stopped], none)?.act.kind === 'render')
  // a newer take of the shot replaces the stopped one
  assert(driveNext(session, [...made.items, stopped, takeOf('t2', 'sh1', key, { createdAt: 8 })], none) === null)
  // a restart's leftover is failed, never cancelled: rendered again as today
  const lost = takeOf('t1', 'sh1', key, { state: 'failed', error: 'Interrupted: nothing is making it.', createdAt: 6, updatedAt: 7 })
  assert(driveNext(session, [...made.items, lost], none)?.act.kind === 'render')
  // a take stopped with its shot removed is no stop of the user's
  const gone = takeOf('t9', 'sh-gone', key, { state: 'cancelled', createdAt: 6, updatedAt: 7 })
  assert(driveNext(session, [...made.items, gone], none)?.act.kind === 'render')
})
