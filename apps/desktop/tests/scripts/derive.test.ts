import { test } from 'bun:test'
import type { DrawingView, Facing, ScriptsItem, ScriptsSession } from '../../src/plugins/video/scripts/contracts/types.ts'
import { defaultState, newEntity, newScene, newSession, newShot } from '../../src/plugins/video/scripts/domain/defaults.ts'
import { basisOf, frameInstruction, contextProblems, soundProblems, deriveScript, deriveShot, isStale, shotStatus, specOf, subjectNotes, takeChanges } from '../../src/plugins/video/scripts/domain/derive.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

let counter = 0
const id = () => `id-${++counter}`

const item = (over: Partial<ScriptsItem> & Pick<ScriptsItem, 'id' | 'kind'>): ScriptsItem => ({
  state: 'ready', label: over.id, rev: 1, error: null, media: null,
  for: { entity: null, appearance: null, drawing: null, view: null, shot: null, role: null },
  recipe: null, inputs: [], key: null, createdAt: 1, updatedAt: 1, ...over,
})

/** June in work clothes, a diner with a wide plate, one scene with two shots; every June drawing approved unless told otherwise. */
function world(options: { facing?: Facing; approve?: DrawingView[]; shot2?: Partial<Parameters<typeof newShot>[0]> } = {}) {
  const approve = options.approve ?? ['front', 'three-quarter', 'side', 'back', 'face']
  const session: ScriptsSession = newSession({ id: 's', name: 'Test', now: 1, preset: 'draft', imageEngine: 'qwen-image' })
  const june = newEntity({ id: 'june', kind: 'character', name: 'June', now: 1, card: 'A tired woman in her forties.' }, id)
  const diner = newEntity({ id: 'diner', kind: 'place', name: 'Diner', now: 1 }, id)
  june.appearances[0].label = 'work clothes'
  const items: ScriptsItem[] = []
  for (const drawing of june.appearances[0].drawings) {
    if (!approve.includes(drawing.view)) continue
    drawing.item = `june-${drawing.view}`
    drawing.approved = true
    items.push(item({ id: drawing.item, kind: 'drawing' }))
  }
  const wide = diner.appearances[0].drawings.find((drawing) => drawing.view === 'wide')!
  wide.item = 'diner-wide'
  wide.approved = true
  items.push(item({ id: 'diner-wide', kind: 'drawing' }))
  session.entities = [june, diner]
  session.scenes = [newScene({ id: 'sc1', title: 'Closing', now: 1, place: 'diner', present: ['june'], start: { june: { ...defaultState(june), facing: options.facing ?? 'camera' } } })]
  session.shots = [
    newShot({ id: 'sh1', scene: 'sc1', now: 1, seconds: 5, events: [{ kind: 'line', id: 'e1', speaker: 'june', text: "We're closed.", how: 'quietly' }] }),
    newShot({ id: 'sh2', scene: 'sc1', now: 1, seconds: 5, ...options.shot2 }),
  ]
  return { session, items }
}

const labels = (list: { label: string }[]) => list.map((one) => one.label)

test('one reference per entity, by facing, with the place last', () => {
  const front = world()
  const derived = deriveShot(front.session, front.items, 'sh1')
  assert(labels(derived.references).join('|') === 'June · work clothes · front|Diner · As written · wide', labels(derived.references).join('|'))
  const toward = world({ facing: { toward: 'diner' } })
  assert(labels(deriveShot(toward.session, toward.items, 'sh1').references)[0] === 'June · work clothes · front', 'facing someone uses the front: no three-quarter drawing is made for it')
  const away = world({ facing: 'away' })
  assert(labels(deriveShot(away.session, away.items, 'sh1').references)[0] === 'June · work clothes · back', 'facing away uses the back view')
  const left = world({ facing: 'left' })
  assert(labels(deriveShot(left.session, left.items, 'sh1').references)[0] === 'June · work clothes · side', 'facing left uses the side view')
  const close = world()
  close.session.shots[0].camera.framing = 'close'
  const closeUp = deriveShot(close.session, close.items, 'sh1')
  assert(closeUp.needs.some((need) => need.view === 'face') && closeUp.needs.some((need) => need.view === 'front'), 'a close shot needs the face and the front it is drawn from')
  assert(labels(closeUp.references)[0] === 'June · work clothes · face', 'a close shot sends the face')
})

test('pinned references replace the derived ones', () => {
  const { session, items } = world()
  items.push(item({ id: 'pin-a', kind: 'upload', label: 'My picture' }))
  session.shots[0].pins.references = ['pin-a']
  const derived = deriveShot(session, items, 'sh1')
  assert(derived.references.length === 1 && derived.references[0].item === 'pin-a' && derived.references[0].pinned, JSON.stringify(derived.references))
})

test('a shot that continues starts on the end of the chosen take before it', () => {
  const { session, items } = world({ shot2: { continues: true } })
  const blocked = deriveShot(session, items, 'sh2')
  assert(blocked.first?.problem && !blocked.ready, 'no chosen take is a problem')
  items.push(item({ id: 'take-1', kind: 'take', for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh1', role: null } }))
  session.shots[0].chosenTake = 'take-1'
  const derived = deriveShot(session, items, 'sh2')
  assert(derived.first?.item === 'take-1' && derived.first.side === 'end.png' && derived.first.problem === null, JSON.stringify(derived.first))
  assert(derived.first.source === "continues shot 1's take", String(derived.first.source))
  assert(derived.continuation?.take === 'take-1' && derived.continuation.frames === 22, JSON.stringify(derived.continuation))
  const spec = specOf({ ...derived, shot: { ...derived.shot, model: 'frames' } }, session)
  assert(spec.first === null && spec.continueFrom?.key === 'take-1' && spec.task === 'frames', JSON.stringify(spec.continueFrom))
})

/** A continuous script whose first shot has a ready chosen take. */
function continuous(shot2: Partial<Parameters<typeof newShot>[0]> = {}) {
  const made = world({ shot2 })
  made.session.settings.flow = 'continuous'
  made.items.push(item({ id: 'take-1', kind: 'take', rev: 3, for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh1', role: null } }))
  made.session.shots[0].chosenTake = 'take-1'
  return made
}

test('a continuous script plays the scene as one video: the second shot continues the first', () => {
  const { session, items } = continuous()
  const first = deriveShot(session, items, 'sh1')
  assert(first.continuation === null && !first.continues, 'the first shot of a scene continues nothing')
  const derived = deriveShot(session, items, 'sh2')
  assert(derived.continues && derived.continuation?.take === 'take-1' && derived.continuation.rev === 3 && derived.continuation.frames === 22, JSON.stringify(derived.continuation))
  assert(derived.ready, JSON.stringify(derived.problems))
  const spec = specOf(derived, session)
  assert(spec.continueFrom?.key === 'take-1' && spec.continueFrom.frames === 22 && spec.continueFrom.sound, JSON.stringify(spec.continueFrom))
  assert(spec.first === null && spec.task === 'references' && spec.pictures.length === 2, `${spec.first} ${spec.task} ${spec.pictures.length}`)
  assert(!derived.wantsFrame, 'a continued shot composes no scene drawing')
  // without a ready chosen take it is not ready and says why
  session.shots[0].chosenTake = null
  const blocked = deriveShot(session, items, 'sh2')
  assert(blocked.continuation === null && !blocked.ready && blocked.first?.problem === 'Shot 1 has no chosen take to continue from', JSON.stringify(blocked.first))
})

test('fresh opts a shot out of continuing; a flow of shots is unchanged', () => {
  const fresh = continuous({ fresh: true })
  const opted = deriveShot(fresh.session, fresh.items, 'sh2')
  assert(!opted.continues && opted.continuation === null && opted.first === null, JSON.stringify(opted.continuation))
  const shots = continuous()
  shots.session.settings.flow = 'shots'
  const plain = deriveShot(shots.session, shots.items, 'sh2')
  assert(!plain.continues && plain.continuation === null && plain.first === null, 'a script of shots continues only what says so')
  shots.session.settings.flow = undefined
  assert(deriveShot(shots.session, shots.items, 'sh2').continuation === null, 'no flow is shots')
})

test('the key follows the take it continues, and the take goes stale with it', () => {
  const { session, items } = continuous()
  const before = deriveShot(session, items, 'sh2')
  const take = item({
    id: 'take-2', kind: 'take', key: before.key,
    basis: basisOf(session, items, before),
  })
  assert(!isStale(take, before) && takeChanges(session, items, take, before)?.length === 0, JSON.stringify(takeChanges(session, items, take, before)))
  items.find((one) => one.id === 'take-1')!.rev = 4
  const after = deriveShot(session, items, 'sh2')
  assert(after.key !== before.key && isStale(take, after), 'a re-rendered take before makes this one stale')
  assert(takeChanges(session, items, take, after)?.includes('The take it continues changed'), JSON.stringify(takeChanges(session, items, take, after)))
})

test('a missing drawing is an error with a fix; a drawn one is used at once', () => {
  const { session, items } = world({ approve: ['front'], facing: 'away' })
  const derived = deriveShot(session, items, 'sh1')
  const problem = derived.problems.find((one) => one.message === 'June has no back drawing in work clothes')
  assert(problem && problem.level === 'error' && problem.fix === 'Draw it: ask Bit, or Draw in World', JSON.stringify(derived.problems))
  assert(!derived.ready && shotStatus(derived, items, () => false) === 'blocked', 'missing drawings block the shot')
  session.entities[0].appearances[0].drawings.find((drawing) => drawing.view === 'back')!.item = 'june-draft'
  items.push(item({ id: 'june-draft', kind: 'drawing' }))
  assert(shotStatus(deriveShot(session, items, 'sh1'), items, () => false) === 'ready', 'a finished drawing is used at once')
})

test('the key is stable and changes with anything the render reads', () => {
  const { session, items } = world()
  const a = deriveShot(session, items, 'sh1').key
  assert(a === deriveShot(session, items, 'sh1').key && a === deriveScript(session, items).get('sh1')?.key, 'same data, same key')
  session.shots[0].camera.framing = 'wide'
  const b = deriveShot(session, items, 'sh1').key
  assert(a !== b, 'a new camera changes the key')
  session.shots[0].seconds = 6
  assert(b !== deriveShot(session, items, 'sh1').key, 'a new length changes the key')
  const before = deriveShot(session, items, 'sh1')
  const take = item({ id: 't', kind: 'take', key: before.key })
  assert(!isStale(take, before), 'a take made now is current')
  session.shots[0].events[0] = { kind: 'line', id: 'e1', speaker: 'june', text: 'Go home.', how: '' }
  assert(isStale(take, deriveShot(session, items, 'sh1')), 'new words make the take stale')
})

test('specOf: frames from seconds, task by model, canvas, pictures, and the prompt in MiniMax\'s format', () => {
  const { session, items } = world()
  const derived = deriveShot(session, items, 'sh1')
  const references = specOf(derived, session)
  assert(references.task === 'references' && references.frames === 124, `${references.task} ${references.frames}`)
  assert(references.width === 1216 && references.height === 704, 'the session canvas (a new script is on the Fast canvas)')
  assert(references.pictures.length === 2 && references.pictures[0].name === 'June', JSON.stringify(references.pictures))
  assert(references.words.raw === null && references.words.lines[0]?.speaker === 'S1', JSON.stringify(references.words))
  assert(derived.prompt.includes('<Subject 1> stands') && derived.prompt.includes("<Subject 1> (S1) speaks quietly and says: <d>[English] We're closed.</d>"), derived.prompt)
  session.shots[0].promptOverride = 'My own words.'
  assert(deriveShot(session, items, 'sh1').prompt === 'My own words.', 'the user\'s own prompt is sent as written')
  session.shots[0].promptOverride = null
  session.shots[0].model = 'frames'
  session.shots[0].seconds = 10
  const frames = specOf(deriveShot(session, items, 'sh1'), session)
  assert(frames.task === 'frames' && frames.frames === 243 && frames.pictures.length === 0, `${frames.task} ${frames.frames}`)
})

type Act = Extract<ScriptsSession['shots'][number]['events'][number], { kind: 'action' }>
const act = (id: string, subject: string, text: string): Act => ({ kind: 'action', id, subject, verb: 'other', object: null, to: null, hand: null, text, changes: null })

/** A continuous scene with Mara and Theo both present, two shots of one action each. */
function couple() {
  const { session, items } = continuous()
  const mara = newEntity({ id: 'mara', kind: 'character', name: 'Mara', now: 1, card: 'A woman with dark hair.' }, id)
  const theo = newEntity({ id: 'theo', kind: 'character', name: 'Theo', now: 1, card: 'A tall man in his thirties.' }, id)
  session.entities.push(mara, theo)
  session.scenes[0].present = ['mara', 'theo']
  session.scenes[0].start = { mara: defaultState(mara), theo: defaultState(theo) }
  session.shots[0].events = [act('a1', 'mara', 'Mara climbs onto Theo and kisses him.')]
  session.shots[1].events = [act('a2', 'mara', 'Mara sits up tall and arches her back while Theo holds her hips.')]
  return { session, items }
}

test('subjectNotes: a character by age and sex, then the first sentence of its card', () => {
  const theo = newEntity({ id: 'theo', kind: 'character', name: 'Theo', now: 1, card: ' A tall man in his thirties.  He rarely smiles. ' }, id)
  theo.age = 36
  assert(subjectNotes(theo) === 'a 36-year-old man, A tall man in his thirties.', subjectNotes(theo))
  const diner = newEntity({ id: 'd', kind: 'place', name: 'Diner', now: 1, card: 'A narrow diner. Booths along the window.' }, id)
  assert(subjectNotes(diner) === 'A narrow diner.', subjectNotes(diner))
})

test('a continued shot opens with the situation and who is who', () => {
  const { session, items } = couple()
  const text = deriveShot(session, items, 'sh2').words.shots[0].text
  assert(text.startsWith('The video goes on from the last shot without a cut'), text)
  assert(!text.includes('So far') && !text.includes('climbs onto'), 'a continued shot never retells what happened before it: ' + text)
  assert(text.includes('Now: Mara sits up tall'), text)
  assert(text.includes('Mara is the woman.') && text.includes('Theo is the man.'), text)
  const first = deriveShot(session, items, 'sh1').words.shots[0].text
  assert(!first.includes('So far:') && first.includes('Theo is the man.') && !first.startsWith('The video goes on'), first)
  // once the take before is judged with how it ends, that is the opening and nothing done before is told again (H3 would play it twice)
  const take = items.find((one) => one.id === 'take-1')!
  take.check = { by: 'model', ok: true, problems: [], at: 1, ends: 'Mara kneels astride Theo, kissing him.' }
  const judged = deriveShot(session, items, 'sh2').words.shots[0].text
  assert(judged.includes('As the last shot ends: Mara kneels astride Theo, kissing him.') && !judged.includes('So far:') && judged.includes('Now: Mara sits up tall'), judged)
})

test('the soundscape is never empty: the scene\'s own, else written from the place and time', () => {
  const { session, items } = couple()
  const place = deriveShot(session, items, 'sh2').words.soundscape
  assert(place === "Diner at night: the close, clear sounds of what happens here, and the room's quiet beyond.", place)
  session.scenes[0].sound = ' Sheets rustling, slow breathing. '
  assert(deriveShot(session, items, 'sh2').words.soundscape === 'Sheets rustling, slow breathing.', deriveShot(session, items, 'sh2').words.soundscape)
  session.shots[0].events.push({ kind: 'line', id: 'l1', speaker: 'mara', text: 'Stay.', how: '' })
  assert(deriveShot(session, items, 'sh1').words.soundscape.endsWith('The voices are close, clear and in sync with the lips.'), 'lines add the voices sentence')
})

test('contextProblems flags an action that names only some of the people on screen', () => {
  const { session } = couple()
  session.shots[1].events = [act('a2', 'mara', 'Mara sits up tall and arches her back.')]
  const found = contextProblems(session)
  assert(found.length === 1 && found[0].shot === 'sh2' && found[0].level === 'warning' && found[0].code === undefined, JSON.stringify(found))
  assert(found[0].message.startsWith('Context: shot 2 names only Mara — say what Theo does'), found[0].message)
  session.shots[1].events = [act('a2', 'mara', 'Mara sits up tall while Theo lies under her.')]
  assert(!contextProblems(session).some((one) => one.shot === 'sh2'), 'naming both is fine')
})

test('the soundscape reads the shot\'s sound, then the scene\'s; "Heard:" follows the actions', () => {
  const { session, items } = couple()
  session.scenes[0].sound = 'Rain on the glass'
  session.shots[0].sound = ' Her breath quickens, the bed creaks '
  const first = deriveShot(session, items, 'sh1').words
  assert(first.soundscape === 'Her breath quickens, the bed creaks. Rain on the glass.', first.soundscape)
  const text = first.shots[0].text
  assert(text.includes('kisses him. Heard: Her breath quickens, the bed creaks.'), text)
  assert(deriveShot(session, items, 'sh2').words.soundscape === 'Rain on the glass.', 'a shot without its own sound reads the scene\'s')
  assert(!deriveShot(session, items, 'sh2').words.shots[0].text.includes('Heard:'), 'no sound, no Heard')
})

test('the camera sentence says one unbroken shot; a continued shot says no cuts', () => {
  const { session, items } = couple()
  const first = deriveShot(session, items, 'sh1').words.shots[0].text
  assert(first.includes('the camera holds still, in one unbroken shot.'), first)
  const second = deriveShot(session, items, 'sh2').words.shots[0].text
  assert(second.includes('in one unbroken shot with no cuts.'), second)
})

test('soundProblems flags a silent shot, a missing or faint soundscape and a voiceless speaker', () => {
  const { session } = couple()
  const found = soundProblems(session)
  assert(found.every((one) => one.level === 'warning'), 'all warnings')
  assert(found.some((one) => one.shot === 'sh1' && one.message.startsWith('Sound: shot 1 says nothing about what is heard')), JSON.stringify(found))
  assert(found.some((one) => one.shot === null && one.message.startsWith('Sound: scene 1 "Closing" has no soundscape')), JSON.stringify(found))
  session.scenes[0].sound = 'Distant, faint murmur'
  assert(soundProblems(session).some((one) => one.message.startsWith("Sound: scene 1's soundscape has only faint sounds")), 'faint')
  session.scenes[0].sound = 'Sheets rustling close, the room beyond'
  session.shots[0].events.push({ kind: 'line', id: 'l1', speaker: 'mara', text: 'Stay.', how: '' })
  session.shots[1].sound = 'Slow breathing'
  const voiceless = soundProblems(session)
  assert(voiceless.length === 1 && voiceless[0].message === 'Voice: Mara has no voice (age, gender, pitch, timbre, pace, accent) and speaks in shot 1', JSON.stringify(voiceless))
  session.entities.find((one) => one.id === 'mara')!.voice = 'a low, warm woman in her thirties'
  assert(soundProblems(session).length === 0, JSON.stringify(soundProblems(session)))
})

test('wantsLast: a long shot that ends elsewhere, not a short one or a pinned one', () => {
  const { session, items } = world()
  session.shots[0].seconds = 8
  session.shots[0].events = [act('a1', 'june', 'June wipes the counter.'), act('a2', 'june', 'June locks the door.')]
  assert(deriveShot(session, items, 'sh1').wantsLast, 'two different actions over 8 s')
  session.shots[0].seconds = 3
  assert(!deriveShot(session, items, 'sh1').wantsLast, 'a 3 s shot')
  session.shots[0].seconds = 8
  items.push(item({ id: 'pin-last', kind: 'upload' }))
  session.shots[0].pins.last = 'pin-last'
  assert(!deriveShot(session, items, 'sh1').wantsLast, 'a pinned last frame')
})

test('the last frame of a continued shot is drawn from the end of the take it continues', () => {
  const { session, items } = continuous()
  session.shots[1].events = [act('a1', 'june', 'June wipes the counter.'), act('a2', 'june', 'June locks the door.')]
  const derived = deriveShot(session, items, 'sh2')
  const plan = frameInstruction(session, derived, 'last')
  assert(plan.base === 'take-1#end', String(plan.base))
  assert(/keep the camera, the room and the light/i.test(plan.instruction), plan.instruction)
})

test('a composed last frame reaches the spec even when nobody walks', () => {
  const { session, items } = world()
  items.push(item({ id: 'last-1', kind: 'frame', for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh1', role: 'last' } }))
  const derived = deriveShot(session, items, 'sh1')
  assert(derived.last?.item === 'last-1', JSON.stringify(derived.last))
  assert(specOf(derived, session).last === 'last-1', String(specOf(derived, session).last))
})
