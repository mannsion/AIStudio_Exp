import { test } from 'bun:test'
import { editOn } from '../../src/plugins/video/scripts/domain/defaults.ts'
import type { AppCatalog } from '../../src/lib/catalog/schema.ts'
import type { ScriptsItem, ScriptsSession } from '../../src/plugins/video/scripts/contracts/types.ts'
import { applyChange } from '../../src/plugins/video/scripts/domain/changes.ts'
import { defaultState, newEntity, newScene, newSession, newShot } from '../../src/plugins/video/scripts/domain/defaults.ts'
import {
  basisOf, bodyOf, deriveShot, drawingAdultLoras, drawingKeyOf, drawingPrompt, drawingStale, editStyleOf, frameInstruction, needsStandardTools, pacingProblems, PACK_LONGEST, shotTime, fitSeconds, showsBareAdult,
  takeChanges, viewInstruction,
} from '../../src/plugins/video/scripts/domain/derive.ts'
import { angleOf, framingOf, heightOf, moveOf } from '../../src/plugins/video/scripts/server/agent/handles.ts'
import { createScriptsService, type ScriptsDeps } from '../../src/plugins/video/scripts/server/service.ts'
import type { DrawWork, FrameWork } from '../../src/plugins/video/scripts/server/jobs.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

let counter = 0
const id = () => `id-${++counter}`
const ready = (itemId: string, over: Partial<ScriptsItem> = {}): ScriptsItem => ({
  id: itemId, kind: 'drawing', state: 'ready', label: itemId, rev: 1, error: null, media: null,
  for: { entity: null, appearance: null, drawing: null, view: null, shot: null, role: null }, recipe: null, inputs: [], key: null, createdAt: 1, updatedAt: 1, ...over,
})

/** June (34) and Kit (no age) in the diner, June holding the cup; every drawing made unless `drawn` is false, the plate unless `plate` is false. */
function story(options: { drawn?: boolean; plate?: boolean } = {}): { session: ScriptsSession; items: ScriptsItem[] } {
  const session = newSession({ id: 's', name: 'T', now: 1, preset: 'draft', imageEngine: 'flux3-klein', editEngine: 'flux3-klein' })
  session.story.medium = 'realistic photograph'
  const june = { ...newEntity({ id: 'june', kind: 'character', name: 'June', now: 1, card: 'A woman in her thirties, short dark hair.' }, id), age: 34 }
  const kit = newEntity({ id: 'kit', kind: 'character', name: 'Kit', now: 1, card: 'A small kid with red hair.' }, id)
  const cup = newEntity({ id: 'cup', kind: 'object', name: 'Cup', now: 1, card: 'A white mug.' }, id)
  const diner = newEntity({ id: 'diner', kind: 'place', name: 'Diner', now: 1, card: 'A small diner with red booths.' }, id)
  diner.zones = [{ id: 'booth', name: 'Booth', description: '', x: 300, y: 600 }]
  const items: ScriptsItem[] = []
  for (const entity of [june, kit, cup, diner]) {
    for (const drawing of entity.appearances[0]!.drawings) {
      if (options.drawn === false || (entity.kind === 'place' && options.plate === false)) continue
      drawing.item = `${entity.id}-${drawing.view}`
      items.push(ready(drawing.item, { for: { entity: entity.id, appearance: entity.appearances[0]!.id, drawing: drawing.id, view: drawing.view, shot: null, role: null } }))
    }
  }
  session.entities = [june, kit, cup, diner]
  session.scenes = [newScene({
    id: 'sc', title: 'Closing', now: 1, place: 'diner', present: ['june', 'kit', 'cup'], start: {
      june: { ...defaultState(june), where: { zone: 'booth', on: null }, posture: 'sitting', hands: { left: { action: 'free', target: null }, right: { action: 'holding', target: 'cup' } } },
      kit: { ...defaultState(kit), where: { zone: 'booth', on: null } },
      cup: { ...defaultState(cup), heldBy: { entity: 'june', hand: 'right' } },
    },
  })]
  session.shots = [newShot({ id: 'sh', scene: 'sc', now: 1, events: [{ kind: 'action', id: 'a', subject: 'june', verb: 'set-down', object: 'cup', to: null, hand: 'right', text: '', changes: null }] })]
  return { session, items }
}

test('only a stated adult is drawn bare, and only where adult content is allowed; anyone else is drawn dressed', () => {
  assert(bodyOf({ kind: 'character', age: 34 }, true) === 'bare')
  assert(bodyOf({ kind: 'character', age: 34 }, false) === 'underwear')
  assert(bodyOf({ kind: 'character', age: 17 }, true) === 'dressed')
  assert(bodyOf({ kind: 'character', age: null }, true) === 'dressed')
  assert(bodyOf({ kind: 'character' }, true) === 'dressed')
  assert(bodyOf({ kind: 'object', age: 40 }, true) === null)
  const { session } = story()
  assert(!needsStandardTools(session, ['june', 'cup', 'diner']), 'a stated adult and things use the script\'s own tools')
  assert(needsStandardTools(session, ['june', 'kit']), 'anyone without a stated adult age uses the standard ones')
  const dressed = drawingPrompt(session, 'kit', session.entities[1]!.appearances[0]!.id, 'front', null, { body: 'dressed' }).prompt
  assert(/t-shirt/.test(dressed) && !/naked|underwear/i.test(dressed), dressed)
})

test('an age is a character\'s own, in whole years, and can be cleared', () => {
  const { session } = story()
  const ctx = { now: 2, id }
  const aged = applyChange(session, { type: 'entity.update', id: 'kit', patch: { age: 9.6 } }, ctx)
  assert(aged.entities.find((one) => one.id === 'kit')!.age === 9)
  const cleared = applyChange(aged, { type: 'entity.update', id: 'kit', patch: { age: null } }, ctx)
  assert(cleared.entities.find((one) => one.id === 'kit')!.age === null)
  let refused = false
  try { applyChange(session, { type: 'entity.update', id: 'cup', patch: { age: 3 } }, ctx) } catch { refused = true }
  assert(refused, 'an object has no age')
  const added = applyChange(session, { type: 'entity.add', entity: { kind: 'character', name: 'Ann', age: 41 } }, ctx)
  assert(added.entities.find((one) => one.name === 'Ann')!.age === 41)
})

test('FLUX 3 Klein is told a whole caption naming its pictures; Qwen an instruction', () => {
  assert(editStyleOf('flux3-klein') === 'caption' && editStyleOf('qwen-image') === 'instruction')
  const caption = viewInstruction('side', 'character', { edit: 'caption', style: 'Warm 35mm film', body: 'bare' })
  assert(caption.startsWith('Warm 35mm film.') && caption.includes('<ref_image_0>') && !/image 1/.test(caption), caption)
  assert(/full profile/.test(caption) && /wearing exactly what they wear in <ref_image_0>/.test(caption) && !/naked/.test(caption), 'a view spells out the turn and keeps what the front wears')
  const instruction = viewInstruction('side', 'character')
  assert(!instruction.includes('<ref_image'), instruction)
  const { session, items } = story()
  const derived = deriveShot(session, items, 'sh')
  const frame = frameInstruction(session, derived, 'first', { edit: 'caption' })
  assert(frame.base === 'diner-wide' && !frame.reframe, JSON.stringify(frame))
  assert(frame.instruction.includes('<ref_image_0>') && frame.instruction.includes('June is the person in <ref_image_1>') && /Exactly these 2 people and nobody else/.test(frame.instruction), frame.instruction)
  assert(frame.references.length >= 2 && !frame.references.includes('diner-wide'), JSON.stringify(frame.references))
  assert(!/holds still/.test(frame.instruction), 'a still picture has no camera move')
})

test('a scene drawing without the place drawn starts from the first reference and is reframed around it', () => {
  const { session, items } = story({ plate: false })
  const derived = deriveShot(session, items, 'sh')
  const frame = frameInstruction(session, derived, 'first', { edit: 'caption' })
  assert(frame.reframe && frame.base !== null && !frame.references.includes(frame.base), JSON.stringify(frame))
  assert(frame.instruction.includes('The scene is set in Diner'), frame.instruction)
  assert(frame.instruction.includes('is the person in <ref_image_0>'), frame.instruction)
})

test('a take says what changed since it was made: nothing, the camera, a redrawn picture; nothing known without its record', () => {
  const { session, items } = story()
  const derived = deriveShot(session, items, 'sh')
  const take = ready('take', { kind: 'take', key: derived.key, basis: basisOf(session, items, derived), for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh', role: null } })
  assert(takeChanges(session, items, take, derived)?.length === 0, JSON.stringify(takeChanges(session, items, take, derived)))
  const moved: ScriptsSession = { ...session, shots: session.shots.map((shot) => ({ ...shot, camera: { ...shot.camera, framing: 'close' } })) }
  const changes = takeChanges(moved, items, take, deriveShot(moved, items, 'sh')) ?? []
  assert(changes.includes('The camera changed'), JSON.stringify(changes))
  const redrawn = items.map((item) => item.id === 'june-front' || item.id === 'june-three-quarter' ? { ...item, rev: 2 } : item)
  const after = takeChanges(session, redrawn, take, deriveShot(session, redrawn, 'sh')) ?? []
  assert(after.some((one) => /June .* was redrawn/.test(one)), JSON.stringify(after))
  assert(takeChanges(session, items, { ...take, basis: null }, derived) === null)
})

test('a drawing is out of date when its card changed since, or the front it was drawn from was redrawn', () => {
  const { session, items } = story()
  const june = session.entities[0]!
  const look = june.appearances[0]!
  const key = drawingKeyOf(session, june, look, 'front', null)
  const front = { ...items.find((item) => item.id === 'june-front')!, recipe: { made: 'words', drawingKey: key } }
  const side = { ...items.find((item) => item.id === 'june-side')!, recipe: { made: 'view' }, inputs: [{ item: 'june-front', rev: 1, as: 'source' }] }
  const pool = items.map((item) => item.id === front.id ? front : item.id === side.id ? side : item)
  assert(drawingStale(session, pool, front) === null && drawingStale(session, pool, side) === null)
  const recarded: ScriptsSession = { ...session, entities: session.entities.map((one) => one.id === 'june' ? { ...one, card: 'A woman in her thirties, long red hair.' } : one) }
  assert(/card or look changed/.test(drawingStale(recarded, pool, front) ?? ''), 'the card changed')
  assert(/out of date/.test(drawingStale(recarded, pool, side) ?? ''), 'a view of an out-of-date front is out of date')
  const redrawnFront = pool.map((item) => item.id === 'june-front' ? { ...item, rev: 2 } : item)
  assert(/redrawn/.test(drawingStale(session, redrawnFront, side) ?? ''), 'the front was redrawn')
})

/** The service on an in-memory store; the drawings and frames it queues are kept. */
function fakes(catalog: () => Promise<AppCatalog>, adult = true) {
  const sessions = new Map<string, ScriptsSession>()
  const items = new Map<string, ScriptsItem>()
  const drawn: DrawWork[] = []
  const framed: FrameWork[] = []
  let count = 0
  const store = {
    capture() { return store },
    session: async (sessionId: string) => sessions.get(sessionId) ?? null,
    // a script made here has its medium, as Bit sets it before anything is drawn
    create: async (made: ScriptsSession) => { const session = { ...made, story: { ...made.story, medium: 'realistic photograph' } }; sessions.set(session.id, session); return session },
    update: async (sessionId: string, apply: (session: ScriptsSession) => ScriptsSession) => {
      const next = { ...apply(sessions.get(sessionId)!), revision: sessions.get(sessionId)!.revision + 1 }
      sessions.set(sessionId, next)
      return next
    },
    items: async () => [...items.values()],
    item: async (_sessionId: string, itemId: string) => items.get(itemId) ?? null,
    createItem: async (_sessionId: string, input: Partial<ScriptsItem> & Pick<ScriptsItem, 'kind' | 'label'>) => {
      const item: ScriptsItem = { ...ready(`item-${++count}`), state: 'queued', ...input }
      items.set(item.id, item)
      return item
    },
    updateItem: async (_sessionId: string, itemId: string, apply: (item: ScriptsItem) => ScriptsItem) => {
      const next = apply(items.get(itemId)!)
      items.set(itemId, next)
      return next
    },
    appendJournal: async () => {},
  }
  const jobs = {
    draw: async (_store: unknown, _sessionId: string, work: DrawWork[]) => { drawn.push(...work) },
    frame: async (_store: unknown, _sessionId: string, work: FrameWork[]) => { framed.push(...work) },
    render: async () => {},
    list: () => [], cancel: async () => {}, cancelSession: async () => {}, whenDone: async () => {},
  }
  let ids = 0
  const deps = { store, jobs, catalog, journal: async () => {}, now: () => 1000, id: () => `id-${++ids}`, nsfwAllowed: async () => adult } as unknown as ScriptsDeps
  return { service: createScriptsService(deps), sessions, items, drawn, framed }
}

const user = { by: 'user' as const, area: 'test' }

test('a new script draws and edits on Qwen-Image 2.1 when the catalog has it, else FLUX 3 Klein', async () => {
  const catalog = async () => ({ engines: [{ id: 'krea2', workflows: { generate: 'g', edit: 'e' } }, { id: 'qwen-image', workflows: { generate: 'g', edit: 'e' } }, { id: 'flux3-klein', workflows: { generate: 'g', edit: 'e' } }] }) as unknown as AppCatalog
  const { service } = fakes(catalog)
  const created = await service.create({ name: 'A' }, user)
  assert(created.settings.imageEngine === 'qwen-image' && editOn(created).engine === 'qwen-image', JSON.stringify(created.settings))
  const klein = async () => ({ engines: [{ id: 'flux3-klein', workflows: { generate: 'g', edit: 'e' } }] }) as unknown as AppCatalog
  const other = await fakes(klein).service.create({ name: 'B' }, user)
  assert(other.settings.imageEngine === 'flux3-klein' && editOn(other).engine === 'flux3-klein', JSON.stringify(other.settings))
})

test('a character without a stated adult age is drawn dressed, on the standard tools; a stated adult bare where allowed', async () => {
  const { service, sessions, drawn } = fakes(() => Promise.reject(new Error('no catalog')))
  const { id: sessionId } = await service.create({ name: 'A' }, user)
  await service.changes(sessionId, [
    { type: 'entity.add', entity: { id: 'kid', kind: 'character', name: 'Kit', card: 'A small kid.' } },
    { type: 'entity.add', entity: { id: 'ann', kind: 'character', name: 'Ann', card: 'A tall woman.', age: 41 } },
    // the script is set adult, under the workspace's NSFW setting
    { type: 'settings', patch: { adult: true } },
  ], user)
  const session = sessions.get(sessionId)!
  const look = (entityId: string) => session.entities.find((one) => one.id === entityId)!.appearances[0]!.id
  await service.draw(sessionId, { entity: 'kid', appearance: look('kid'), view: 'front', side: null }, user)
  await service.draw(sessionId, { entity: 'ann', appearance: look('ann'), view: 'front', side: null }, user)
  const [kid, ann] = drawn
  assert(kid && /t-shirt/.test(kid.prompt) && !/naked|underwear/i.test(kid.prompt) && kid.safe === true, JSON.stringify(kid))
  assert(ann && /naked/.test(ann.prompt) && !ann.safe, JSON.stringify(ann))
})

test('the story is not squeezed: a held thing and a used thing join the scene, an action in words alone is fine', () => {
  const { session, items } = story()
  const scene = session.scenes[0]!
  // the cup is held at the start but not listed; the bench is used by an action but not listed
  const bench = newEntity({ id: 'bench', kind: 'object', name: 'Bench', now: 1, card: 'A wooden bench.' }, id)
  const loose: ScriptsSession = {
    ...session, entities: [...session.entities, bench],
    scenes: [{ ...scene, present: ['june', 'kit'], start: { june: scene.start.june!, kit: scene.start.kit! } }],
    shots: session.shots.map((shot) => ({ ...shot, events: [
      { kind: 'action' as const, id: 'w', subject: 'june', verb: 'other' as const, object: null, to: null, hand: null, text: 'June wipes her eyes.', changes: null },
      { kind: 'action' as const, id: 't', subject: 'june', verb: 'touch' as const, object: 'bench', to: null, hand: 'left' as const, text: '', changes: null },
    ] })),
  }
  const derived = deriveShot(loose, items, 'sh')
  const errors = derived.states.problems.filter((one) => one.level === 'error' || /changes nothing|not in the scene/.test(one.message))
  assert(errors.length === 0, JSON.stringify(errors))
  assert(derived.states.start.cup?.present && derived.states.start.cup.heldBy?.entity === 'june', 'the held cup is in the scene')
  assert(derived.states.end.bench?.present, 'the bench an action uses is in the scene')
})

test('someone off screen is heard, never drawn: no drawings, no reference, their line is a voice', () => {
  const { session, items } = story()
  const scene = session.scenes[0]!
  const heard: ScriptsSession = {
    ...session,
    scenes: [{ ...scene, start: { ...scene.start, kit: { ...scene.start.kit!, offscreen: true } } }],
    shots: session.shots.map((shot) => ({ ...shot, events: [...shot.events, { kind: 'line' as const, id: 'l', speaker: 'kit', text: 'Are you open?', how: 'through the door' }] })),
  }
  const derived = deriveShot(heard, items, 'sh')
  assert(!derived.needs.some((need) => need.entity === 'kit') && !derived.references.some((one) => one.entity === 'kit'), 'no drawing of Kit is needed or sent')
  assert(derived.words.lines.some((line) => line.voiceover), JSON.stringify(derived.words.lines))
  assert(!derived.prompt.includes('Kit stands'), derived.prompt)
})

test("a scene drawing is refused while someone it shows has no drawing, unless the words are the caller's own", async () => {
  const { service, sessions, framed } = fakes(() => Promise.reject(new Error('no catalog')))
  const { id: sessionId } = await service.create({ name: 'A' }, user)
  const { session } = story({ drawn: false })
  sessions.set(sessionId, { ...session, id: sessionId })
  let refused = ''
  try { await service.composeFrame(sessionId, { shot: 'sh', role: 'first' }, user) } catch (error) { refused = String(error) }
  assert(/no drawing yet/.test(refused), refused)
  await service.composeFrame(sessionId, { shot: 'sh', role: 'first', instruction: 'An empty diner at night.' }, user)
  assert(framed.length === 1, 'the caller\'s own words are drawn')
})

test('a shot with more than its seconds is Rushed, a warning with its fix that never stops the drive', async () => {
  const { session, items } = story()
  const { driveNext } = await import('../../src/plugins/video/scripts/domain/drive.ts')
  const packed: ScriptsSession = {
    ...session, drive: { goal: 'make it', until: 'takes', scenes: null, startedAt: 1, halted: null },
    shots: session.shots.map((shot) => ({ ...shot, seconds: 4, events: [
      ...shot.events,
      { kind: 'action' as const, id: 'b', subject: 'june', verb: 'stand' as const, object: null, to: null, hand: null, text: '', changes: null },
      { kind: 'action' as const, id: 'c', subject: 'june', verb: 'walk-to' as const, object: null, to: 'booth', hand: null, text: '', changes: null },
    ] })),
  }
  const derived = deriveShot(packed, items, 'sh')
  const pacing = derived.problems.find((one) => one.code === 'pacing')
  assert(pacing && /^Rushed: .* about 6 s in real time, but it runs 4 s/.test(pacing.message) && pacing.call === 'set_shot(shot=1, seconds=6)', JSON.stringify(pacing))
  const step = driveNext(packed, items, () => false)
  assert(step && !step.step.startsWith('pace') && step.act.kind !== 'bit', JSON.stringify(step))
  const roomy: ScriptsSession = { ...packed, shots: packed.shots.map((shot) => ({ ...shot, seconds: 6 })) }
  assert(!deriveShot(roomy, items, 'sh').problems.some((one) => one.code === 'pacing'), 'its real time in its seconds is fine')
})

test('a shot whose events take much less than its seconds is Slow: the fix packs it, folding the next shot in when one take holds both', () => {
  const { session, items } = story()
  const first = { ...session.shots[0]!, seconds: 10 }
  const slow: ScriptsSession = { ...session, shots: [first] }
  const alone = pacingProblems(slow)
  assert(alone.length === 1 && /^Slow: .* about 2 s in real time, but it runs 10 s/.test(alone[0]!.message) && !!alone[0]!.call?.startsWith('set_events(shot=1, append=true'), JSON.stringify(alone))
  const next = newShot({ id: 'sh2', scene: 'sc', now: 1, seconds: 4, events: [{ kind: 'action', id: 'b', subject: 'june', verb: 'stand', object: null, to: null, hand: null, text: '', changes: null }] })
  const fold = pacingProblems({ ...session, shots: [first, next] }).find((one) => one.shot === first.id)
  assert(fold?.call === 'remove_shot(shot=2, merge=true)' && /fold shot 2 into it/.test(fold.fix), JSON.stringify(fold))
  // an action whose words say it goes on fills the time it is given
  const rocking: ScriptsSession = { ...session, shots: [{ ...first, events: [{ kind: 'action', id: 'r', subject: 'june', verb: 'other', object: null, to: null, hand: null, text: 'June rocks in the booth to the music, again and again.', changes: null }] }] }
  assert(!pacingProblems(rocking).some((one) => /^Slow:/.test(one.message)), JSON.stringify(pacingProblems(rocking)))
  // the take's words say it plays in real time
  assert(deriveShot(slow, items, 'sh').prompt.includes('Everything happens in real time at natural speed'), 'real time in the words')
  // real time, and the length a shot of these events gets
  const laps = Array.from({ length: 10 }, (_, lap) => ({ kind: 'action' as const, id: `w${lap}`, subject: 'june', verb: 'walk-to' as const, object: null, to: 'booth', hand: null, text: `June paces the diner, lap ${lap + 1}.`, changes: null }))
  assert(shotTime(first.events).seconds === 1.5 && fitSeconds(first.events) === 4 && fitSeconds(laps) === PACK_LONGEST, JSON.stringify([shotTime(first.events), fitSeconds(first.events), fitSeconds(laps), PACK_LONGEST]))
})

test('in a continuous script a continued shot that fits in one take with the shot before is Short: fold it in', () => {
  const { session } = story()
  const one = { ...session.shots[0]!, seconds: 4 }
  const two = newShot({ id: 'sh2', scene: 'sc', now: 1, seconds: 4, events: [{ kind: 'action', id: 'b', subject: 'june', verb: 'stand', object: null, to: null, hand: null, text: '', changes: null }] })
  const continuous: ScriptsSession = { ...session, settings: { ...session.settings, flow: 'continuous' }, shots: [one, two] }
  const short = pacingProblems(continuous)
  assert(short.length === 1 && short[0]!.shot === 'sh2' && /^Short: shots 1 and 2/.test(short[0]!.message) && short[0]!.call === 'remove_shot(shot=2, merge=true)', JSON.stringify(short))
  assert(!pacingProblems({ ...continuous, settings: { ...continuous.settings, flow: 'shots' } }).length, 'cut-together shots stay as they are')
})

test('words that say slow are flagged where they are, with the call that rewrites them', () => {
  const { session } = story()
  const shot = { ...session.shots[0]!, seconds: 4 }
  const said: ScriptsSession = { ...session, shots: [{ ...shot, events: shot.events.map((event) => event.kind === 'action' ? { ...event, text: 'June slowly sets the cup down.' } : event) }] }
  const words = pacingProblems(said).find((one) => /^Slow words/.test(one.message))
  assert(words && /"slowly"/.test(words.message) && !!words.call?.startsWith('set_events(shot=1'), JSON.stringify(words))
  const styled: ScriptsSession = { ...session, story: { ...session.story, style: 'Handheld stillness, warm lamps.' }, shots: [shot] }
  assert(pacingProblems(styled).some((one) => /"stillness" in the story's style/.test(one.message) && one.call === 'set_story(style="<the same look, without it>")'), JSON.stringify(pacingProblems(styled)))
})

test('a shot whose kept take was made for it as it is is never flagged for its pace', () => {
  const { session, items } = story()
  const shot = { ...session.shots[0]!, seconds: 10, chosenTake: 't1' }
  const take = ready('t1', { kind: 'take', check: { by: 'model', ok: true, problems: [], at: 1 }, for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh', role: null }, basis: { events: shot.events, seconds: 10 } as ScriptsItem['basis'] })
  const made: ScriptsSession = { ...session, shots: [shot] }
  assert(!pacingProblems(made, [...items, take]).length, JSON.stringify(pacingProblems(made, [...items, take])))
  assert(pacingProblems(made, items).length === 1, 'without its take it is Slow')
  // the derived shot settles it only with a take made for the shot as it is now (its key)
  assert(deriveShot(made, [...items, { ...take, key: 'older words' }], 'sh').problems.some((one) => one.code === 'pacing'), 'a take made for older words settles nothing')
  const key = deriveShot(made, [...items, take], 'sh').key
  assert(!deriveShot(made, [...items, { ...take, key }], 'sh').problems.some((one) => one.code === 'pacing'), 'a take made for it as it is now settles it')
})

test('a shot\'s LoRA trigger words open its scene drawing and its take, and changing its LoRAs makes the take out of date', () => {
  const { session: both, items } = story()
  // June alone: a shot showing Kit (no stated age) runs with no LoRAs at all
  const session: ScriptsSession = { ...both, scenes: both.scenes.map((scene) => ({ ...scene, present: scene.present.filter((one) => one !== 'kit'), start: Object.fromEntries(Object.entries(scene.start).filter(([one]) => one !== 'kit')) })) }
  const withLoras: ScriptsSession = {
    ...session, shots: session.shots.map((shot) => ({
      ...shot, pictureLoras: [{ name: 'flux3-klein/body.safetensors', strength: 0.9, triggers: ['b!gb0dy'] }], videoLoras: [{ name: 'minimax-h3/move.safetensors', strength: 1, triggers: ['m0ve'] }],
    })),
  }
  const withKit: ScriptsSession = { ...both, shots: withLoras.shots }
  const unsafe = deriveShot(withKit, items, 'sh')
  assert(!unsafe.loras.picture.length && !unsafe.loras.video.length && !unsafe.prompt.includes('m0ve'), 'a shot showing someone not stated to be an adult runs with no LoRAs')
  const derived = deriveShot(withLoras, items, 'sh')
  const frame = frameInstruction(withLoras, derived, 'first', { edit: 'caption' })
  assert(frame.instruction.startsWith('b!gb0dy.'), frame.instruction)
  assert(derived.prompt.includes('m0ve'), derived.prompt)
  assert(derived.key !== deriveShot(session, items, 'sh').key, 'LoRAs change the key')
  const take = ready('take', { kind: 'take', key: derived.key, basis: basisOf(withLoras, items, derived), for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh', role: null } })
  const changes = takeChanges(session, items, take, deriveShot(session, items, 'sh')) ?? []
  assert(changes.some((one) => /LoRAs/.test(one)), JSON.stringify(changes))
})

test('a drive over the whole script ends by stitching the chosen takes into the film, once', async () => {
  const { session, items } = story()
  const { driveNext } = await import('../../src/plugins/video/scripts/domain/drive.ts')
  const frame = ready('frame-1', { kind: 'frame', check: { by: 'model', ok: true, problems: [], at: 1 }, for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh', role: 'first' } })
  const lastFrame = ready('frame-last', { kind: 'frame', check: { by: 'model', ok: true, problems: [], at: 1 }, for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh', role: 'last' } })
  const shot = { ...session, drive: { goal: 'make it', until: 'takes' as const, scenes: null, startedAt: 1, halted: null }, shots: session.shots.map((one) => ({ ...one, seconds: 4, chosenTake: 'take' })) }
  const derived = deriveShot(shot, [...items, frame, lastFrame], 'sh')
  const take = ready('take', { kind: 'take', key: derived.key, check: { by: 'model', ok: true, problems: [], at: 1, ends: 'June sits.' }, for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh', role: null } })
  const pool = [...items, frame, lastFrame, take]
  assert(driveNext(shot, pool, () => false)?.act.kind === 'stitch', JSON.stringify(driveNext(shot, pool, () => false)))
  const film = ready('film', { kind: 'film', recipe: { kind: 'film', takes: [{ shot: 'sh', item: 'take', rev: 1 }], skipped: [], within: 'cut', between: 'dissolve', overlapFrames: 12 } })
  assert(driveNext(shot, [...pool, film], () => false) === null, 'a film of these takes is the end')
})

test('the workspace NSFW switch alone turns adult LoRAs on and off: the script\'s for a bare stated adult, a shot\'s own adult ones', () => {
  const { session: both, items } = story()
  // June (34) alone and wearing nothing; the shot has an adult LoRA of its own and one that is not adult
  const june: ScriptsSession = {
    ...both,
    settings: { ...both.settings, adult: true, adultLoras: { picture: [{ name: 'flux3-klein/bare.safetensors', strength: 0.9, triggers: ['b4re'], adult: true }], video: [{ name: 'minimax-h3/sex.safetensors', strength: 0.8, triggers: ['s3x'], adult: true }] } },
    scenes: both.scenes.map((scene) => ({ ...scene, present: scene.present.filter((one) => one !== 'kit'), start: Object.fromEntries(Object.entries(scene.start).filter(([one]) => one !== 'kit')) })),
    shots: both.shots.map((shot) => ({ ...shot, pictureLoras: [{ name: 'flux3-klein/pov.safetensors', strength: 1, adult: true }, { name: 'flux3-klein/look.safetensors', strength: 0.8 }] })),
  }
  const on = deriveShot(june, items, 'sh', undefined, { adult: true })
  assert(on.loras.picture.map((one) => one.name).join() === 'flux3-klein/pov.safetensors,flux3-klein/look.safetensors,flux3-klein/bare.safetensors', JSON.stringify(on.loras))
  assert(on.loras.video.map((one) => one.name).join() === 'minimax-h3/sex.safetensors' && on.prompt.includes('s3x'), on.prompt)
  assert(frameInstruction(june, on, 'first', { edit: 'caption' }).instruction.startsWith('b4re.'), 'the adult LoRA\'s trigger opens the scene drawing')
  const off = deriveShot(june, items, 'sh')
  assert(off.loras.picture.map((one) => one.name).join() === 'flux3-klein/look.safetensors' && !off.loras.video.length && !off.prompt.includes('s3x'), JSON.stringify(off.loras))
  assert(on.key !== off.key, 'switching it makes the take out of date')
  // dressed, nobody is bare: only the shot's own LoRAs
  const start = june.scenes[0]!.start
  assert(showsBareAdult(june, start) && !showsBareAdult(june, { june: { ...start.june!, wearing: ['coat'] } }), 'June is bare until she wears something')
  // a character's drawing: the adult picture LoRAs for a bare one on the edit engine only
  assert(drawingAdultLoras(june, 'bare', true).length === 1 && !drawingAdultLoras(june, 'bare', false).length && !drawingAdultLoras(june, 'underwear', true).length)
})

test('a shot that holds more than its seconds is listed in story order with its fix', () => {
  const { session } = story()
  const crowded: ScriptsSession = {
    ...session, shots: session.shots.map((shot) => ({
      ...shot, seconds: 4,
      events: [...shot.events, { kind: 'line', id: 'l1', speaker: 'june', text: 'I have been waiting here for a very long time tonight, you know.', how: '' }],
    })),
  }
  const found = pacingProblems(crowded)
  assert(found.length === 1 && found[0]!.code === 'pacing' && /^Rushed: .* about \d+ s in real time/.test(found[0]!.message), JSON.stringify(found))
  assert(!pacingProblems({ ...session, shots: session.shots.map((shot) => ({ ...shot, seconds: 4 })) }).length, 'a short action in the shortest take is fine')
})

test('camera words in their usual forms reach the camera\'s own values', () => {
  assert(angleOf('eye') === 'front' && angleOf('Eye level') === 'front' && angleOf('high angle') === 'top' && angleOf('low angle shot') === 'low' && angleOf('over the shoulder') === 'over-shoulder')
  assert(heightOf('eye level') === 'eye' && heightOf('ground') === 'low' && heightOf('overhead') === 'high')
  assert(framingOf('close-up') === 'close' && framingOf('Medium shot') === 'medium' && framingOf('extreme close up') === 'extreme-close' && framingOf('establishing') === 'wide')
  assert(moveOf('dolly in') === 'push-in' && moveOf('pull back') === 'pull-out' && moveOf('locked off') === 'static' && moveOf('pan left') === 'pan-left')
  assert(angleOf('sideways-ish') === null, 'an unknown word is left for the check to refuse')
})

test('a LoRA named by the start of its title, or by its words, is the one installed', async () => {
  const { loraNamed } = await import('../../src/plugins/video/scripts/server/agent/loras.ts')
  const installed = [
    { name: 'flux3-klein/flux3klein_lora_b!gb0dy.safetensors', title: 'B!G BODY – Figure Enhancer | FLUX 3 Klein v1', triggers: ['b!gb0dy'] },
    { name: 'flux3-klein/penis.safetensors', title: 'Penis Flux.3-Image Klein', triggers: [] },
  ]
  assert(loraNamed(installed, 'B!G BODY', 'picture', 'x').name === 'flux3-klein/flux3klein_lora_b!gb0dy.safetensors')
  assert(loraNamed(installed, 'penis klein', 'picture', 'x').name === 'flux3-klein/penis.safetensors')
  let refused = false
  try { loraNamed(installed, 'klein', 'picture', 'x') } catch { refused = true }
  assert(refused, 'a word two LoRAs share names neither')
})

test('each character\'s own adult LoRAs go on the pictures showing them bare, with everyone\'s', () => {
  const { session: both, items } = story()
  const lena = { ...both.entities.find((one) => one.id === 'june')!, adultLoras: [{ name: 'flux3-klein/her-body.safetensors', strength: 0.9, adult: true }] }
  const session: ScriptsSession = {
    ...both,
    entities: both.entities.map((one) => one.id === 'june' ? lena : one),
    settings: { ...both.settings, adult: true, adultLoras: { picture: [{ name: 'flux3-klein/bare.safetensors', strength: 0.8, adult: true }], video: [] } },
    scenes: both.scenes.map((scene) => ({ ...scene, present: scene.present.filter((one) => one !== 'kit'), start: Object.fromEntries(Object.entries(scene.start).filter(([one]) => one !== 'kit')) })),
  }
  const on = deriveShot(session, items, 'sh', undefined, { adult: true })
  assert(on.loras.picture.map((one) => one.name).join() === 'flux3-klein/bare.safetensors,flux3-klein/her-body.safetensors', JSON.stringify(on.loras.picture))
  assert(drawingAdultLoras(session, 'bare', true, lena).map((one) => one.name).join() === 'flux3-klein/bare.safetensors,flux3-klein/her-body.safetensors')
  assert(drawingAdultLoras(session, 'bare', true, null).map((one) => one.name).join() === 'flux3-klein/bare.safetensors', 'someone else gets only everyone\'s')
})

test('a shot told only in words is drawn as the moment its words open on, not as a standing state that never heard them', async () => {
  const { session: both, items } = story()
  const { wordsMoment } = await import('../../src/plugins/video/scripts/domain/derive.ts')
  const words = 'June leans back against the booth and laughs, her head tipped to the ceiling.'
  const session: ScriptsSession = {
    ...both,
    scenes: both.scenes.map((scene) => ({ ...scene, present: scene.present.filter((one) => one !== 'kit'), start: Object.fromEntries(Object.entries(scene.start).filter(([one]) => one !== 'kit')) })),
    shots: both.shots.map((shot) => ({ ...shot, events: [{ kind: 'action', id: 'a', subject: 'june', verb: 'other', object: null, to: null, hand: null, text: words, changes: null }] })),
  }
  assert(wordsMoment(session, session.shots[0]!, 'first')?.text === words)
  const derived = deriveShot(session, items, 'sh')
  const frame = frameInstruction(session, derived, 'first', { edit: 'caption' })
  assert(frame.instruction.includes(`The picture is the moment the shot opens on: ${words}`), frame.instruction)
  // no posture of the state beside the words (it may be stale under words the rules cannot follow, and the picture would show June twice)
  assert(!/June sits/.test(frame.instruction), frame.instruction)
})

test('a scene drawing keeps what it was composed from and reads out of date when the shot changes, and the drive composes it again', async () => {
  const { frameKeyOf, frameStale } = await import('../../src/plugins/video/scripts/domain/derive.ts')
  const { driveNext } = await import('../../src/plugins/video/scripts/domain/drive.ts')
  const { session: both, items } = story()
  const session: ScriptsSession = { ...both, drive: { goal: 'make it', until: 'takes', scenes: null, startedAt: 1, halted: null } }
  const before = deriveShot(session, items, 'sh')
  const frame = ready('frame-1', { kind: 'frame', for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh', role: 'first' }, recipe: { frameKey: frameKeyOf(session, items, before, 'first', null) } })
  const pool = [...items, frame]
  assert(frameStale(session, pool, frame, deriveShot(session, pool, 'sh')) === null, 'just composed: current')
  const changed: ScriptsSession = { ...session, shots: session.shots.map((shot) => ({ ...shot, events: [{ kind: 'action', id: 'b', subject: 'june', verb: 'other', object: null, to: null, hand: null, text: 'June stretches her arms above her head and yawns.', changes: null }] })) }
  const now = deriveShot(changed, pool, 'sh')
  assert(frameStale(changed, pool, frame, now) !== null, 'the shot changed: out of date')
  assert(driveNext(changed, pool, () => false)?.act.kind === 'frame', JSON.stringify(driveNext(changed, pool, () => false)))
  // one composed before keys were kept is left alone
  const older = { ...frame, recipe: {} }
  assert(frameStale(changed, [...items, older], older, now) === null)
})
