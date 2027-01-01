import { test } from 'bun:test'
import type { ScriptsItem, ScriptsSession } from '../../src/plugins/video/scripts/contracts/types.ts'
import { defaultState, newEntity, newScene, newSession, newShot } from '../../src/plugins/video/scripts/domain/defaults.ts'
import {
  captionPrompt, clipWords, deriveShot, drawingPrompt, frameExpectation, frameInstruction, plateSide, sexOf, sideSeen, largestSubset, lookChain, subjectNotes, lookChange, lookInstruction, sceneLook, sourceSet, viewInstruction, withoutWorn, wornWords,
} from '../../src/plugins/video/scripts/domain/derive.ts'
import { driveClosing, driveFlags, driveNext } from '../../src/plugins/video/scripts/domain/drive.ts'
import { expectationsOf } from '../../src/plugins/video/scripts/domain/check.ts'
import { environmentWords } from '../../src/plugins/video/scripts/domain/conditions.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

let counter = 0
const id = () => `id-${++counter}`
const ready = (itemId: string, over: Partial<ScriptsItem> = {}): ScriptsItem => ({
  id: itemId, kind: 'drawing', state: 'ready', label: itemId, rev: 1, error: null, media: null,
  for: { entity: null, appearance: null, drawing: null, view: null, shot: null, role: null }, recipe: null, inputs: [], key: null, createdAt: 1, updatedAt: 1, ...over,
})

/**
 * Mia and Theo in the bedroom over three scenes: Mia in her dress over her bra and panties, then in the bra and panties alone, then in
 * her wig alone; Theo in nothing. Mia's, Theo's and the room's drawings are made; no outfit is drawn.
 */
function story(): { session: ScriptsSession; items: ScriptsItem[] } {
  const session = newSession({ id: 's', name: 'T', now: 1, preset: 'draft', imageEngine: 'qwen-image' })
  session.story = { ...session.story, medium: 'realistic photograph', style: 'Warm bedside lamp light, 35mm lens, shallow depth of field' }
  const mia = { ...newEntity({ id: 'mia', kind: 'character', name: 'Mia', now: 1, card: 'A young woman, fair skin, long honey-blonde hair worn loose (the cosplay wig is separate).' }, id), age: 20 }
  const theo = { ...newEntity({ id: 'theo', kind: 'character', name: 'Theo', now: 1, card: 'A young man with short dark hair.' }, id), age: 23 }
  const dress = newEntity({ id: 'dress', kind: 'outfit', name: 'Mia\'s violet dress', now: 1, card: 'A violet velvet dress.' }, id)
  const bra = newEntity({ id: 'bra', kind: 'outfit', name: 'Mia\'s black lace bra', now: 1, card: 'A black lace bra.' }, id)
  const panties = newEntity({ id: 'panties', kind: 'outfit', name: 'Mia\'s black lace panties', now: 1, card: 'Black lace panties.' }, id)
  const wig = newEntity({ id: 'wig', kind: 'outfit', name: 'Mia\'s silver-blonde cosplay wig', now: 1, card: 'A long wavy silver-blonde wig.' }, id)
  const room = newEntity({ id: 'room', kind: 'place', name: 'Bedroom', now: 1, card: 'A small bedroom.' }, id)
  const items: ScriptsItem[] = []
  for (const entity of [mia, theo, room]) {
    for (const drawing of entity.appearances[0]!.drawings) {
      drawing.item = `${entity.id}-${drawing.view}`
      items.push(ready(drawing.item, { for: { entity: entity.id, appearance: entity.appearances[0]!.id, drawing: drawing.id, view: drawing.view, shot: null, role: null } }))
    }
  }
  session.entities = [mia, theo, dress, bra, panties, wig, room]
  const scene = (sceneId: string, wearing: string[]) => newScene({
    id: sceneId, title: sceneId, now: 1, place: 'room', present: ['mia', 'theo'],
    start: { mia: { ...defaultState(mia), wearing }, theo: { ...defaultState(theo), wearing: [] } },
  })
  session.scenes = [scene('sc1', ['dress', 'bra', 'panties']), scene('sc2', ['bra', 'panties']), scene('sc3', ['wig'])]
  const line = (shot: string) => [{ kind: 'line' as const, id: `${shot}-l`, speaker: 'mia', text: 'Hi.', how: '' }]
  session.shots = [
    newShot({ id: 'sh1', scene: 'sc1', now: 1, seconds: 4, events: line('sh1') }), newShot({ id: 'sh1b', scene: 'sc1', now: 1, seconds: 4, events: line('sh1b') }),
    newShot({ id: 'sh2', scene: 'sc2', now: 1, seconds: 4, events: line('sh2') }), newShot({ id: 'sh3', scene: 'sc3', now: 1, seconds: 4, events: line('sh3') }),
  ]
  session.drive = { goal: 'make it', until: 'takes', scenes: null, startedAt: 1, halted: null }
  return { session, items }
}

/** The look item made for a look. */
const made = (itemId: string, look: { set: string; key: string; wearing: string[] }): ScriptsItem =>
  ready(itemId, { recipe: { made: 'dressed', dressed: { entity: 'mia', appearance: 'x', view: 'front', wearing: look.wearing, from: null, set: look.set, key: look.key } }, for: { entity: 'mia', appearance: null, drawing: null, view: 'front', shot: null, role: null } })

const targetOf = (session: ScriptsSession, items: readonly ScriptsItem[], shot: string) => deriveShot(session, items, shot).looks.find((look) => look.target)!

test('looks are made least covered first: a smaller set before a larger one it is inside, which is dressed from it by putting on', () => {
  assert(sourceSet([{ wearing: ['a', 'b'] }, { wearing: ['b', 'c'] }], ['b', 'c', 'd'])?.wearing.join() === 'b,c', 'the most shared')
  assert(sourceSet([{ wearing: ['a', 'b'] }, { wearing: ['b', 'c'] }], ['b'])?.wearing.join() === 'b,c', 'a tie goes to the latest')
  assert(sourceSet([{ wearing: ['a'] }], ['z']) === null, 'nothing shared: the front')
  assert(lookChain([['t', 's', 'k', 'h'], ['t', 's', 'k']]).map((set) => set.join()).join(' | ') === 'k,s,t | h,k,s,t', 'the helmet goes on last, never comes off')
  assert(lookChain([['a', 'b', 'x'], ['a', 'b', 'y']]).map((set) => set.join()).join(' | ') === 'a,b | a,b,x | a,b,y', 'a shared core is made first')
  assert(largestSubset([{ wearing: ['a'] }, { wearing: ['a', 'b'] }, { wearing: ['c'] }], ['a', 'b', 'd'])?.wearing.join() === 'a,b')
  const { session, items } = story()
  // Mia's sets: dress over underwear (scene 1), the underwear alone (scene 2), the wig alone (scene 3)
  const under = targetOf(session, items, 'sh2')
  assert(under.from === null && under.source === 'mia-front' && under.wearing.join() === 'bra,panties', JSON.stringify(under))
  const dressed = deriveShot(session, items, 'sh1').looks
  assert(dressed.length === 2 && dressed[0]!.key === under.key && !dressed[0]!.uses.length && dressed[1]!.from?.key === under.key && dressed[1]!.source === null, 'the dress goes on over the underwear look: ' + JSON.stringify(dressed))
  const withUnder = [...items, made('look-under', under)]
  assert(targetOf(session, withUnder, 'sh1').source === 'look-under', 'its one picture is the underwear look')
  const wig = targetOf(session, withUnder, 'sh3')
  assert(wig.from === null && wig.source === 'mia-front', 'the wig shares nothing: from the front')
  const first = targetOf(session, withUnder, 'sh1')
  // the same set in another shot is the same look, made once
  assert(targetOf(session, [...withUnder, made('look-1', first)], 'sh1b').item === 'look-1')
})

test('a look is made again when its front, a worn thing\'s card or the look it is dressed from changes', () => {
  const { session, items } = story()
  const first = targetOf(session, items, 'sh1')
  const redrawn = items.map((item) => item.id === 'mia-front' ? { ...item, rev: 2 } : item)
  assert(targetOf(session, redrawn, 'sh1').key !== first.key, 'a redrawn front')
  const recarded = { ...session, entities: session.entities.map((one) => one.id === 'dress' ? { ...one, card: 'A red dress.' } : one) }
  assert(targetOf(recarded, items, 'sh1').key !== first.key, 'a changed card')
  const rebra = { ...session, entities: session.entities.map((one) => one.id === 'bra' ? { ...one, card: 'A white bra.' } : one) }
  assert(targetOf(rebra, items, 'sh1').key !== first.key && targetOf(rebra, items, 'sh2').key !== targetOf(session, items, 'sh2').key, 'a look dressed from a changed look changes too')
})

test('a look\'s words say what comes off, what goes on, what shows underneath and what stays', () => {
  const { session } = story()
  const change = lookChange(session, ['dress', 'bra', 'panties'], ['bra', 'panties', 'wig'])
  assert(change.takeOff.join() === 'dress' && change.putOn.join() === 'wig' && change.showing.join() === 'bra,panties' && !change.stays.length, JSON.stringify(change))
  const kept = lookChange(session, ['bra', 'panties'], ['bra', 'panties', 'dress'])
  assert(kept.putOn.join() === 'dress' && !kept.showing.length && !kept.stays.length, 'covered by the dress, the underwear is not said: ' + JSON.stringify(kept))
  const words = lookInstruction(session, 'Mia', ['dress', 'bra', 'panties'], ['bra', 'panties', 'wig'])
  assert(/Take off: Mia's violet dress\./.test(words) && /Put on: Mia's silver-blonde cosplay wig \(a long wavy silver-blonde wig\)\./.test(words), words)
  assert(/Now showing underneath: Mia's black lace bra \(a black lace bra\)/.test(words) && /the wig goes on over the hair/.test(words) && /image 1/.test(words) && !/image 2/.test(words), words)
  const fromFront = lookInstruction(session, 'Mia', null, ['dress', 'bra', 'panties'])
  assert(/Put on: Mia's violet dress/.test(fromFront) && /plain underwear in the picture is replaced/.test(fromFront) && /the hair stays exactly the same/.test(fromFront), fromFront)
})

test('no worn thing is drawn, and no garment picture goes into a look, a scene drawing or a take', () => {
  const { session, items } = story()
  const first = targetOf(session, items, 'sh1')
  const pool = [...items, made('look-1', first)]
  const derived = deriveShot(session, pool, 'sh1')
  assert(!derived.needs.some((need) => ['dress', 'bra', 'panties', 'wig'].includes(need.entity)), 'worn outfits need no drawing')
  assert(derived.needs.filter((need) => need.entity === 'mia').map((need) => need.view).join() === 'front', 'Mia dressed needs her front only')
  const plan = frameInstruction(session, derived, 'first', { edit: 'instruction' })
  assert(plan.base === 'room-wide' && plan.references.join() === 'look-1,theo-front', JSON.stringify(plan))
  assert(!/the clothes in image/.test(plan.instruction) && /Mia is the person in image 2/.test(plan.instruction), plan.instruction)
  assert(derived.references.map((one) => one.item).filter((item) => item !== 'room-wide').sort().join() === 'look-1,theo-front', JSON.stringify(derived.references.map((one) => one.item)))
  // a close shot uses the look's own face view, dressed from the look's front
  const close = { ...session, shots: session.shots.map((shot) => shot.id === 'sh1' ? { ...shot, camera: { ...shot.camera, framing: 'close' as const } } : shot) }
  const face = deriveShot(close, pool, 'sh1').looks.find((look) => look.target && look.entity === 'mia')!
  assert(face.view === 'face' && face.source === 'look-1' && face.from?.key === first.key, JSON.stringify(face))
  // the drive dresses her from her front and never draws a garment
  const step = driveNext(session, items, () => false)
  assert(step?.act.kind === 'look', JSON.stringify(step))
})

test('references are rendered in the medium alone; scene drawings and takes add the style', () => {
  const { session, items } = story()
  const mia = session.entities[0]!
  const front = drawingPrompt(session, 'mia', mia.appearances[0]!.id, 'front', null, { body: 'bare' }).prompt
  assert(/^realistic photograph/i.test(front) && !/lamp|35mm|depth of field/i.test(front), front)
  const dress = session.entities.find((one) => one.id === 'dress')!
  const garment = drawingPrompt(session, 'dress', dress.appearances[0]!.id, 'front', null).prompt
  assert(!/lamp|35mm/i.test(garment) && /no mannequin/.test(garment) && !/invisible mannequin/.test(viewInstruction('back', 'outfit')), garment)
  assert(sceneLook(session) === 'realistic photograph. Warm bedside lamp light, 35mm lens, shallow depth of field')
  const look = targetOf(session, items, 'sh1')
  const derived = deriveShot(session, [...items, made('look-1', look)], 'sh1')
  assert(/lamp light/.test(frameInstruction(session, derived, 'first').instruction) && derived.words.style.startsWith('realistic photograph'), derived.words.style)
})

test('a script draws nothing before its medium is set: the drive asks Bit for it first', () => {
  const { session, items } = story()
  const none = { ...session, story: { ...session.story, medium: '' } }
  const step = driveNext(none, items, () => false)
  assert(step?.act.kind === 'bit' && step.hint.startsWith('set_story(medium='), JSON.stringify(step))
})

test('a character\'s own drawings leave out what it wears in the story: the wig never becomes her hair', () => {
  const { session } = story()
  const words = wornWords(session, 'mia')
  assert(words.includes('wig') && words.includes('silver-blonde') && words.includes('dress'), JSON.stringify(words))
  const mia = session.entities[0]!
  const front = drawingPrompt(session, 'mia', mia.appearances[0]!.id, 'front', null, { body: 'bare' }).prompt
  assert(!/wig|silver/i.test(front) && /honey-blonde/.test(front), front)
  const caption = 'A young woman standing bare. Her hair is long and wavy, silver-blonde, falling past her waist. Her eyes are blue.'
  const stripped = withoutWorn(caption, words)
  assert(stripped.dropped === 1 && stripped.text === 'A young woman standing bare. Her eyes are blue.', JSON.stringify(stripped))
  assert(!wornWords(session, 'theo').length, 'Theo wears nothing in the story')
})

test('a base front that is not bare covers the chest and hips: a woman in a crop top and briefs, a man in an undershirt and boxer briefs', () => {
  const { session } = story()
  const mia = session.entities[0]!
  const theo = session.entities[1]!
  const her = drawingPrompt(session, 'mia', mia.appearances[0]!.id, 'front', null, { body: 'underwear' })
  assert(/crop top and plain briefs/.test(her.prompt) && /covering the chest and hips/.test(her.prompt) && /topless/.test(her.negative), her.prompt)
  const him = drawingPrompt(session, 'theo', theo.appearances[0]!.id, 'front', null, { body: 'underwear' }).prompt
  assert(/undershirt and plain boxer briefs/.test(him), him)
  const anyone = { ...session, entities: session.entities.map((one) => one.id === 'theo' ? { ...one, card: 'A tall figure with short dark hair.' } : one) }
  assert(/crop top and plain briefs/.test(drawingPrompt(anyone, 'theo', theo.appearances[0]!.id, 'front', null, { body: 'underwear' }).prompt), 'unknown: both covered')
})

test('indoors, the weather is only what is seen outside; outdoors it is all said', () => {
  const rainy = { space: 'indoor' as const, weather: { rain: 'rain' as const, wind: 'light' as const, temperature: 'cold' as const }, cover: 'none' as const, surface: 'wet' as const }
  const inside = environmentWords({ conditions: rainy, time: 'night', place: 'shop' }, 'Record shop')
  assert(inside === 'Indoors at Record shop at night. Outside, rain falls steadily.', inside)
  const outside = environmentWords({ conditions: { ...rainy, space: 'outdoor' }, time: '', place: 'street' }, 'the street')
  assert(/Rain falls steadily\. There is no cover/.test(outside) && /The ground is wet/.test(outside), outside)
})

test('subject notes are cut at a clause or a word, never mid-word', () => {
  const card = 'A broad-shouldered man in his forties with a full black beard covering his jaw, deep-set dark eyes under heavy brows, a small straight nose and a scar across his left cheek.'
  const notes = subjectNotes({ kind: 'character', card, age: 44 })
  assert(!/\b(cover|straig)\.$/.test(notes) && notes.length <= 170 && notes.endsWith('.'), notes)
  assert(clipWords('one two three four', 9) === 'one two.', clipWords('one two three four', 9))
})

test('a scene drawing is one edit: the plate and one look each, everyone placed by the state, apart when apart, counted, the camera said', () => {
  const { session, items } = story()
  const room = session.entities.find((one) => one.id === 'room')!
  room.zones = [{ id: 'counter', name: 'Counter', description: 'Against the back wall; staff stand behind it.', x: 500, y: 300 }, { id: 'door', name: 'Door', description: '', x: 100, y: 300 }]
  session.scenes = session.scenes.map((scene) => scene.id === 'sc1' ? { ...scene, start: { mia: { ...scene.start.mia!, where: { zone: 'door', on: null } }, theo: { ...scene.start.theo!, where: { zone: 'counter', on: null } } } } : scene)
  session.shots = session.shots.map((shot) => shot.id === 'sh1' ? { ...shot, camera: { ...shot.camera, angle: 'over-shoulder' as const, subject: 'theo' } } : shot)
  const look = targetOf(session, items, 'sh1')
  const derived = deriveShot(session, [...items, made('look-1', look)], 'sh1')
  const plan = frameInstruction(session, derived, 'first', { edit: 'instruction' })
  assert(plan.base === 'room-wide' && plan.references.join() === 'look-1,theo-front', JSON.stringify(plan.references))
  const words = plan.instruction
  assert(/Mia is the person in image 2: keep them exactly as drawn there, once/.test(words) && /Theo is the person in image 3/.test(words), words)
  assert(/Theo stands at the counter[^.]*\(Counter: against the back wall; staff stand behind it\)/.test(words), words)
  assert(/Mia and Theo are several steps apart, each at their own place/.test(words) && /Exactly these 2 people and nobody else/.test(words), words)
  assert(/over Mia's shoulder: Mia is near the camera with their back to it, and Theo faces the camera/.test(words) && !/, over the shoulder/.test(words), words)
  assert(words.indexOf('Keep the place') < words.indexOf('is the person in') && words.indexOf('is the person in') < words.indexOf('several steps apart') && words.indexOf('apart') < words.indexOf('Exactly these'), 'the order: setting, who, placing, apart, camera, count')
  // a continued shot starts from the take before: no side plate is drawn for it, only a shot composing its own frame gets one
  const sided = { ...session, settings: { ...session.settings, flow: 'continuous' as const }, shots: session.shots.map((shot) => ({ ...shot, camera: { ...shot.camera, side: 'door' } })) }
  const needsOf = (shot: string) => deriveShot(sided, items, shot).needs.filter((need) => need.entity === 'room').map((need) => need.side)
  assert(needsOf('sh1').join() === 'door' && needsOf('sh1b').join() === '', JSON.stringify([needsOf('sh1'), needsOf('sh1b')]))
})

test('a cut inside a scene is composed from the end of the take before it, not the plate; dressed as the look, no garment named', () => {
  const { session, items } = story()
  const look = targetOf(session, items, 'sh1')
  // the look it is dressed from (the underwear alone) is made too
  const pool = [...items, made('look-under', targetOf(session, items, 'sh2')), made('look-1', look)]
  // shot 1b follows shot 1 in its scene without continuing it: a cut
  const before = deriveShot(session, pool, 'sh1b')
  assert(before.cuts && before.wantsFrame && before.cutFrom === null, JSON.stringify({ cuts: before.cuts, cutFrom: before.cutFrom }))
  // with no take before it, the drive renders shot 1 first instead of drawing the room again
  const step = driveNext({ ...session, drive: { ...session.drive!, shots: ['sh1b'] } }, pool, () => false)
  assert(step?.act.kind === 'bit' && step.hint === 'render(shots=[1])', JSON.stringify(step))
  const take = ready('take-1', { kind: 'take', for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh1', role: null } })
  const chosen = { ...session, shots: session.shots.map((shot) => shot.id === 'sh1' ? { ...shot, chosenTake: 'take-1' } : shot) }
  const cut = deriveShot(chosen, [...pool, take], 'sh1b')
  assert(cut.cutFrom?.take === 'take-1', JSON.stringify(cut.cutFrom))
  const plan = frameInstruction(chosen, cut, 'first', { edit: 'instruction' })
  assert(plan.base === 'take-1#end' && !plan.references.includes('room-wide'), JSON.stringify(plan))
  assert(/image 1 is the scene a moment earlier: keep this room, its furniture, its light and the time of day exactly/.test(plan.instruction), plan.instruction)
  assert(/dressed exactly as in image 2, every piece of clothing/.test(plan.instruction) && !/violet dress|lace bra/.test(plan.instruction), plan.instruction)
  // the people are already in the end frame: their pictures only show who they are
  assert(/Mia is already in image 1; image 2 shows her face and clothes: the same one woman, never a second/.test(plan.instruction), plan.instruction)
  assert(/Exactly these 2 people and nobody else/.test(plan.instruction), plan.instruction)
  // a scene's first shot keeps the plate
  assert(frameInstruction(chosen, deriveShot(chosen, [...pool, take], 'sh1'), 'first').base === 'room-wide')
  // the take's words keep naming what the framing shows
  assert(/violet dress/.test(deriveShot(chosen, [...pool, take], 'sh1').prompt), 'takes keep their garment words')
})

test('a shot uses each person\'s look at its start: a put-on during the shot is not worn yet and is held; a take-off is still worn', () => {
  const session = newSession({ id: 's', name: 'T', now: 1, preset: 'draft', imageEngine: 'qwen-image' })
  session.story.medium = 'realistic photograph'
  const tom = { ...newEntity({ id: 'tom', kind: 'character', name: 'Tomas', now: 1, card: 'A young man.' }, id), age: 18 }
  const jacket = newEntity({ id: 'jacket', kind: 'outfit', name: "Tomas's jacket", now: 1, card: 'A denim jacket.' }, id)
  const helmet = newEntity({ id: 'helmet', kind: 'outfit', name: "Tomas's helmet", now: 1, card: 'A blue bicycle helmet.' }, id)
  const street = newEntity({ id: 'street', kind: 'place', name: 'Street', now: 1, card: 'A quiet street.' }, id)
  const items: ScriptsItem[] = []
  for (const entity of [tom, helmet, street]) {
    for (const drawing of entity.appearances[0]!.drawings) {
      drawing.item = `${entity.id}-${drawing.view}`
      items.push(ready(drawing.item, { for: { entity: entity.id, appearance: entity.appearances[0]!.id, drawing: drawing.id, view: drawing.view, shot: null, role: null } }))
    }
  }
  session.entities = [tom, jacket, helmet, street]
  const act = (shot: string, verb: 'put-on' | 'take-off') => newShot({ id: shot, scene: shot === 'on' ? 'a' : 'b', now: 1, seconds: 4, events: [{ kind: 'action', id: `${shot}-e`, subject: 'tom', verb, object: 'helmet', to: null, hand: null, text: '', changes: null }] })
  session.scenes = [
    // wearing the helmet at first, so a look with it exists and comes earlier in the story
    newScene({ id: 'b', title: 'B', now: 1, place: 'street', present: ['tom'], start: { tom: { ...defaultState(tom), wearing: ['jacket', 'helmet'] } } }),
    newScene({ id: 'a', title: 'A', now: 1, place: 'street', present: ['tom', 'helmet'], start: { tom: { ...defaultState(tom), wearing: ['jacket'], hands: { left: { action: 'holding', target: 'helmet' }, right: { action: 'free', target: null } } }, helmet: { ...defaultState(helmet), heldBy: { entity: 'tom', hand: 'left' } } } }),
  ]
  session.shots = [act('off', 'take-off'), act('on', 'put-on')]
  const lookItems = (shot: string) => {
    const pool = [...items]
    for (let round = 0; round < 3; round++) for (const look of deriveShot(session, pool, shot).looks) if (!pool.some((one) => one.id === `look-${look.wearing.join('+')}`)) pool.push(ready(`look-${look.wearing.join('+')}`, { recipe: { made: 'dressed', dressed: { entity: 'tom', appearance: 'x', view: 'front', wearing: look.wearing, from: null, set: look.set, key: look.key } } }))
    return pool
  }
  const on = deriveShot(session, lookItems('on'), 'on')
  const frame = frameInstruction(session, on, 'first')
  assert(frame.references.includes('look-jacket') && !frame.references.includes('look-helmet+jacket') && frame.references.includes('helmet-front'), 'put on during the shot: the start look, the helmet held: ' + JSON.stringify(frame.references))
  assert(on.references.some((one) => one.item === 'look-jacket') && !on.references.some((one) => one.item === 'look-helmet+jacket'), 'the take too')
  const off = deriveShot(session, lookItems('off'), 'off')
  assert(frameInstruction(session, off, 'first').references.includes('look-helmet+jacket'), 'taken off during the shot: still worn at its start')
})

/** The story with Mia's looks made, Theo by his front; shot 1 has a chosen ready take. */
function made1() {
  const { session, items } = story()
  const pool = [...items, made('look-under', targetOf(session, items, 'sh2')), made('look-1', targetOf(session, items, 'sh1'))]
  const take = ready('take-1', { kind: 'take', for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh1', role: null } })
  const chosen = { ...session, shots: session.shots.map((shot) => shot.id === 'sh1' ? { ...shot, chosenTake: 'take-1' } : shot) }
  return { session: chosen, items: [...pool, take] }
}
const close = (session: ScriptsSession, shot: string, subject: string): ScriptsSession =>
  ({ ...session, shots: session.shots.map((one) => one.id === shot ? { ...one, camera: { ...one.camera, framing: 'close' as const, subject } } : one) })

test('a close still on one person shows that person alone; its count expects one; a take of it still expects everyone', () => {
  const { session, items } = made1()
  const solo = close(session, 'sh1b', 'theo')
  const derived = deriveShot(solo, items, 'sh1b')
  const plan = frameInstruction(solo, derived, 'first')
  assert(plan.references.join() === 'theo-face', JSON.stringify(plan.references))
  assert(/Exactly this one person and nobody else: nobody else is in the frame/.test(plan.instruction) && !/Mia/.test(plan.instruction), plan.instruction)
  const still = frameExpectation(solo, derived, 'first')
  assert(still.max === 1 && still.min === 1, JSON.stringify(still))
  assert(expectationsOf(solo, derived.states.start, derived.states.end, 'close').max === 2, 'a take of a close shot may show both')
  // a scene-opening frame alike
  const opening = close(session, 'sh1', 'mia')
  const openingPlan = frameInstruction(opening, deriveShot(opening, items, 'sh1'), 'first')
  assert(!openingPlan.references.some((item) => item.startsWith('theo')) && openingPlan.undrawn.join() === 'mia', 'only Mia, whose close look is still to be made: ' + JSON.stringify(openingPlan))
})

const counted = (people: number[], max: number) => ({ by: 'rules' as const, ok: false, problems: [`${max} expected`], at: 1, rules: { ok: false, problems: [] }, signals: { frames: 1, counted: 1, people, expected: { min: max, max, partial: false } } })

test('a cut whose picture is still over its count continues the take before; an opening is composed once more, then used', () => {
  const { session, items } = made1()
  const drive = { ...session.drive!, shots: ['sh1b'], startedAt: 0 }
  const frame = ready('f-cut', { kind: 'frame', createdAt: 5, check: counted([3, 3], 2), for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh1b', role: 'first' } })
  const step = driveNext({ ...session, drive }, [...items, frame], () => false)
  assert(step?.act.kind === 'continue' && step.act.shot === 'sh1b' && /Shot 2's cut picture showed 3 people where at most 2 fit, twice: it now continues the take before/.test(step.act.reason), JSON.stringify(step))
  // once it continues, it renders from the take before: no frame
  const continuing = { ...session, drive, shots: session.shots.map((shot) => shot.id === 'sh1b' ? { ...shot, continues: true } : shot) }
  assert(driveNext(continuing, [...items, frame], () => false)?.act.kind === 'render')
  // a scene's opening frame over its count: once more, then used as it is
  const open = { ...session, drive: { ...session.drive!, shots: ['sh1'], startedAt: 0 }, shots: session.shots.map((shot) => shot.id === 'sh1' ? { ...shot, chosenTake: null } : shot) }
  const over = (id: string, at: number) => ready(id, { kind: 'frame', createdAt: at, check: counted([3, 3], 2), for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh1', role: 'first' } })
  const again = driveNext(open, [...items.filter((item) => item.id !== 'take-1'), over('o1', 5)], () => false)
  assert(again?.act.kind === 'frame' && again.act.role === 'first', JSON.stringify(again))
  const used = driveNext(open, [...items.filter((item) => item.id !== 'take-1'), over('o1', 5), over('o2', 6)], () => false)
  assert(used?.act.kind === 'render', JSON.stringify(used))
  // the closing turn says what was left flagged
  const flags = driveFlags(open, [...items, over('o1', 5), over('o2', 6)], ['Shot 2 now continues the take before'])
  assert(flags.some((one) => /scene 1 shot 1's first frame: 3 people found where at most 2 fit, twice/.test(one)) && flags.includes('Shot 2 now continues the take before'), JSON.stringify(flags))
  assert(/say each of them to the user: .*scene 1 shot 1/.test(driveClosing('make it', { halted: null }, flags)))
})

test('a continued shot says a new framing as a camera move: in to a close shot of its subject, back to a wide shot', () => {
  const { session, items } = made1()
  const continuous = { ...session, settings: { ...session.settings, flow: 'continuous' as const } }
  const tighter = close(continuous, 'sh1b', 'mia')
  const inWords = deriveShot(tighter, items, 'sh1b').words.shots[0]!.text
  assert(/From where it was, the camera moves in to a close shot of \{\{Mia\}\}|From where it was, the camera moves in to a close shot of Mia/.test(inWords), inWords)
  const wider = { ...continuous, shots: continuous.shots.map((shot) => shot.id === 'sh1b' ? { ...shot, camera: { ...shot.camera, framing: 'wide' as const } } : shot) }
  assert(/the camera pulls back to a wide shot/.test(deriveShot(wider, items, 'sh1b').words.shots[0]!.text))
  assert(/The camera holds where it was/.test(deriveShot(continuous, items, 'sh1b').words.shots[0]!.text), 'same framing, static: it holds')
  const pushed = { ...tighter, shots: tighter.shots.map((shot) => shot.id === 'sh1b' ? { ...shot, camera: { ...shot.camera, move: 'push-in' as const } } : shot) }
  assert(/the camera pushes in to a close shot of/.test(deriveShot(pushed, items, 'sh1b').words.shots[0]!.text), 'a stated move keeps its words, with where it ends')
})

test('a worn thing\'s own picture is that one item alone, square', () => {
  const { session } = story()
  const wig = session.entities.find((one) => one.id === 'wig')!
  const words = drawingPrompt(session, 'wig', wig.appearances[0]!.id, 'front', null).prompt
  assert(/Product photo of a long wavy silver-blonde wig/.test(words) && /no other clothes, no person, no mannequin, no body, no hanger/.test(words) && !/laid flat/.test(words), words)
})

test('sexOf reads boy, lad, girl, lady and the like; a frames take says who is who with their notes', () => {
  assert(sexOf({ card: 'A slight, lanky teenage boy with curly hair.' }) === 'man' && sexOf({ card: 'An old lady in a shawl.' }) === 'woman' && sexOf({ card: 'A slight teenager.' }) === 'person')
  const { session, items } = made1()
  const frames = { ...session, shots: session.shots.map((shot) => shot.id === 'sh1' ? { ...shot, model: 'frames' as const } : shot) }
  const text = deriveShot(frames, [...items, ready('f1', { kind: 'frame', for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh1', role: 'first' } })], 'sh1').words.shots[0]!.text
  assert(/Theo(\}\})? is a 23-year-old man, a young man with short dark hair/.test(text), text)
})

test('a line sits after the sentences before it, counted as the writer counts them (an outdoor scene says several in one)', () => {
  const { session, items } = made1()
  const outdoor = { ...session, scenes: session.scenes.map((scene) => ({ ...scene, conditions: { space: 'outdoor' as const, weather: { rain: 'rain' as const, wind: 'light' as const, temperature: 'cold' as const }, cover: 'none' as const, surface: 'wet' as const } })) }
  const act = (id: string, text: string) => ({ kind: 'action' as const, id, subject: 'theo', verb: 'other' as const, object: null, to: null, hand: null, text, changes: null })
  const line = { kind: 'line' as const, id: 'l', speaker: 'mia', text: 'It is quiet.', how: '' }
  const shots = (events: ScriptsSession['shots'][number]['events']) => ({ ...outdoor, shots: outdoor.shots.map((shot) => shot.id === 'sh1' ? { ...shot, model: 'references' as const, events } : shot) })
  const detailed = (text: string) => text.slice(text.indexOf('detailed_description'))
  const between = detailed(deriveShot(shots([act('a', 'Theo coasts to a stop.'), line, act('b', 'Theo grins.')]), items, 'sh1').prompt)
  assert(between.indexOf('coasts to a stop') < between.indexOf('It is quiet') && between.indexOf('It is quiet') < between.indexOf('grins'), between)
  const after = detailed(deriveShot(shots([act('a', 'Theo straightens up.'), line]), items, 'sh1').prompt)
  assert(after.indexOf('straightens up') < after.indexOf('It is quiet'), after)
})

test('a scene-opening frame is drawn at its framing: the plate gives the place, a closer camera fills the frame', () => {
  const { session, items } = made1()
  const at = (framing: 'wide' | 'medium' | 'close') => {
    const framed = { ...session, shots: session.shots.map((shot) => shot.id === 'sh1' ? { ...shot, camera: { ...shot.camera, framing } } : shot) }
    return frameInstruction(framed, deriveShot(framed, items, 'sh1'), 'first').instruction
  }
  assert(/Keep the place, its camera angle and its light as image 1 shows them/.test(at('wide')), at('wide'))
  const medium = at('medium')
  assert(/The place is the one image 1 shows: the same walls, floor, furniture and light\. The camera stands closer than in image 1/.test(medium) && /the people fill the frame from the waist up/.test(medium) && !/Keep the place, its camera angle/.test(medium), medium)
  assert(/head and shoulders fill the frame/.test(at('close')), at('close'))
})

test('a side plate is a side of the room only, for a scene opening only, said once', () => {
  const { session, items } = made1()
  assert(plateSide(session, "behind Elias's shoulder") === null && plateSide(session, 'behind Theo') === null && plateSide(session, 'from the far end of the long room by the old ovens') === null)
  assert(plateSide(session, 'from the bread racks') === 'from the bread racks' && sideSeen('from the bread racks') === 'seen from the bread racks' && sideSeen('the door') === 'seen from the door')
  const sided = { ...session, shots: session.shots.map((shot) => ({ ...shot, camera: { ...shot.camera, side: 'from the bread racks' } })) }
  const sides = (shot: string) => deriveShot(sided, items, shot).needs.filter((need) => need.entity === 'room').map((need) => need.side ?? 'main').join()
  assert(sides('sh1') === 'from the bread racks' && sides('sh1b') === 'main', 'a cut never needs a side plate: ' + sides('sh1b'))
  // a side plate whose count failed after its redo gives way to the main plate
  const room = sided.entities.find((one) => one.id === 'room')!
  const slot = { id: 'side-slot', view: 'wide' as const, side: 'from the bread racks', item: 'side-plate' }
  const withSlot = { ...sided, entities: sided.entities.map((one) => one.id === 'room' ? { ...one, appearances: one.appearances.map((look, at) => at ? look : { ...look, drawings: [...look.drawings, slot] }) } : one) }
  const failed = ready('side-plate', { check: { by: 'rules', ok: false, problems: ['nobody expected, 1 person found'], at: 1, rules: { ok: false, problems: [] }, signals: { frames: 1, counted: 1, people: [1, 1], expected: { min: 0, max: 0, partial: false } } }, for: { entity: 'room', appearance: room.appearances[0]!.id, drawing: 'side-slot', view: 'wide', shot: null, role: null } })
  assert(deriveShot(withSlot, [...items, failed], 'sh1').needs.filter((need) => need.entity === 'room').map((need) => need.side ?? 'main').join() === 'main')
})

test('a frame of one person needs only that person\'s looks; frames-task words keep an object\'s name in the sentence\'s case', () => {
  const { session, items } = made1()
  const solo = close(session, 'sh1', 'theo')
  assert(!deriveShot(solo, items, 'sh1').looks.length, 'Mia\'s looks are not needed for a close still of Theo')
  const sack = newEntity({ id: 'sack', kind: 'object', name: 'Empty canvas sack', now: 1, card: 'An empty canvas sack.' }, id)
  const withSack = { ...session, entities: [...session.entities, sack], shots: session.shots.map((shot) => shot.id === 'sh1' ? { ...shot, model: 'frames' as const, events: [{ kind: 'action' as const, id: 'a', subject: 'theo', verb: 'other' as const, object: null, to: null, hand: null, text: 'Theo lays the empty canvas sack on the table.', changes: null }] } : shot) }
  const text = deriveShot(withSack, [...items, ready('f1', { kind: 'frame', for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh1', role: 'first' } })], 'sh1').words.shots[0]!.text
  assert(/Theo lays the empty canvas sack on the table/.test(text) && !/\{\{/.test(text), text)
})

test('a voice without a sample is spoken from its words: the warning says so', () => {
  const { session, items } = made1()
  const problem = deriveShot(session, items, 'sh1').problems.find((one) => /voice sample/.test(one.message))
  assert(problem && /the line is spoken in a voice made from the voice words/.test(problem.message) && problem.fix === 'Add a voice sample in World to keep one voice', JSON.stringify(problem))
})

test('a caption never replaces the body rule', () => {
  const { session } = story()
  const told = captionPrompt(session, 'theo', 'A stocky man standing in trousers.', 'front', 'underwear')
  assert(/^A stocky man standing in trousers\. Wearing only plain neutral underwear covering the chest and hips: a plain fitted undershirt and plain boxer briefs/.test(told.prompt) && /One person alone/.test(told.prompt) && /topless/.test(told.negative), JSON.stringify(told))
})

test('a cut waits while the take it cuts from is being made again', () => {
  const { session, items } = made1()
  const drive = { ...session.drive!, shots: ['sh1b'], startedAt: 0 }
  const again = ready('take-2', { kind: 'take', state: 'running', for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh1', role: null } })
  const step = driveNext({ ...session, drive }, [...items, again], () => false)
  assert(step?.act.kind === 'wait' && step.act.items.join() === 'take-2', JSON.stringify(step))
})

test('the closing flags name a flagged drawing as what it is', () => {
  const { session, items } = made1()
  const look = targetOf(session, items, 'sh1')
  const flagged = (id: string, over: Partial<ScriptsItem>) => ready(id, { check: { by: 'rules', ok: false, problems: ['one person expected, 0 people found'], at: 1, rules: { ok: false, problems: [] }, signals: { frames: 1, counted: 1, people: [0, 0], expected: { min: 1, max: 1, partial: false } } }, ...over })
  const face = flagged('face', { recipe: { made: 'dressed', dressed: { entity: 'mia', appearance: 'x', view: 'face', wearing: look.wearing, from: null, set: 's', key: 'k' } }, for: { entity: 'mia', appearance: null, drawing: null, view: 'face', shot: null, role: null } })
  const plate = flagged('room-wide', { for: items.find((one) => one.id === 'room-wide')!.for })
  const flags = driveFlags(session, [...items.filter((one) => one.id !== 'room-wide'), face, plate])
  assert(flags.some((one) => one.startsWith("Mia's close-up look: one person expected, 0 people found, twice")) && flags.some((one) => one.startsWith('the place picture of Bedroom')), JSON.stringify(flags))
})
