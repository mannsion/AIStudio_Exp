import { test } from 'bun:test'
import type { ScriptsItem, ScriptsSession } from '../../src/plugins/video/scripts/contracts/types.ts'
import { defaultState, newEntity, newScene, newSession, newShot } from '../../src/plugins/video/scripts/domain/defaults.ts'
import { clothesProblems, deriveShot, drawingPrompt, sheetSlots, shotTime } from '../../src/plugins/video/scripts/domain/derive.ts'
import { garmentsNamed } from '../../src/plugins/video/scripts/domain/clothes.ts'
import { driveNext } from '../../src/plugins/video/scripts/domain/drive.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

let counter = 0
const id = () => `id-${++counter}`
const ready = (itemId: string): ScriptsItem => ({
  id: itemId, kind: 'drawing', state: 'ready', label: itemId, rev: 1, error: null, media: null,
  for: { entity: null, appearance: null, drawing: null, view: null, shot: null, role: null }, recipe: null, inputs: [], key: null, createdAt: 1, updatedAt: 1,
})

/** June, bare, wears her uniform (an outfit) and sits in the booth with the cup: every drawing made unless `drawn` is false. */
function story(drawn = true): { session: ScriptsSession; items: ScriptsItem[] } {
  const session = newSession({ id: 's', name: 'T', now: 1, preset: 'draft', imageEngine: 'krea2' })
  session.story.medium = 'realistic photograph'
  const june = newEntity({ id: 'june', kind: 'character', name: 'June', now: 1, card: 'A woman in her forties, short dark hair.' }, id)
  const uniform = newEntity({ id: 'uniform', kind: 'outfit', name: 'Grey uniform', now: 1, card: 'A grey waitress dress with a white apron.' }, id)
  const diner = newEntity({ id: 'diner', kind: 'place', name: 'Diner', now: 1, card: 'A small diner.' }, id)
  diner.zones = [{ id: 'booth', name: 'Booth', description: '', x: 300, y: 600 }]
  const items: ScriptsItem[] = []
  if (drawn) {
    for (const entity of [june, uniform, diner]) {
      for (const drawing of entity.appearances[0]!.drawings) {
        drawing.item = `${entity.id}-${drawing.view}`
        items.push(ready(drawing.item))
      }
    }
  }
  session.entities = [june, uniform, diner]
  session.scenes = [newScene({ id: 'sc', title: 'Closing', now: 1, place: 'diner', present: ['june'], start: { june: { ...defaultState(june), where: { zone: 'booth', on: null }, posture: 'sitting', wearing: ['uniform'] } } })]
  session.shots = [newShot({ id: 'sh', scene: 'sc', now: 1, seconds: 4, events: [{ kind: 'action', id: 'a', subject: 'june', verb: 'stand', object: null, to: null, hand: null, text: '', changes: null }] })]
  session.drive = { goal: 'make it', until: 'takes', scenes: null, startedAt: 1, halted: null }
  return { session, items }
}

/** June's dressed look in her uniform, made for the shot's look `key`. */
const lookItem = (key: string, set: string): ScriptsItem => ({ ...ready('look'), recipe: { made: 'dressed', dressed: { entity: 'june', appearance: 'x', view: 'front', wearing: ['uniform'], set, key } }, for: { entity: 'june', appearance: null, drawing: null, view: 'front', shot: null, role: null } })

test('a character is drawn bare and her clothes are an outfit of their own, worn in the shot through her dressed look', () => {
  const { session, items } = story()
  const undressed = deriveShot(session, items, 'sh')
  const look = undressed.looks[0]!
  assert(undressed.looks.length === 1 && look.entity === 'june' && look.wearing.join() === 'uniform' && look.state === 'missing', JSON.stringify(undressed.looks))
  assert(!undressed.references.some((one) => one.entity === 'uniform' || one.entity === 'june') && !undressed.ready, 'no loose garment, and no reference until the look is made')
  const derived = deriveShot(session, [...items, lookItem(look.key, look.set)], 'sh')
  assert(derived.references.some((one) => one.entity === 'june' && one.item === 'look') && !derived.references.some((one) => one.entity === 'uniform'), JSON.stringify(derived.references.map((one) => one.label)))
  assert(derived.prompt.includes('wearing'), derived.prompt)
  assert(!derived.problems.some((one) => /wears nothing/.test(one.message)), 'she is dressed')
  const bare = drawingPrompt(session, 'june', session.entities[0]!.appearances[0]!.id, 'front', null, { body: 'underwear' }).prompt
  assert(/underwear/.test(bare) && /neutral pose/.test(bare) && !/uniform/.test(bare), bare)
  assert(sheetSlots(session, session.entities[1]!).map((slot) => slot.view).join() === 'front,back', 'an outfit is drawn front and back')
})

test('a shot that starts seated wants its scene drawing, and the drive draws what it needs, then the scene, then one take', () => {
  const empty = story(false)
  const first = driveNext(empty.session, empty.items, () => false)
  assert(first?.act.kind === 'draw' && first.act.view === 'front', 'the drawings it needs come first: ' + JSON.stringify(first))
  const { session, items } = story()
  const derived = deriveShot(session, items, 'sh')
  assert(derived.wantsFrame, 'a seated start wants a scene drawing')
  const dress = driveNext(session, items, () => false)
  assert(dress?.act.kind === 'look' && dress.act.set === derived.looks[0]!.set, 'then her dressed look: ' + JSON.stringify(dress))
  items.push(lookItem(derived.looks[0]!.key, derived.looks[0]!.set))
  assert(driveNext(session, items, () => false)?.act.kind === 'frame', 'then the scene drawing')
  const frame: ScriptsItem = { ...ready('frame'), kind: 'frame', check: { by: 'model', ok: true, problems: [], at: 1 }, for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh', role: 'first' } }
  const last: ScriptsItem = { ...ready('frame-last'), kind: 'frame', check: { by: 'model', ok: true, problems: [], at: 1 }, for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh', role: 'last' } }
  const next = driveNext(session, [...items, frame, last], () => false)
  assert(next?.act.kind === 'render' && next.hint === 'render(shots=[1])', JSON.stringify(next))
})

test('words that take off a garment no take-off removes are flagged with the call that adds it, and the drive does not stop for it', () => {
  const { session, items } = story()
  const said: ScriptsSession = { ...session, shots: session.shots.map((shot) => ({ ...shot, events: [{ kind: 'action', id: 'a', subject: 'june', verb: 'other', object: null, to: null, hand: null, text: 'June stands bare by the booth.', changes: null }] })) }
  const found = clothesProblems(said)
  assert(found.length === 1 && found[0]!.code === 'clothes' && /Grey uniform/.test(found[0]!.message) && found[0]!.call === 'set_events(shot=1, append=true, events=[{subject:"June", verb:"take-off", object:"Grey uniform"}])', JSON.stringify(found))
  const step = driveNext(said, items, () => false)
  assert(step && !step.step.startsWith('undress') && step.act.kind !== 'bit', JSON.stringify(step))
  // with the take-off there is nothing to flag
  const off: ScriptsSession = { ...said, shots: said.shots.map((shot) => ({ ...shot, events: [...shot.events, { kind: 'action', id: 'b', subject: 'june', verb: 'take-off', object: 'uniform', to: null, hand: null, text: '', changes: null }] })) }
  assert(!clothesProblems(off).length, JSON.stringify(clothesProblems(off)))
  // a word-only action and the bookkeeping event after it: the words play it, the bookkeeping adds a moment
  assert(shotTime(off.shots[0]!.events).seconds === 3.5, JSON.stringify(shotTime(off.shots[0]!.events)))
  // possessives name the garment, and what a garment is outweighs a word two share
  const outfits = [{ name: "Mara's steel chastity bra" }, { name: "Mara's steel chastity belt" }]
  assert(garmentsNamed("Theo springs the belt's padlock and eases the steel away", outfits).map((one) => one.name).join() === "Mara's steel chastity belt")
})

test('a continued shot after a judged take opens on how that take really ends, not on the rules start', () => {
  const { session, items } = story()
  const second = newShot({ id: 'sh2', scene: 'sc', now: 1, seconds: 4, events: [{ kind: 'action', id: 'w', subject: 'june', verb: 'other', object: null, to: null, hand: null, text: 'June wipes the table.', changes: null }] })
  const take: ScriptsItem = { ...ready('t1'), kind: 'take', for: { entity: null, appearance: null, drawing: null, view: null, shot: 'sh', role: null }, check: { by: 'model', ok: true, problems: [], at: 1, ends: 'June stands bare by the booth, the uniform on the floor.' } }
  const continuous: ScriptsSession = { ...session, settings: { ...session.settings, flow: 'continuous' }, shots: [{ ...session.shots[0]!, chosenTake: 't1' }, second] }
  const judged = deriveShot(continuous, [...items, take], 'sh2').prompt
  assert(/As the last shot ends/.test(judged) && !/\bwears?\b|wearing/i.test(judged.split('summary:')[1] ?? judged), judged)
  const unjudged = deriveShot(continuous, [...items, { ...take, check: { by: 'model', ok: true, problems: [], at: 1 } }], 'sh2').prompt
  assert(/\bwears\b|wearing/i.test(unjudged), unjudged)
})

test('free words take a garment off only when they say it of that garment', async () => {
  const { garmentsChanging } = await import('../../src/plugins/video/scripts/domain/clothes.ts')
  const outfits = [{ name: "Tomas's blue bicycle helmet" }, { name: "Lena's jacket" }, { name: "Ines's coverall" }, { name: "Sam's white helmet" }]
  const off = (words: string) => garmentsChanging(words, outfits, 'off').map((one) => one.name).join()
  assert(off('Tomas, the boy with freckles on the blue bicycle, pushes off the kerb with his right foot and pedals out into the middle of the empty road.') === '', 'a bicycle is not the helmet, and pushing off is not taking off')
  assert(off("Sam fastens the helmet's chin strap under his jaw with both hands and drops them to his sides.") === '', 'fastening and dropping hands takes nothing off')
  assert(off('Lena slides his jacket off.') === "Lena's jacket")
  assert(off('Tomas pulls off his blue bicycle helmet and holds it at his side.') === "Tomas's blue bicycle helmet")
  assert(off('Ines unzips her coverall and steps out of it.') === "Ines's coverall")
  for (const words of ['Tomas sits down on it.', 'Tomas puts his right foot down.', 'Ines drops the wrench.']) assert(off(words) === '', words)
  assert(garmentsChanging('Tomas puts his blue bicycle helmet back on.', outfits, 'on').length === 1)
})
