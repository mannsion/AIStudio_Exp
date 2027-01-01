import { test } from 'bun:test'
import { applyChange, applyChanges, changeTarget, CHANGE_TYPES, entityByName } from '../../src/plugins/video/scripts/domain/changes.ts'
import { defaultCamera, defaultState, newEntity, newScene, newSession, newShot } from '../../src/plugins/video/scripts/domain/defaults.ts'
import type { ScriptsChange, ScriptsSession } from '../../src/plugins/video/scripts/contracts/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
function rejects(operation: () => unknown, match: string) {
  try { operation() } catch (error) {
    assert(error instanceof Error && error.message.includes(match), String(error))
    return
  }
  throw new Error(`Expected operation to throw: ${match}`)
}

let counter = 0
const ctx = { now: 100, id: () => `id${++counter}` }
const base = () => newSession({ id: 's', name: 'S', now: 1, preset: 'final', imageEngine: 'qwen-image' })
const apply = (session: ScriptsSession, change: ScriptsChange) => applyChange(session, change, ctx)
const ids = (list: readonly { id: string }[]) => list.map((item) => item.id).join()

/** A script with a character, a place with a zone, an object, two scenes and three shots (a1, a2 in scene one; b1 in scene two). */
function story(): ScriptsSession {
  return applyChanges(base(), [
    { type: 'entity.add', entity: { id: 'june', kind: 'character', name: 'June', voice: 'low, warm' } },
    { type: 'entity.add', entity: { id: 'diner', kind: 'place', name: 'Diner' } },
    { type: 'entity.add', entity: { id: 'cup', kind: 'object', name: 'Cup' } },
    { type: 'zone.add', place: 'diner', zone: { id: 'booth', name: 'Booth' } },
    { type: 'scene.add', scene: { id: 'one', title: 'Morning', place: 'diner', present: ['june', 'cup'] } },
    { type: 'scene.add', scene: { id: 'two', title: 'Night' } },
    { type: 'shot.add', shot: { id: 'a1', scene: 'one' } },
    { type: 'shot.add', shot: { id: 'a2', scene: 'one' } },
    { type: 'shot.add', shot: { id: 'b1', scene: 'two' } },
  ], ctx)
}

test('rename, story and settings change the session and a repeat changes nothing', () => {
  let session = apply(base(), { type: 'rename', name: '  Late diner  ' })
  assert(session.name === 'Late diner' && session.updatedAt === 100, 'the name is trimmed and the session touched')
  assert(apply(session, { type: 'rename', name: 'Late diner' }) === session, 'the same name is the same session')
  rejects(() => apply(session, { type: 'rename', name: '   ' }), 'cannot be empty')
  session = apply(session, { type: 'story', patch: { logline: 'A waitress hides a letter.', style: undefined } })
  assert(session.story.logline === 'A waitress hides a letter.' && session.story.style === '', 'only the given fields change')
  session = apply(session, { type: 'settings', patch: { canvas: { width: 1000, height: 560 }, waitForApproval: false, imageModel: 'm.safetensors' } })
  assert(session.settings.canvas.width === 992 && session.settings.canvas.height === 576, 'the canvas snaps to 32')
  assert(!session.settings.waitForApproval && session.settings.imageModel === 'm.safetensors', 'settings merge')
  assert(apply(session, { type: 'settings', patch: { waitForApproval: false } }) === session, 'a setting already so is a no-op')
  rejects(() => apply(session, { type: 'settings', patch: { preset: '' } }), 'cannot be empty')
})

test('entities: add, update, duplicate names refused across kinds, remove cleans the script', () => {
  let session = story()
  const june = session.entities[0]!
  assert(june.appearances.length === 1 && june.appearances[0]!.label === 'As written' && june.appearances[0]!.drawings.length === 5, 'a character starts with one appearance and five view slots')
  assert(session.entities[1]!.appearances[0]!.drawings.map((drawing) => drawing.view).join() === 'wide,close', 'a place is drawn wide and close')
  rejects(() => apply(session, { type: 'entity.add', entity: { kind: 'object', name: 'JUNE' } }), 'already the name of a character')
  rejects(() => apply(session, { type: 'entity.add', entity: { kind: 'object', name: 'Mug', voice: 'deep' } }), 'Only a character has a voice')
  rejects(() => apply(session, { type: 'entity.add', entity: { kind: 'object', name: 'A {{b}}' } }), 'cannot hold')
  rejects(() => apply(session, { type: 'entity.update', id: 'cup', patch: { name: 'DINER' } }), 'already the name of a place')
  session = apply(session, { type: 'entity.update', id: 'june', patch: { name: 'June Hale', card: 'Thirties, tall.' } })
  assert(entityByName(session, '@june hale')?.id === 'june' && entityByName(session, 'June') === null, 'lookup by name ignores case and a leading @')
  assert(apply(session, { type: 'entity.update', id: 'june', patch: { card: 'Thirties, tall.' } }) === session, 'an unchanged card is a no-op')

  // June is in scene one, favoured by a shot's camera, and a start state points at the cup and the booth
  session = apply(session, { type: 'scene.update', id: 'one', patch: { appearances: { june: session.entities[0]!.appearances[0]!.id }, start: {
    june: { ...defaultState(june), where: { zone: 'booth', on: null }, hands: { left: { action: 'holding', target: 'cup' }, right: { action: 'free', target: null } } },
    cup: { ...defaultState(session.entities[2]!), heldBy: { entity: 'june', hand: 'left' } },
  } } })
  session = apply(session, { type: 'shot.update', id: 'a1', patch: { camera: { subject: 'june' } as never } })
  const rev = session.shots[0]!.rev
  const removed = apply(session, { type: 'entity.remove', id: 'june' })
  const scene = removed.scenes[0]!
  assert(removed.entities.length === 2 && !scene.present.includes('june') && !('june' in scene.appearances) && !('june' in scene.start), 'June leaves the scene')
  assert(scene.start.cup!.heldBy === null, 'the cup is no longer held by her')
  assert(removed.shots[0]!.camera.subject === null && removed.shots[0]!.rev === rev + 1, 'the camera lets go of her and the shot is revised')
  const noPlace = apply(session, { type: 'entity.remove', id: 'diner' })
  assert(noPlace.scenes[0]!.place === null && noPlace.scenes[0]!.start.june!.where.zone === null, 'removing a place clears the scene’s place and its zones in states')
  rejects(() => apply(session, { type: 'entity.remove', id: 'nobody' }), 'no entity')
})

test('appearances: add, update, remove keep one and clean the scenes', () => {
  let session = story()
  session = apply(session, { type: 'appearance.add', entity: 'june', appearance: { id: 'soaked', label: 'Soaked', description: 'Hair wet.', scenes: ['two'] } })
  const june = () => session.entities[0]!
  assert(june().appearances.length === 2 && june().appearances[1]!.drawings.length === 5, 'a new appearance has its view slots')
  rejects(() => apply(session, { type: 'appearance.add', entity: 'june', appearance: { label: 'soaked' } }), 'already')
  rejects(() => apply(session, { type: 'appearance.add', entity: 'june', appearance: { label: 'Wet', scenes: ['nope'] } }), 'not in the script')
  session = apply(session, { type: 'appearance.update', entity: 'june', id: 'soaked', patch: { label: 'Drenched', scenes: [] } })
  assert(june().appearances[1]!.label === 'Drenched' && june().appearances[1]!.scenes.length === 0, 'label and scenes change')
  session = apply(session, { type: 'scene.update', id: 'two', patch: { present: ['june'], appearances: { june: 'soaked' }, start: { june: { ...defaultState(june()), appearance: 'soaked' } } } })
  session = apply(session, { type: 'appearance.remove', entity: 'june', id: 'soaked' })
  assert(june().appearances.length === 1, 'the appearance is gone')
  assert(!('june' in session.scenes[1]!.appearances) && session.scenes[1]!.start.june!.appearance === null, 'scenes forget it')
  rejects(() => apply(session, { type: 'appearance.remove', entity: 'june', id: june().appearances[0]!.id }), 'at least one appearance')
})

test('drawings: set finds the slot by view and side', () => {
  let session = story()
  const appearance = session.entities[0]!.appearances[0]!
  const front = appearance.drawings.find((drawing) => drawing.view === 'front')!
  session = apply(session, { type: 'drawing.set', entity: 'june', appearance: appearance.id, view: 'front', side: null, item: 'pic1' })
  const slot = () => session.entities[0]!.appearances[0]!.drawings
  assert(slot().length === 5 && slot().find((drawing) => drawing.id === front.id)!.item === 'pic1', 'the existing slot takes the picture')
  session = apply(session, { type: 'drawing.set', entity: 'june', appearance: appearance.id, view: 'side', side: 'left', item: 'pic3' })
  assert(slot().length === 6 && slot().at(-1)!.side === 'left', 'another side of a valid view makes a new slot')
  rejects(() => apply(session, { type: 'drawing.set', entity: 'june', appearance: appearance.id, view: 'wide', side: null, item: 'x' }), 'not drawn in the "wide" view')
  session = apply(session, { type: 'drawing.set', entity: 'june', appearance: appearance.id, view: 'front', side: null, item: null })
  assert(slot().find((drawing) => drawing.id === front.id)!.item === null, 'clearing the slot')
})

test('zones: add, update, remove (places only, names unique in the place)', () => {
  let session = story()
  rejects(() => apply(session, { type: 'zone.add', place: 'june', zone: { name: 'Door' } }), 'not a place')
  rejects(() => apply(session, { type: 'zone.add', place: 'diner', zone: { name: 'booth' } }), 'zone called')
  session = apply(session, { type: 'zone.add', place: 'diner', zone: { name: 'Counter', x: 800, y: 600 } })
  assert(session.entities[1]!.zones.length === 2 && session.entities[1]!.zones[1]!.x === 800, 'the zone is added')
  rejects(() => apply(session, { type: 'zone.add', place: 'diner', zone: { name: 'Far', x: 2000 } }), 'between 0 and 1000')
  session = apply(session, { type: 'zone.update', place: 'diner', id: 'booth', patch: { description: 'By the window.', y: 200 } })
  assert(session.entities[1]!.zones[0]!.description === 'By the window.' && session.entities[1]!.zones[0]!.y === 200, 'the zone is updated')
  session = apply(session, { type: 'zone.remove', place: 'diner', id: 'booth' })
  assert(session.entities[1]!.zones.length === 1, 'the zone is removed')
})

test('scenes: a soundscape is kept, changed, cleared and must be text', () => {
  let session = story()
  session = apply(session, { type: 'scene.add', scene: { id: 'zero', title: 'Before', sound: 'rain on tin' } })
  assert(session.scenes.find((scene) => scene.id === 'zero')!.sound === 'rain on tin', 'a scene added with a sound keeps it')
  session = apply(session, { type: 'scene.update', id: 'zero', patch: { sound: 'distant traffic' } })
  assert(session.scenes.find((scene) => scene.id === 'zero')!.sound === 'distant traffic', 'the sound is changed')
  session = apply(session, { type: 'scene.update', id: 'zero', patch: { sound: '' } })
  assert(!('sound' in session.scenes.find((scene) => scene.id === 'zero')!), 'an empty sound clears the field')
  rejects(() => apply(session, { type: 'scene.update', id: 'zero', patch: { sound: 5 as unknown as string } }), 'must be text')
  rejects(() => apply(session, { type: 'scene.add', scene: { id: 'bad', title: 'Bad', sound: 5 as unknown as string } }), 'must be text')
})

test('scenes: add at an index, update, move (shots follow), remove (shots go)', () => {
  let session = story()
  session = apply(session, { type: 'scene.add', scene: { id: 'zero', title: 'Before' }, index: 0 })
  assert(ids(session.scenes) === 'zero,one,two', 'a scene goes where it is told')
  assert(session.scenes[0]!.timePassed === false && session.scenes[0]!.prose === '', 'a new scene has the defaults')
  rejects(() => apply(session, { type: 'scene.add', scene: { id: 'zero', title: 'Again' } }), 'exists already')
  rejects(() => apply(session, { type: 'scene.update', id: 'one', patch: { place: 'june' } }), 'not a place')
  rejects(() => apply(session, { type: 'scene.update', id: 'one', patch: { present: ['ghost'] } }), 'not in the World')
  session = apply(session, { type: 'scene.update', id: 'one', patch: { time: 'early morning, rain', title: 'Dawn' } })
  assert(session.scenes[1]!.title === 'Dawn' && session.scenes[1]!.time === 'early morning, rain', 'a scene is updated')
  assert(apply(session, { type: 'scene.update', id: 'one', patch: { title: 'Dawn' } }) === session, 'an unchanged scene is a no-op')
  session = apply(session, { type: 'scene.move', id: 'two', index: 0 })
  assert(ids(session.scenes) === 'two,zero,one' && ids(session.shots) === 'b1,a1,a2', 'moving a scene regroups its shots')
  const clone = apply(session, { type: 'scene.add', scene: { title: 'Same title' } })
  assert(clone.scenes.length === 4 && apply(clone, { type: 'scene.add', scene: { title: 'Same title' } }).scenes.length === 5, 'scene titles need not be unique')
  session = apply(session, { type: 'scene.remove', id: 'one' })
  assert(ids(session.scenes) === 'two,zero' && ids(session.shots) === 'b1', 'removing a scene removes its shots')
})

test('shots: add last or at an index, re-home, choose a take, remove', () => {
  let session = story()
  session = apply(session, { type: 'shot.add', shot: { id: 'a0', scene: 'one' }, index: 0 })
  session = apply(session, { type: 'shot.add', shot: { id: 'a3', scene: 'one', seconds: 8 }, index: 99 })
  assert(ids(session.shots) === 'a0,a1,a2,a3,b1' && session.shots[3]!.seconds === 8 && session.shots[3]!.rev === 1, 'shots are placed within their scene')
  rejects(() => apply(session, { type: 'shot.add', shot: { scene: 'ghost' } }), 'no scene')
  rejects(() => apply(session, { type: 'shot.add', shot: { id: 'a0', scene: 'one' } }), 'exists already')
  session = apply(session, { type: 'shot.move', id: 'b1', scene: 'one', index: 1 })
  assert(ids(session.shots) === 'a0,b1,a1,a2,a3' && session.shots[1]!.scene === 'one' && session.shots[1]!.rev === 2, 'a shot moved to another scene lands where told and is revised')
  session = apply(session, { type: 'shot.move', id: 'a3', scene: 'one', index: 0 })
  assert(ids(session.shots) === 'a3,a0,b1,a1,a2' && session.shots[0]!.rev === 1, 'a shot moved within its scene keeps its revision')
  assert(apply(session, { type: 'shot.move', id: 'a3', scene: 'one', index: 0 }) === session, 'moving a shot where it is is a no-op')
  session = apply(session, { type: 'shot.choose', id: 'a1', take: 'take1' })
  assert(session.shots[3]!.chosenTake === 'take1' && session.shots[3]!.rev === 1, 'choosing a take does not revise the shot')
  session = apply(session, { type: 'shot.choose', id: 'a1', take: null })
  assert(session.shots[3]!.chosenTake === null, 'a take can be unchosen')
  session = apply(session, { type: 'shot.remove', id: 'a3' })
  assert(ids(session.shots) === 'a0,b1,a1,a2', 'the shot is removed')
  rejects(() => apply(session, { type: 'shot.remove', id: 'a3' }), 'no shot')
})

test('shot.update bumps rev only for fields that shape the render', () => {
  let session = story()
  const rev = () => session.shots[0]!.rev
  session = apply(session, { type: 'shot.update', id: 'a1', patch: { name: 'Opening' } })
  assert(rev() === 1 && session.shots[0]!.name === 'Opening', 'a name is not render-shaping')
  session = apply(session, { type: 'shot.update', id: 'a1', patch: { chosenTake: 'take9' } })
  assert(rev() === 1, 'the chosen take is not render-shaping')
  session = apply(session, { type: 'shot.update', id: 'a1', patch: { seconds: 7 } })
  assert(rev() === 2, 'the length is')
  session = apply(session, { type: 'shot.update', id: 'a1', patch: { camera: { framing: 'close' } as never } })
  assert(rev() === 3 && session.shots[0]!.camera.framing === 'close' && session.shots[0]!.camera.angle === defaultCamera().angle, 'a camera patch merges and revises')
  session = apply(session, { type: 'shot.update', id: 'a1', patch: { events: [
    { kind: 'action', id: 'e1', subject: 'june', verb: 'sit', object: null, to: 'booth', hand: null, text: '', changes: null },
    { kind: 'line', id: 'e2', speaker: 'june', text: 'Morning.', how: 'quietly' },
  ] } })
  assert(rev() === 4 && session.shots[0]!.events.length === 2, 'events are')
  const again = apply(session, { type: 'shot.update', id: 'a1', patch: { events: structuredClone(session.shots[0]!.events), seconds: 7 } })
  assert(again === session, 'the same events and length are a no-op')
  session = apply(session, { type: 'shot.update', id: 'a1', patch: { model: 'frames', continues: true } })
  assert(rev() === 5, 'the model and continuing are')
  session = apply(session, { type: 'shot.update', id: 'a1', patch: { pins: { first: 'frame1', last: null, references: null } } })
  assert(rev() === 6 && session.shots[0]!.pins.first === 'frame1', 'pins are')
  session = apply(session, { type: 'shot.update', id: 'a1', patch: { promptOverride: 'My words.' } })
  assert(rev() === 7, 'the prompt override is')
  session = apply(session, { type: 'shot.update', id: 'a1', patch: { scene: 'two' } })
  const moved = session.shots.find((shot) => shot.id === 'a1')!
  assert(moved.rev === 8 && ids(session.shots) === 'a2,b1,a1', 'another scene revises the shot and puts it last in the new scene')
  rejects(() => apply(session, { type: 'shot.update', id: 'a1', patch: { seconds: 0 } }), 'between 1 and 120')
  rejects(() => apply(session, { type: 'shot.update', id: 'a1', patch: { camera: { subject: 'ghost' } as never } }), 'not in the World')
  rejects(() => apply(session, { type: 'shot.update', id: 'a1', patch: { events: [{ kind: 'action', id: 'x', subject: 'june', verb: 'fly' } as never] } }), 'not a verb')
  rejects(() => apply(session, { type: 'shot.update', id: 'a1', patch: { events: [{ kind: 'line', id: 'x', speaker: 'june', text: '', how: '' }, { kind: 'line', id: 'x', speaker: 'june', text: '', how: '' }] } }), 'have the id')
})

test('the drive and the agent overrides', () => {
  let session = story()
  assert(apply(session, { type: 'drive.halt', reason: 'x' }) === session && apply(session, { type: 'drive.clear' }) === session, 'halting or clearing no drive is a no-op')
  session = apply(session, { type: 'drive.start', drive: { goal: 'Make the first scene', until: 'drawings', scenes: ['one'] } })
  assert(session.drive?.startedAt === 100 && session.drive.halted === null && session.drive.until === 'drawings', 'the drive starts')
  rejects(() => apply(session, { type: 'drive.start', drive: { goal: 'x', until: 'everything' as never, scenes: null } }), 'Where the drive stops')
  rejects(() => apply(session, { type: 'drive.start', drive: { goal: 'x', until: 'story', scenes: ['ghost'] } }), 'not in the script')
  session = apply(session, { type: 'drive.halt', reason: 'A drawing failed.' })
  assert(session.drive?.halted === 'A drawing failed.', 'the drive halts with its reason')
  session = apply(session, { type: 'drive.clear' })
  assert(session.drive === null, 'the drive is cleared')
  session = apply(session, { type: 'overrides', overrides: { tools: { render: false } } })
  assert(session.overrides?.tools?.render === false, 'overrides are kept')
  session = apply(session, { type: 'overrides', overrides: null })
  assert(session.overrides === null, 'overrides can be taken back')
})

test('applyChanges is all or nothing, changeTarget names the id, every type is known', () => {
  const session = story()
  rejects(() => applyChanges(session, [{ type: 'rename', name: 'Renamed' }, { type: 'entity.add', entity: { kind: 'object', name: 'june' } }], ctx), 'already the name')
  assert(session.name === 'S', 'the session handed in is untouched')
  const both = applyChanges(session, [{ type: 'rename', name: 'Renamed' }, { type: 'shot.remove', id: 'b1' }], ctx)
  assert(both.name === 'Renamed' && both.shots.length === 2, 'changes apply in order')
  assert(applyChanges(session, [], ctx) === session, 'no changes is the same session')
  assert(changeTarget({ type: 'shot.update', id: 'a1', patch: {} }) === 'a1' && changeTarget({ type: 'shot.add', shot: { scene: 'one', id: 'zz' } }) === 'zz', 'a change is about its id')
  assert(changeTarget({ type: 'drawing.set', entity: 'june', appearance: 'app', view: 'front', side: null, item: null }) === 'app' && changeTarget({ type: 'rename', name: 'x' }) === null, 'drawings are about their appearance, the session about nothing')
  assert(Object.keys(CHANGE_TYPES).length === 29, 'every change type is listed')
  const spare = newEntity({ id: 'e', kind: 'object', name: 'Spare', now: 1 }, ctx.id)
  assert(spare.appearances[0]!.drawings.length === 3 && newScene({ id: 'sc', title: 'T', now: 5, time: 'night' }).time === 'night' && newShot({ id: 'sh', scene: 'sc', now: 5 }).camera.move === 'static', 'the defaults build as the brief says')
})

test('settings: flow, edit model and edit LoRAs, bare-reference LoRAs', () => {
  let session = apply(base(), { type: 'settings', patch: { flow: 'continuous', editModel: 'edit.safetensors', editLoras: [{ name: 'e.safetensors', strength: 0.5 }] } })
  assert(session.settings.flow === 'continuous' && session.settings.editModel === 'edit.safetensors', 'flow and edit model are set')
  assert(session.settings.editLoras?.length === 1, 'edit LoRAs are set')
  rejects(() => apply(session, { type: 'settings', patch: { flow: 'sideways' as never } }), 'The flow is one of')
  session = apply(session, { type: 'settings', patch: { editLoras: null as never, editModel: null } })
  assert(session.settings.editLoras === undefined && session.settings.editModel === null, 'null clears them')
  session = apply(session, { type: 'settings', patch: { adultDrawing: { engine: 'sdxl', model: null, loras: [{ name: 'a.safetensors', strength: 1 }] } } })
  assert(session.settings.adultDrawing?.loras?.[0]?.name === 'a.safetensors', 'bare-reference LoRAs are kept')
})

test('entity.update engines: set, partial, cleared, bare only on characters', () => {
  let session = story()
  session = apply(session, { type: 'entity.update', id: 'june', patch: { engines: { draw: { engine: 'flux', model: 'm', loras: [{ name: 'l', strength: 1 }] }, bare: { engine: 'sdxl' } } } })
  const june = session.entities.find((entity) => entity.id === 'june')!
  assert(june.engines?.draw?.engine === 'flux' && june.engines.draw.loras?.length === 1 && june.engines.bare?.engine === 'sdxl', 'engines are stored')
  assert(june.engines.edit === undefined, 'only the given ones are stored')
  session = apply(session, { type: 'entity.update', id: 'june', patch: { engines: { draw: null } } })
  assert(session.entities.find((entity) => entity.id === 'june')!.engines?.draw === undefined, 'null deletes a choice')
  session = apply(session, { type: 'entity.update', id: 'june', patch: { engines: null } })
  assert(session.entities.find((entity) => entity.id === 'june')!.engines === undefined, 'null deletes the field')
  rejects(() => apply(session, { type: 'entity.update', id: 'cup', patch: { engines: { bare: { engine: 'sdxl' } } } }), 'Only a character has bare')
  rejects(() => apply(session, { type: 'entity.update', id: 'cup', patch: { engines: { other: {} } as never } }), 'The engines are')
  apply(session, { type: 'entity.update', id: 'cup', patch: { engines: { draw: { engine: 'flux' } } } })
})

test('shot.update fresh is a flag and bumps rev', () => {
  const session = story()
  const before = session.shots.find((shot) => shot.id === 'a1')!
  const next = apply(session, { type: 'shot.update', id: 'a1', patch: { fresh: true } }).shots.find((shot) => shot.id === 'a1')!
  assert(next.fresh === true && next.rev === before.rev + 1, 'fresh is set and the revision rises')
  rejects(() => apply(session, { type: 'shot.update', id: 'a1', patch: { fresh: 'yes' as never } }), 'on or off')
})

test('a shot\'s sound is set, cleared by empty text and moves the revision', () => {
  let session = story()
  const rev = session.shots.find((shot) => shot.id === 'a1')!.rev
  session = apply(session, { type: 'shot.update', id: 'a1', patch: { sound: 'Her breath quickens, the bed creaks' } })
  const shot = session.shots.find((one) => one.id === 'a1')!
  assert(shot.sound === 'Her breath quickens, the bed creaks' && shot.rev === rev + 1, 'sound set and the shot stale')
  rejects(() => apply(session, { type: 'shot.update', id: 'a1', patch: { sound: 'x'.repeat(601) } }), 'at most 600')
  session = apply(session, { type: 'shot.update', id: 'a1', patch: { sound: '' } })
  assert(session.shots.find((one) => one.id === 'a1')!.sound === undefined, 'empty clears')
  session = apply(session, { type: 'shot.add', shot: { id: 'a3', scene: 'one', sound: 'Rain' } })
  assert(session.shots.find((one) => one.id === 'a3')!.sound === 'Rain', 'shot.add takes sound')
})

test('the settings take the checks and adult switches; a drive over the whole script as far as the takes keeps going', () => {
  const session = newSession({ id: 's', name: 'S', now: 1, preset: 'draft', imageEngine: 'qwen-image' })
  const ctx = { now: 2, id: () => 'x' }
  assert(session.settings.checks === undefined && session.settings.adult === undefined, 'older and new scripts read both as off')
  const on = applyChange(session, { type: 'settings', patch: { checks: true, adult: true } }, ctx)
  assert(on.settings.checks === true && on.settings.adult === true)
  let refused = false
  try { applyChange(session, { type: 'settings', patch: { checks: 'yes' as never } }, ctx) } catch { refused = true }
  assert(refused, 'checks is on or off')
  const whole = applyChange(session, { type: 'drive.start', drive: { goal: 'make it', until: 'takes', scenes: null, shots: null } }, ctx)
  assert(whole.drive?.endless === true, JSON.stringify(whole.drive))
  const asked = applyChange(session, { type: 'drive.start', drive: { goal: 'make it', until: 'takes', scenes: null, shots: null, endless: false } }, ctx)
  assert(!asked.drive?.endless)
  const story = applyChange(session, { type: 'drive.start', drive: { goal: 'write it', until: 'story', scenes: null } }, ctx)
  assert(!story.drive?.endless, 'a drive that stops before the takes does not keep going')
})

test('Go on: a halted drive goes on with the same goal and scope, counted from now; with no halted drive it is refused', () => {
  const session = newSession({ id: 's', name: 'Test', now: 1, preset: 'draft', imageEngine: 'qwen-image' })
  rejects(() => applyChange(session, { type: 'drive.resume' }, ctx), 'no halted drive')
  const halted: ScriptsSession = { ...session, drive: { goal: 'make it', until: 'takes', scenes: null, more: 2, startedAt: 5, halted: 'You stopped shot 1\'s take.' } }
  const resumed = applyChange(halted, { type: 'drive.resume' }, ctx)
  assert(resumed.drive?.halted === null && resumed.drive.goal === 'make it' && resumed.drive.until === 'takes' && resumed.drive.startedAt === 100 && resumed.drive.more === undefined, JSON.stringify(resumed.drive))
  const more = applyChange(applyChange(resumed, { type: 'drive.more' }, ctx), { type: 'drive.more' }, ctx)
  assert(more.drive?.more === 2)
  assert(CHANGE_TYPES['drive.resume'] && changeTarget({ type: 'drive.resume' }) === null)
})

test('memory keeps the outline and the size asked, cleaned', () => {
  const session = newSession({ id: 's', name: 'Test', now: 1, preset: 'draft', imageEngine: 'qwen-image' })
  const next = applyChange(session, {
    type: 'memory',
    memory: { plan: [], notes: [], outline: [{ id: 'o1', title: ' The door ', what: 'She comes home.' }, { id: 'o2', title: '', what: '' }], asked: { scenes: 8, shots: null, seconds: 180.4, words: '8 scenes, 3 minutes' } },
  }, ctx)
  assert(next.memory?.outline?.length === 1 && next.memory.outline[0]!.title === 'The door', JSON.stringify(next.memory))
  assert(next.memory?.asked?.scenes === 8 && next.memory.asked.seconds === 180 && next.memory.asked.shots === null, JSON.stringify(next.memory?.asked))
  const plain = applyChange(next, { type: 'memory', memory: { plan: [], notes: [] } }, ctx)
  assert(plain.memory?.outline === undefined && plain.memory?.asked === undefined, 'a memory without them has none')
})
