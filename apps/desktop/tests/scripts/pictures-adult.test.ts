import { test } from 'bun:test'
import type { AppCatalog } from '../../src/lib/catalog/schema.ts'
import type { ScriptsSession } from '../../src/plugins/video/scripts/contracts/types.ts'
import { adultOf, defaultState, editOn, newEntity, newScene, newSession, newShot } from '../../src/plugins/video/scripts/domain/defaults.ts'
import { bodyOf, deriveShot, drawingAdultLoras, isStatedAdult, needsStandardTools, showsBareAdult } from '../../src/plugins/video/scripts/domain/derive.ts'
import { builtInFor, DEFAULT_EDIT_ENGINE } from '../../src/plugins/video/scripts/domain/pictures.ts'
import { createScriptsService, type ScriptsDeps } from '../../src/plugins/video/scripts/server/service.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

let counter = 0
const id = () => `id-${++counter}`

/** Mara (34) alone in the bedroom, bare, unless `kid` puts Kit (no age) beside her; the shot has an adult LoRA and a plain one of its own. */
function story(options: { adult?: boolean; kid?: boolean } = {}): ScriptsSession {
  const session = newSession({ id: 's', name: 'T', now: 1, preset: 'draft', imageEngine: 'qwen-image' })
  const mara = { ...newEntity({ id: 'mara', kind: 'character', name: 'Mara', now: 1, card: 'A woman in her thirties.' }, id), age: 34, adultLoras: [{ name: 'qwen-image/her-body.safetensors', strength: 0.9, adult: true }] }
  const kit = newEntity({ id: 'kit', kind: 'character', name: 'Kit', now: 1, card: 'A small kid.' }, id)
  const room = newEntity({ id: 'room', kind: 'place', name: 'Bedroom', now: 1, card: 'A small bedroom.' }, id)
  session.entities = [mara, kit, room]
  session.settings = {
    ...session.settings, ...options.adult === undefined ? {} : { adult: options.adult },
    adultLoras: { picture: [{ name: 'qwen-image/bare.safetensors', strength: 0.8, adult: true }], video: [{ name: 'minimax-h3/adult.safetensors', strength: 0.7, adult: true }] },
  }
  const present = options.kid ? ['mara', 'kit'] : ['mara']
  session.scenes = [newScene({
    id: 'sc', title: 'Night', now: 1, place: 'room', present,
    start: Object.fromEntries(present.map((one) => [one, defaultState(session.entities.find((entity) => entity.id === one)!)])),
  })]
  session.shots = [newShot({
    id: 'sh', scene: 'sc', now: 1,
    events: [{ kind: 'action', id: 'a', subject: 'mara', verb: 'sit', object: null, to: null, hand: null, text: '', changes: null }],
    pictureLoras: [{ name: 'qwen-image/pov.safetensors', strength: 1, adult: true }, { name: 'qwen-image/look.safetensors', strength: 0.8 }],
    videoLoras: [{ name: 'minimax-h3/style.safetensors', strength: 0.5 }],
  })]
  return session
}
const names = (list: readonly { name: string }[]) => list.map((one) => one.name).join()

test('the editing job defaults to Qwen-Image 2.1; an edit engine named at creation is the script\'s own', () => {
  assert(DEFAULT_EDIT_ENGINE === 'qwen-image')
  const plain = newSession({ id: 's', name: 'S', now: 1, preset: 'final', imageEngine: 'qwen-image' })
  assert(editOn(plain).engine === 'qwen-image' && builtInFor(plain.settings, 'edit').engine === 'qwen-image' && !plain.settings.pictures?.edit)
  const klein = newSession({ id: 's', name: 'S', now: 1, preset: 'final', imageEngine: 'flux3-klein', editEngine: 'flux3-klein' })
  assert(editOn(klein).engine === 'flux3-klein' && klein.settings.pictures?.edit?.engine === 'flux3-klein', JSON.stringify(klein.settings.pictures))
})

/** The service on a store that only creates. */
function created(engines: string[]): Promise<ScriptsSession> {
  const catalog = async () => ({ engines: engines.map((engine) => ({ id: engine, workflows: { generate: 'g', edit: 'e' } })) }) as unknown as AppCatalog
  const store = { create: async (session: ScriptsSession) => session, appendJournal: async () => {} }
  const deps = { store, jobs: { list: () => [] }, catalog, journal: async () => {}, now: () => 1, id } as unknown as ScriptsDeps
  return createScriptsService(deps).create({ name: 'A' }, { by: 'user', area: 'test' })
}

test('a new script draws and edits on Qwen-Image 2.1 when it is installed, then the older fallbacks', async () => {
  const all = await created(['krea2', 'qwen-image', 'flux3-klein'])
  assert(all.settings.imageEngine === 'qwen-image' && editOn(all).engine === 'qwen-image', JSON.stringify(all.settings))
  const noQwen = await created(['krea2', 'flux3-klein'])
  assert(noQwen.settings.imageEngine === 'krea2' && editOn(noQwen).engine === 'flux3-klein', JSON.stringify(noQwen.settings))
  const klein = await created(['flux3-klein'])
  assert(klein.settings.imageEngine === 'flux3-klein' && editOn(klein).engine === 'flux3-klein', JSON.stringify(klein.settings))
})

test('adult content is on only while the workspace allows it and the script is set adult', () => {
  assert(adultOf(story({ adult: true }), true))
  assert(!adultOf(story({ adult: true }), false), 'the workspace\'s NSFW setting is the ceiling')
  assert(!adultOf(story({ adult: false }), true) && !adultOf(story(), true), 'a script is not adult until it is set adult')
})

test('only a stated adult is drawn bare; anyone without a stated adult age is drawn clothed on the standard tools', () => {
  assert(bodyOf({ kind: 'character', age: 34 }, true) === 'bare' && bodyOf({ kind: 'character', age: 18 }, true) === 'bare')
  assert(bodyOf({ kind: 'character', age: 34 }, false) === 'underwear')
  for (const age of [17, null, undefined]) assert(bodyOf({ kind: 'character', age }, true) === 'dressed', `age ${age}`)
  assert(bodyOf({ kind: 'place', age: 40 }, true) === null)
  assert(isStatedAdult({ kind: 'character', age: 18 }) && !isStatedAdult({ kind: 'character', age: 17.9 }) && !isStatedAdult({ kind: 'object', age: 30 }))
  const session = story({ adult: true, kid: true })
  assert(!needsStandardTools(session, ['mara', 'room', null]) && needsStandardTools(session, ['mara', 'kit']))
})

test('a bare stated adult\'s shot runs with the script\'s and her own adult LoRAs only while adult content is on', () => {
  const on = deriveShot(story({ adult: true }), [], 'sh', undefined, { adult: true })
  assert(names(on.loras.picture) === 'qwen-image/pov.safetensors,qwen-image/look.safetensors,qwen-image/bare.safetensors,qwen-image/her-body.safetensors', names(on.loras.picture))
  assert(names(on.loras.video) === 'minimax-h3/style.safetensors,minimax-h3/adult.safetensors', names(on.loras.video))
  // the workspace allows it but the script is not set adult: every adult LoRA drops out, the plain ones stay
  const scriptOff = deriveShot(story({ adult: false }), [], 'sh', undefined, { adult: true })
  assert(names(scriptOff.loras.picture) === 'qwen-image/look.safetensors' && names(scriptOff.loras.video) === 'minimax-h3/style.safetensors', JSON.stringify(scriptOff.loras))
  // the script is set adult but the workspace does not allow it
  const workspaceOff = deriveShot(story({ adult: true }), [], 'sh')
  assert(names(workspaceOff.loras.picture) === 'qwen-image/look.safetensors' && names(workspaceOff.loras.video) === 'minimax-h3/style.safetensors', JSON.stringify(workspaceOff.loras))
  assert(on.key !== scriptOff.key, 'switching the script\'s adult content makes the take out of date')
})

test('a shot showing anyone without a stated adult age runs with no LoRAs at all', () => {
  const session = story({ adult: true, kid: true })
  const derived = deriveShot(session, [], 'sh', undefined, { adult: true })
  assert(!derived.loras.picture.length && !derived.loras.video.length, JSON.stringify(derived.loras))
  // Kit is bare too, but only a stated adult counts as shown bare
  assert(showsBareAdult(session, session.scenes[0]!.start))
  assert(!showsBareAdult(session, { kit: session.scenes[0]!.start.kit! }))
})

test('a bare drawing runs with the script\'s and the character\'s own adult picture LoRAs on any job they fit, only while the script is adult', () => {
  const session = story({ adult: true })
  const mara = session.entities[0]!
  assert(names(drawingAdultLoras(session, 'bare', true, mara)) === 'qwen-image/bare.safetensors,qwen-image/her-body.safetensors')
  assert(names(drawingAdultLoras(session, 'bare', true, null)) === 'qwen-image/bare.safetensors', 'someone else gets only everyone\'s')
  assert(!drawingAdultLoras(session, 'bare', false, mara).length, 'never on an engine they were not picked for')
  assert(!drawingAdultLoras(session, 'underwear', true, mara).length && !drawingAdultLoras(session, 'dressed', true, mara).length)
  assert(!drawingAdultLoras(story({ adult: false }), 'bare', true, mara).length, 'a script not set adult uses none')
})
