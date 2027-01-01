import { test } from 'bun:test'
import { applyChange } from '../../src/plugins/video/scripts/domain/changes.ts'
import { bareOn, drawOn, editOn, newEntity, newSession } from '../../src/plugins/video/scripts/domain/defaults.ts'
import { entitySetups, jobLevels, jobSetups, legacyJobSetups, resolveJob, withJobChange } from '../../src/plugins/video/scripts/domain/pictures.ts'
import type { ScriptsChange, ScriptsSession } from '../../src/plugins/video/scripts/contracts/types.ts'
import type { SetupLevel } from '../../src/lib/picture-setup/types.ts'
import { normalizeTags } from '../../src/plugins/video/scripts/domain/tags.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
function rejects(operation: () => unknown, match: string) {
  try { operation() } catch (error) { assert(String(error).includes(match), `expected "${match}", got ${String(error)}`); return }
  throw new Error(`expected a refusal matching "${match}"`)
}

let counter = 0
const ctx = { now: 100, id: () => `id${++counter}` }
const base = () => newSession({ id: 's', name: 'S', now: 1, preset: 'final', imageEngine: 'qwen-image' })
const apply = (session: ScriptsSession, change: ScriptsChange) => applyChange(session, change, ctx)
const withJune = (session: ScriptsSession) => ({ ...session, entities: [newEntity({ id: 'june', kind: 'character', name: 'June', now: 1 }, ctx.id), newEntity({ id: 'cup', kind: 'object', name: 'Cup', now: 1 }, ctx.id)] })
const workspace: SetupLevel[] = [{ ref: { kind: 'workspace', id: 'all', label: 'the workspace' }, set: { loras: [{ kind: 'base', name: 'ws.safetensors', strength: 0.5 }], steps: 12 } }]

test('a new script draws on its engine and edits on Qwen-Image 2.1; the bare job inherits the drawing job', () => {
  const session = base()
  assert(drawOn(session).engine === 'qwen-image' && editOn(session).engine === 'qwen-image' && bareOn(session).engine === 'qwen-image')
  const named = newSession({ id: 's2', name: 'S', now: 1, preset: 'final', imageEngine: 'krea2', editEngine: 'flux3-klein' })
  assert(editOn(named).engine === 'flux3-klein' && jobSetups(named).edit?.engine === 'flux3-klein', 'an edit engine named at creation is the editing job\'s own')
})

test('the chain: workspace under the script, the script under the entity, each field from the last level that sets it', () => {
  let session = withJune(base())
  session = apply(session, { type: 'settings', patch: { pictures: { draw: { model: 'script.safetensors', loras: [{ kind: 'base', name: 'a.safetensors', strength: 1 }] } } } })
  const june = session.entities[0]!
  const script = resolveJob(session, workspace, 'draw')
  assert(script.values.model === 'script.safetensors' && script.values.steps === 12 && script.from.steps?.kind === 'workspace' && script.from.model?.kind === 'session', JSON.stringify(script.from))
  // the entity sets only its LoRAs: model and steps come down
  session = apply(session, { type: 'entity.update', id: 'june', patch: { pictures: { draw: { loras: [{ kind: 'base', name: 'june.safetensors', strength: 0.8 }] } } } })
  const own = resolveJob(session, workspace, 'draw', session.entities[0])
  assert(own.values.model === 'script.safetensors' && own.values.loras[0]?.kind === 'base' && own.values.loras[0].name === 'june.safetensors' && own.from.loras?.kind === 'item', JSON.stringify(own.values))
  assert(drawOn(session, session.entities[0], workspace).loras.map((one) => one.name).join() === 'june.safetensors', 'the choice is the resolved chain, flat')
  // the bare job sits on the script's drawing setup
  const bare = resolveJob(session, workspace, 'bare', june)
  assert(bare.values.model === 'script.safetensors' && bare.values.engine === 'qwen-image', JSON.stringify(bare.values))
  assert(jobLevels(session, workspace, 'bare', june).map((level) => level.ref.label).join('|') === 'the workspace|the script\'s Drawing|the script\'s Bare references|June\'s Bare references')
})

test('another engine at a level starts the engine-bound fields over; a job patch changes one job and leaves the others', () => {
  let session = withJune(base())
  session = apply(session, { type: 'settings', patch: { pictures: { draw: { model: 'q.safetensors' }, edit: { model: 'k.safetensors' } } } })
  session = apply(session, { type: 'entity.update', id: 'june', patch: { pictures: { draw: { engine: 'krea2' } } } })
  const own = drawOn(session, session.entities[0])
  assert(own.engine === 'krea2' && own.model === null, 'the script\'s Qwen model does not cross into Krea 2')
  session = apply(session, { type: 'settings', patch: { pictures: { edit: null } } })
  assert(jobSetups(session).draw?.model === 'q.safetensors' && jobSetups(session).edit === undefined, 'clearing the edit job keeps the drawing job')
  assert(editOn(session).engine === 'qwen-image' && editOn(session).model === null)
  rejects(() => apply(session, { type: 'entity.update', id: 'cup', patch: { pictures: { bare: { engine: 'sdxl' } } } }), 'Only a character has bare references')
  rejects(() => apply(session, { type: 'settings', patch: { pictures: { other: {} } as never } }), 'not "other"')
  rejects(() => apply(session, { type: 'settings', patch: { pictures: { draw: 'sdxl' } as never } }), 'an object of the fields it sets')
  const cleared = apply(session, { type: 'entity.update', id: 'june', patch: { pictures: null } })
  assert(cleared.entities[0]!.pictures === undefined && drawOn(cleared, cleared.entities[0]).engine === 'qwen-image', 'null drops every own setup')
})

test('older scripts resolve as they did: their fields become the job setups until pictures are written', () => {
  const old = { ...base(), settings: { ...base().settings, pictures: undefined, imageModel: 'old.safetensors', imageLoras: [{ kind: 'base' as const, name: 'l.safetensors', strength: 1 }], textEncoder: 'enc.safetensors', editEngine: 'flux3-klein', editModel: 'edit.safetensors', editLoras: [{ name: 'e.safetensors', strength: 0.7 }], adultDrawing: { engine: 'krea2', model: 'lustify.safetensors', loras: [{ name: 'skin.safetensors', strength: 0.6 }] } } }
  const legacy = legacyJobSetups(old.settings)
  assert(legacy.draw?.model === 'old.safetensors' && legacy.draw.textEncoder === 'enc.safetensors' && legacy.edit?.engine === 'flux3-klein' && legacy.bare?.engine === 'krea2', JSON.stringify(legacy))
  assert(drawOn(old).model === 'old.safetensors' && drawOn(old).textEncoder === 'enc.safetensors' && editOn(old).engine === 'flux3-klein' && editOn(old).loras[0]?.strength === 0.7, 'the choices read the old fields')
  assert(bareOn(old).engine === 'krea2' && bareOn(old).model === 'lustify.safetensors' && bareOn(old).loras[0]?.name === 'skin.safetensors')
  // the first pictures patch carries the old setups along, so one job changes alone
  const written = apply(withJune(old), { type: 'settings', patch: { pictures: { edit: { engine: 'qwen-image' } } } })
  assert(jobSetups(written).draw?.model === 'old.safetensors' && jobSetups(written).bare?.engine === 'krea2' && editOn(written).engine === 'qwen-image' && editOn(written).model === null, JSON.stringify(jobSetups(written)))
  const june = { ...withJune(old).entities[0]!, engines: { edit: { engine: 'krea2', model: 'm.safetensors', loras: [{ name: 'x.safetensors', strength: 1 }] } } }
  assert(entitySetups(june).edit?.engine === 'krea2' && editOn(old, june).model === 'm.safetensors' && editOn(old, june).loras[0]?.name === 'x.safetensors', 'an old entity\'s engines read the same')
})

test('withJobChange states a change the way a user says it: another engine drops what belonged to the old one', () => {
  const own = withJobChange({ engine: 'qwen-image', model: 'q.safetensors', loras: [{ kind: 'base', name: 'a.safetensors', strength: 1 }], steps: 20 }, { engine: 'krea2' })
  assert(own?.engine === 'krea2' && own.model === undefined && own.loras === undefined && own.steps === undefined, JSON.stringify(own))
  const kept = withJobChange({ engine: 'qwen-image', model: 'q.safetensors' }, { loras: [{ name: 'b.safetensors', strength: 0.9 }] })
  assert(kept?.model === 'q.safetensors' && kept.loras?.length === 1, JSON.stringify(kept))
  assert(withJobChange({ model: 'q.safetensors' }, { model: null }) === null, 'nothing left set is null')
})

test('normalizeTags keeps booru tags and nothing else: a chat reply, a paragraph or a sentence becomes empty', () => {
  assert(normalizeTags('1girl, Long_Hair, blue eyes,  red dress , 1girl, jacket \\(clothing\\)') === '1girl, long hair, blue eyes, red dress, jacket \\(clothing\\)')
  assert(normalizeTags('hi mika! 👋 how can i help you today?') === '', 'a greeting is no tag list')
  assert(normalizeTags('**her bedroom**, the window never quite latched, so the room breathed with the weather., a glass of water sat on the nightstand') === '', 'prose is no tag list')
  assert(normalizeTags('bedroom, bed, window, night, warm lighting, a glass of water sat on the nightstand with dust') === 'bedroom, bed, window, night, warm lighting', 'the sentence drops, the tags stay')
  assert(normalizeTags('scenery') === '', 'one tag alone is not a list')
})
