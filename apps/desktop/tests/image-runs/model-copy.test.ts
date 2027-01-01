import { test } from 'bun:test'
import { TEST_CATALOG } from '../support/settings.ts'
import { ensureEngineSupport, ensureModelCopy, modelCopyState, type ModelVariant, type SupportProgress } from '../../src/server/image-runs/support.ts'
import type { GateModel } from '../../src/lib/models-gate/types.ts'

function assert(condition: unknown, message = 'assertion failed'): asserts condition {
  if (!condition) throw new Error(message)
}

const signal = new AbortController().signal
const present: GateModel = { key: 'comfyui:x', group: 'video', title: 'File', state: 'present', progress: null, error: null }
const base = { catalog: async () => TEST_CATALOG, stage: async () => [present], changed: async () => {} }

test('a copy is made first and waited for with byte progress, and the run submits the copy\'s name', async () => {
  const answers: ModelVariant[] = [{ state: 'converting', title: 'Mine', format: 'INT8 ConvRot', progress: { value: 25, max: 100 } }, { state: 'present', name: 'h3/mine.int8-convrot.safetensors' }]
  const asked: string[] = []
  const reports: SupportProgress[] = []
  const name = await ensureModelCopy('minimax-h3', 'h3/mine.safetensors', { signal, report: (progress) => reports.push(progress) }, {
    ...base, variant: async (engine, model, recipe) => { asked.push(`${engine.id}|${model}|${recipe}`); return answers.shift()! },
  })
  assert(name === 'h3/mine.int8-convrot.safetensors', name)
  assert(asked.join() === 'minimax-h3|h3/mine.safetensors|int8-convrot,minimax-h3|h3/mine.safetensors|int8-convrot', asked.join())
  assert(reports.some((report) => report.stage === 'Converting Mine to INT8 ConvRot for MiniMax H3: once, the copy is kept for every later run' && report.progress?.value === 25 && report.progress.unit === 'bytes'), JSON.stringify(reports))
})

test('a model Weightroom refuses to convert (INT8 already) runs as it is; so does an engine that converts nothing', async () => {
  const same = await ensureModelCopy('minimax-h3', 'h3/already_int8.safetensors', { signal, report: () => {} }, { ...base, variant: async () => ({ state: 'unsupported', reason: 'it is INT8 already' }) })
  assert(same === 'h3/already_int8.safetensors', same)
  let asked = false
  const krea = await ensureModelCopy('flux1-dev', 'flux1/other.safetensors', { signal, report: () => {} }, { ...base, variant: async () => { asked = true; return null } })
  assert(krea === 'flux1/other.safetensors' && !asked, 'FLUX.1 [dev] declares no conversion')
})

test('modelCopyState: ready, converting with a 0-1 progress, as-is, missing; a look never starts a conversion', async () => {
  const starts: boolean[] = []
  const state = (variant: ModelVariant | null, engine = 'minimax-h3', start = true) => modelCopyState(engine, 'h3/mine.safetensors', start, { ...base, variant: async (_engine, _name, _recipe, wanted) => { starts.push(wanted ?? true); return variant } })
  const ready = await state({ state: 'present', name: 'h3/mine.int8-convrot.safetensors' })
  assert(ready.state === 'ready' && ready.runs === 'h3/mine.int8-convrot.safetensors', JSON.stringify(ready))
  const converting = await state({ state: 'converting', title: 'Mine', format: 'INT8 ConvRot', progress: { value: 50, max: 200 } })
  assert(converting.state === 'converting' && converting.title === 'Mine' && converting.progress === 0.25, JSON.stringify(converting))
  const unknown = await state({ state: 'converting', title: 'Mine', format: 'int8-convrot', progress: null }, 'minimax-h3', false)
  assert(unknown.state === 'converting' && unknown.progress === null && starts.at(-1) === false, JSON.stringify(unknown))
  const asIs = await state({ state: 'unsupported', reason: 'it is INT8 already' })
  assert(asIs.state === 'as-is' && asIs.runs === 'h3/mine.safetensors' && asIs.reason === 'it is INT8 already', JSON.stringify(asIs))
  const missing = await state(null)
  assert(missing.state === 'missing', JSON.stringify(missing))
  const flux = await state(null, 'flux1-dev')
  assert(flux.state === 'as-is' && flux.runs === 'h3/mine.safetensors', 'an engine that converts nothing runs every model as it is')
  const music = await state(null, 'minimax-music3')
  assert(music.state === 'as-is' && music.runs === 'h3/mine.safetensors', 'MiniMax Music 3 runs its checkpoints as they are')
})

test('ensureEngineSupport by engine id fetches an audio engine\'s support stage and the stages named, or its own model stage', async () => {
  const asked: string[] = []
  const deps = { ...base, stage: async (name: string) => { asked.push(name); return [present] } }
  await ensureEngineSupport('minimax-music3', {}, deps)
  assert(asked.join() === 'minimax-music3,minimax-music3-model', asked.join())
  asked.length = 0
  await ensureEngineSupport('minimax-music3', { stages: [] }, deps)
  assert(asked.join() === 'minimax-music3', asked.join())
})
