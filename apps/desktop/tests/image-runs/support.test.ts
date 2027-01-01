import { test } from 'bun:test'
import { TEST_CATALOG } from '../support/settings.ts'
import { ensureEngineSupport, formatDownloadStage, type ModelVariant, type SupportProgress } from '../../src/server/image-runs/support.ts'
import { runStageDisplay } from '../../src/components/image-runs/run-progress.tsx'
import type { GateModel } from '../../src/lib/models-gate/types.ts'
import type { ImageEngine } from '../../src/lib/engines/index.ts'

function assert(condition: unknown, message = 'assertion failed'): asserts condition {
  if (!condition) throw new Error(message)
}

const item = (state: GateModel['state'], bytesDone = 0): GateModel => ({ key: 'comfyui:text_encoders/te.safetensors', group: 'image', title: 'Text encoder', state, progress: state === 'downloading' ? { bytesDone, bytesTotal: 100, speed: 1, eta: null, stage: 'downloading' } : null, error: state === 'failed' ? 'HTTP 401' : null })

test('a run waits for its engine\'s missing support files, starting their download once and reporting progress', async () => {
  const states = [[item('missing')], [item('downloading', 40)], [item('present')]]
  const starts: boolean[] = []
  const reports: SupportProgress[] = []
  await ensureEngineSupport({ workflow: 'krea2-generate', parameters: { model: 'krea2/redcraft.safetensors' } }, new AbortController().signal, (progress) => reports.push(progress), {
    catalog: async () => TEST_CATALOG, stage: async (_name, start) => { starts.push(start); return states.shift()! }, changed: async () => {},
  })
  assert(starts.join() === 'true,true,false', `ensure while missing, then only follow: ${starts}`)
  assert(reports.at(-1)?.progress?.value === 40 && reports.at(-1)?.stage.includes('Text encoder'), 'progress reported')
})

test('a failed support download fails the run with its reason; a workflow of no engine is left alone', async () => {
  let error = ''
  await ensureEngineSupport({ workflow: 'krea2-generate', parameters: { model: 'krea2/redcraft.safetensors' } }, new AbortController().signal, () => {}, { catalog: async () => TEST_CATALOG, stage: async () => [item('failed')], changed: async () => {} }).catch((e) => { error = e.message })
  assert(error.includes('download failed: HTTP 401'), error)
  let asked = false
  const standIns = await ensureEngineSupport({ workflow: 'no-such-workflow', parameters: {} }, new AbortController().signal, () => {}, { catalog: async () => TEST_CATALOG, stage: async () => { asked = true; return [] }, changed: async () => {} })
  assert(!asked && Object.keys(standIns).length === 0, 'nothing to fetch or replace')
})

test('a run on the workflow\'s default model fetches that model too; a run naming its own model does not', async () => {
  const asked: string[] = []
  const deps = { catalog: async () => TEST_CATALOG, stage: async (name: string) => { asked.push(name); return [item('present')] }, changed: async () => {} }
  await ensureEngineSupport({ workflow: 'krea2-generate', parameters: {} }, new AbortController().signal, () => {}, deps)
  assert(asked.join() === 'krea2,krea2-model', asked.join())
  asked.length = 0
  await ensureEngineSupport({ workflow: 'flux1-dev-generate', parameters: { model: 'flux1/other.safetensors' } }, new AbortController().signal, () => {}, deps)
  assert(asked.join() === 'flux1-dev', asked.join())
  // Qwen-Image declares its own support stage (INT8 text encoder, VAEs) and pins its default model in a stage of its own
  asked.length = 0
  await ensureEngineSupport({ workflow: 'qwen-image-generate', parameters: {} }, new AbortController().signal, () => {}, deps)
  assert(asked.join() === 'qwen-image,qwen-image-model', asked.join())
  // a catalog names the workflow's default model while nothing else is installed: a run naming it fetches it too, one naming another model does not
  const named = { ...deps, workflowDefault: async (workflow: string) => workflow === 'flux3-klein-generate' ? 'flux3-klein/flux3-image-klein-int8-convrot.safetensors' : null }
  asked.length = 0
  await ensureEngineSupport({ workflow: 'flux3-klein-generate', parameters: { model: 'flux3-klein/flux3-image-klein-int8-convrot.safetensors' } }, new AbortController().signal, () => {}, named)
  assert(asked.join() === 'flux3-klein,flux3-klein-model', asked.join())
  asked.length = 0
  await ensureEngineSupport({ workflow: 'flux3-klein-generate', parameters: { model: 'flux3-klein/other.safetensors' } }, new AbortController().signal, () => {}, named)
  assert(asked.join() === 'flux3-klein', asked.join())
})

test('an engine that converts its models runs a named one as its converted copy, waiting with progress the first time; one it cannot convert runs as it is', async () => {
  const signal = new AbortController().signal
  const variants: ModelVariant[] = [{ state: 'converting', title: 'Pixel Qwen', format: 'INT8 ConvRot', progress: { value: 10, max: 100 } }, { state: 'present', name: 'qwen-image/pixel.int8-convrot.safetensors' }]
  const asked: string[] = []
  const reports: SupportProgress[] = []
  const deps = {
    catalog: async () => TEST_CATALOG, stage: async () => [item('present')], changed: async () => {},
    variant: async (engine: ImageEngine, name: string, recipe: string) => { asked.push(`${engine.id}|${name}|${recipe}`); return variants.shift()! },
  }
  const run = { workflow: 'qwen-image-generate', parameters: { model: 'qwen-image/pixel.safetensors' } }
  const standIns = await ensureEngineSupport(run, signal, (progress) => reports.push(progress), deps)
  assert(standIns.model === 'qwen-image/pixel.int8-convrot.safetensors' && standIns.weight_dtype === 'default', JSON.stringify(standIns))
  assert(asked.length === 2 && asked[0] === 'qwen-image|qwen-image/pixel.safetensors|int8-convrot', asked.join())
  assert(reports.some((report) => report.stage.startsWith('Converting Pixel Qwen to INT8 ConvRot for Qwen-Image') && report.progress?.value === 10 && report.progress.unit === 'bytes'), JSON.stringify(reports))
  const unsupported = await ensureEngineSupport(run, signal, () => {}, { ...deps, variant: async () => ({ state: 'unsupported', reason: 'it is already quantized' }) })
  assert(Object.keys(unsupported).length === 0, JSON.stringify(unsupported))
  // the engine's default model is pinned in the format it runs, and FLUX.1 [dev] converts nothing
  let converted = false
  const never = { ...deps, variant: async () => { converted = true; return null } }
  await ensureEngineSupport({ workflow: 'qwen-image-generate', parameters: {} }, signal, () => {}, never)
  await ensureEngineSupport({ workflow: 'flux1-dev-generate', parameters: { model: 'flux1/other.safetensors' } }, signal, () => {}, never)
  assert(!converted, 'no conversion asked')
})

test('formatDownloadStage strips parenthetical size/quant notes and redundant engine suffixes', () => {
  const formatted = formatDownloadStage('Ming-Image 0.2 Design', [
    'Ling-mini-2.0 text encoder for Ming-Image 0.2 Design (W4A8; 12.8 GB)',
    'Ming-Image VAE (BF16; 254 MB)',
  ])
  assert(
    formatted === 'Downloading Ming-Image 0.2 Design: Ling-mini-2.0 text encoder, Ming-Image VAE',
    formatted,
  )
  assert(formatDownloadStage('Qwen', ['()']) === 'Downloading Qwen: ()')
})

test('runStageDisplay separates download/convert prefixes from generating/editing headings', () => {
  assert(
    JSON.stringify(runStageDisplay('generate', 'Downloading Ming-Image 0.2 Design: Ling-mini-2.0 text encoder, Ming-Image VAE')) ===
      JSON.stringify({ heading: 'Downloading models', detail: 'Ming-Image 0.2 Design: Ling-mini-2.0 text encoder, Ming-Image VAE' }),
  )
  assert(
    JSON.stringify(runStageDisplay('generate', 'Converting Pixel Qwen to INT8 ConvRot')) ===
      JSON.stringify({ heading: 'Converting model', detail: 'Pixel Qwen to INT8 ConvRot' }),
  )
  assert(
    JSON.stringify(runStageDisplay('edit', 'Sampling step 4 of 12')) ===
      JSON.stringify({ heading: 'Editing', detail: 'Sampling step 4 of 12' }),
  )
  assert(
    JSON.stringify(runStageDisplay('generate', 'Generating with Ming 0.2')) ===
      JSON.stringify({ heading: 'Generating with Ming 0.2', detail: null }),
  )
})
