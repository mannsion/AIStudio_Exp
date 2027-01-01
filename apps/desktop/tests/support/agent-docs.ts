import type { ActiveImageEngine } from '../../src/lib/image-inference/config.ts'
import type { ModelSampling } from '../../../../infrastructure/weightroom/packages/core/src/sampling.ts'
import type { ModelSizes } from '../../../../infrastructure/weightroom/packages/core/src/sizes.ts'
import { resolveImageInference } from '../../src/lib/image-inference/config.ts'
import { TEST_IMAGE_INFERENCE } from './settings.ts'
import { defaultAgentDocs } from '../../src/server/agent-docs/defaults.ts'

/** The engine of the default test inference: what sessions the tests make run on. */
export const QWEN_ENGINE = 'qwen-image'

/** The default agent docs (apps/desktop/agents), as runs without workspace copies read them. */
export const testDocs = defaultAgentDocs()

export const prompting = testDocs.prompting

export function preset(engine: string, id: string) {
  const found = prompting[engine]?.presets.find((item) => item.id === id)
  if (!found) throw new Error(`No preset ${engine}/${id} in the default docs.`)
  return found
}

export function engineText(engine: string): ActiveImageEngine['text'] {
  const { presets: _presets, ...text } = prompting[engine]
  return text
}

/** What Weightroom would report for the test model (the server attaches it to the active engine per run). */
export const TEST_SIZES: ModelSizes = {
  native: [1024, 1024], sizes: [[1024, 1024], [896, 1344], [1344, 896], [832, 1216], [1216, 832]],
  multipleOf: null, edge: null, megapixels: null, from: 'family', basis: 'Test family', sources: [],
}

/** An SDXL engine choice on the given preset (Illustrious by default), with what tests usually set. */
export function sdxlEngine(overrides: Partial<ActiveImageEngine> & { presetId?: string } = {}): ActiveImageEngine {
  const { presetId = 'illustrious', ...rest } = overrides
  const chosen = preset('sdxl', presetId)
  return {
    engine: 'sdxl', definition: prompting.sdxl.definition, preset: chosen, text: engineText('sdxl'), clipSkip: null, steps: null, sampling: { ...chosen.sampling },
    model: { name: 'sdxl/nova.safetensors', title: null, family: 'illustrious' }, sizes: TEST_SIZES, loraTree: [], loras: [], vae: null, ...rest,
  }
}

/** The default inference as the server hands it to a run: generation and edits each carry the model's sizes (active.ts). */
export const defaultInference = () => {
  const base = resolveImageInference(TEST_IMAGE_INFERENCE, () => null, prompting)
  return { ...base, sizes: TEST_SIZES, edit: { ...base.edit, sizes: TEST_SIZES } }
}

/** What Weightroom would report as a model's sampling recipe (ModelView.sampling): Qwen-Image-2.1's own flow schedule. */
export const TEST_SAMPLING: ModelSampling = {
  steps: 40, cfg: 1, sampler: 'euler', from: 'family', basis: 'Qwen-Image 2.1 family',
  sources: [{ label: 'Qwen-Image 2.1 model card', url: 'https://example.test/card' }],
  schedule: { kind: 'flow', shift: { kind: 'dynamic', baseShift: 0.5, maxShift: 0.9, baseSeq: 256, maxSeq: 8192, tokenDivisor: 16 }, terminal: 0.02 },
}

/** The default (Qwen) inference with its generation and edit workflows declaring `sigmas` and the model's recipe attached, as the server does per run. */
export function recipeInference(overrides: Partial<ActiveImageEngine> = {}) {
  const base = defaultInference()
  const editing = base.edit.definition.editing
  const workflows = [base.definition.workflows.generate, base.edit.definition.workflows.edit!, ...(editing.mode === 'instruction' && editing.keepFrameWorkflow ? [editing.keepFrameWorkflow] : [])]
  return { ...base, sigmaWorkflows: workflows, modelSampling: TEST_SAMPLING, ...overrides, edit: { ...base.edit, sigmaWorkflows: workflows, modelSampling: TEST_SAMPLING, ...overrides } }
}
