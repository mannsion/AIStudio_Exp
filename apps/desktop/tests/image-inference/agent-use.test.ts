import { test } from 'bun:test'
import type { ImageModelCatalog, ImageModelOption } from '../../src/lib/image-inference/catalog.ts'
import { parseImageInferenceConfig as parseImageInferenceConfigWith, resolveImageInference, type ModelDocs } from '../../src/lib/image-inference/config.ts'
import { applyLoraPolicy, cardPromptingOf, loraPolicyOf, loraPolicyProblem } from '../../src/lib/image-inference/agent-use.ts'
import { generationGuide } from '../../src/lib/image-inference/instructions.ts'
import { stepsFromEntries } from '../../src/lib/image-inference/loras.ts'
import { resolveActiveImageInference } from '../../src/server/image-inference/active.ts'
import { shortModelDocs } from '../../src/server/image-inference/model-docs.ts'
import { TEST_CATALOG, TEST_IMAGE_INFERENCE, TEST_POLICIES } from '../support/settings.ts'
import { prompting, testDocs, TEST_SIZES } from '../support/agent-docs.ts'

const parseImageInferenceConfig = (value: unknown) => parseImageInferenceConfigWith(value, TEST_CATALOG, TEST_POLICIES)

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function throws(operation: () => unknown, match?: string) {
  try { operation() } catch (error) {
    assert(!match || (error instanceof Error && error.message.includes(match)), String(error))
    return
  }
  throw new Error('Expected operation to throw')
}

const option = (name: string, family: string | null, extra: Partial<ImageModelOption> = {}): ImageModelOption =>
  ({ id: `id-${name}`, name, title: name, family, familyLabel: family, lineage: family ? [family] : [], triggerWords: [], nsfw: false, ...extra })

const PAGE: ModelDocs = {
  title: 'Qwen Ink · v1', url: null, creator: 'someone', baseModel: 'Qwen-Image', family: 'qwen-image', triggerWords: ['ink sketch'], tags: ['style', 'ink'],
  text: ['Line one of the description.', 'Line two.', 'Line three.', 'Line four.', 'Line five.', 'Line six.', 'V2: notes for version two.'].join('\n'),
  examples: [{ prompt: 'a fox, ink sketch', negative: null, settings: 'steps 20' }, { prompt: 'a bird, ink sketch', negative: 'blur' }],
  loras: [{ name: 'qwen/detail.safetensors', weight: 0.8, count: 3 }], loraSample: 4,
  lineage: null,
}

const qwenCatalog: ImageModelCatalog = {
  engine: 'qwen-image', error: null, defaultModel: 'qwen/m.safetensors', standardModel: null, vaes: [], standardVae: null,
  models: [option('qwen/m.safetensors', 'qwen-image')], loras: [option('qwen/detail.safetensors', 'qwen-image', { title: 'Detail', triggerWords: ['detailed'] })],
}

test('the LoRA policy keeps the user\'s stack unless the picture setup hands the agent the choice, and one helper words every refusal', () => {
  assert(loraPolicyOf(undefined) === 'keep' && loraPolicyOf({}) === 'keep' && loraPolicyOf({ loraPolicy: 'free' }) === 'free' && loraPolicyOf({ loraPolicy: 'none' }) === 'none')
  assert(loraPolicyProblem(undefined, 'add_base_lora') !== null && loraPolicyProblem({ loraPolicy: 'free' }, 'add_base_lora') === null, 'free refuses nothing; the default keeps')
  const kept = loraPolicyProblem({ loraPolicy: 'keep' }, 'add_base_lora')
  assert(kept?.includes('the user fixed the LoRAs in /config') && kept.includes('add_base_lora'), String(kept))
  const off = loraPolicyProblem({ loraPolicy: 'none' }, 'try_loras')
  assert(off?.startsWith('Nothing changed:') && off.includes('try_loras') && off.includes('without LoRAs'), String(off))
})

test('the card prompting words are the user\'s, trimmed; none is the empty string', () => {
  assert(cardPromptingOf(undefined) === '' && cardPromptingOf({ cardPrompting: '   ' }) === '')
  assert(cardPromptingOf({ cardPrompting: '  Use "ink sketch" first.  ' }) === 'Use "ink sketch" first.')
})

test('an agent setup is parsed with its card and LoRA fields, and anything else is refused', () => {
  const parsed = parseImageInferenceConfig({ ...TEST_IMAGE_INFERENCE, agent: { modelCard: 'short', loraCards: 'off', cardPrompting: '  Keep prompts short. ', loraPolicy: 'keep' } })
  assert(parsed.agent?.modelCard === 'short' && parsed.agent.loraCards === 'off' && parsed.agent.cardPrompting === 'Keep prompts short.' && parsed.agent.loraPolicy === 'keep')
  assert(parseImageInferenceConfig(TEST_IMAGE_INFERENCE).agent === undefined, 'absent stays absent')
  throws(() => parseImageInferenceConfig({ ...TEST_IMAGE_INFERENCE, agent: { loraPolicy: 'maybe' } }))
  throws(() => parseImageInferenceConfig({ ...TEST_IMAGE_INFERENCE, agent: { modelCard: 'long' } }))
  throws(() => parseImageInferenceConfig({ ...TEST_IMAGE_INFERENCE, agent: { loraPolicy: 'none', other: true } }))
})

test('a none policy drops every LoRA of the run, generation and edits alike; keep and free leave them', () => {
  const loras = stepsFromEntries([{ name: 'qwen/detail.safetensors', strength: 0.8 }])
  const base = { ...TEST_IMAGE_INFERENCE, loras, edit: { use: 'engine' as const, engine: 'qwen-image', model: '', loras, vae: '', clipSkip: null, steps: null } }
  const none = applyLoraPolicy({ ...base, agent: { loraPolicy: 'none' } })
  assert(none.loras.length === 0 && none.edit.use === 'engine' && none.edit.loras.length === 0, 'none drops the stacks')
  const resolved = resolveImageInference(none, () => null, prompting)
  assert(resolved.loras.length === 0 && resolved.loraTree.length === 0 && resolved.edit.loras.length === 0 && resolved.agent?.loraPolicy === 'none', 'and what a run resolves to has no LoRA')
  assert(applyLoraPolicy({ ...base, agent: { loraPolicy: 'keep' } }).loras.length === 1, 'keep leaves the stack')
  assert(applyLoraPolicy(base).loras.length === 1, 'an absent policy is free')
})

test('a short card keeps the facts and the start of the text, and no examples or LoRA list', () => {
  const short = shortModelDocs(PAGE)
  assert(short.baseModel === 'Qwen-Image' && short.triggerWords.join() === 'ink sketch' && short.tags.join() === 'style,ink' && short.title === PAGE.title, 'the facts stay')
  assert(short.text.split('\n').length === 4 && short.text.startsWith('Line one') && !short.text.includes('Line five'), short.text)
  assert(short.examples.length === 0 && short.loras.length === 0 && short.loraSample === 0, 'no examples, no LoRA list')
  assert(PAGE.examples.length === 2 && PAGE.text.includes('Line six.'), 'the source page is not changed')
})

test('the card forms decide what an agent reads: off reads no page, short reads the short form, full the whole page', async () => {
  const calls: string[] = []
  const modelDocs = async (id: string, _policies: unknown, options?: { page?: boolean }) => {
    calls.push(`${id}:${options?.page === false ? 'record' : 'page'}`)
    return { docs: PAGE, sizes: TEST_SIZES }
  }
  const config = (agent: Record<string, string>, extra: Record<string, unknown> = {}) => ({
    ...TEST_IMAGE_INFERENCE, engine: 'qwen-image', model: '', loras: stepsFromEntries([{ name: 'qwen/detail.safetensors', strength: 0.8 }]), agent, ...extra,
  })
  const deps = { catalog: async () => qwenCatalog, modelDocs }
  const off = await resolveActiveImageInference(config({ modelCard: 'off', loraCards: 'off' }) as never, testDocs, deps)
  assert(off.model.docs === undefined && off.loras[0]?.docs === undefined, 'off attaches no page')
  assert(off.loras[0]?.strength === 0.8, 'the LoRA stays in the run')
  assert(calls.length > 0 && calls.every((call) => call.endsWith(':record')), calls.join())

  calls.length = 0
  const short = await resolveActiveImageInference(config({ modelCard: 'short', loraCards: 'short' }) as never, testDocs, deps)
  assert(short.model.docs?.examples.length === 0 && short.model.docs?.text.split('\n').length === 4, 'short attaches the short form')
  assert(short.loras[0]?.docs?.loras.length === 0, 'and the LoRA\'s short form')
  assert(calls.every((call) => call.endsWith(':page')), calls.join())

  const full = await resolveActiveImageInference(config({}) as never, testDocs, deps)
  assert(full.model.docs === PAGE && full.loras[0]?.docs === PAGE, 'full attaches the whole page')
})

test('an engine\'s standard model before it is installed sizes the run from its family, which the catalog carries', async () => {
  const standard = 'qwen/standard.safetensors'
  const catalog: ImageModelCatalog = { ...qwenCatalog, models: [], defaultModel: standard, standardModel: { name: standard, installed: false, sizes: TEST_SIZES } }
  const config = { ...TEST_IMAGE_INFERENCE, engine: 'qwen-image', model: '', loras: stepsFromEntries([]), agent: { modelCard: 'off', loraCards: 'off' } }
  const active = await resolveActiveImageInference(config as never, testDocs, { catalog: async () => catalog, modelDocs: async () => null })
  assert(active.model.name === standard && active.model.id === undefined, JSON.stringify(active.model))
  // the engine's own shaping (`engineSizes`) still applies to the family's table entry, so the origin, not the native size, proves where they came from
  assert(active.sizes?.from === 'family' && active.sizes.basis.startsWith(TEST_SIZES.basis), `the family's sizes: ${JSON.stringify(active.sizes)}`)
  // once installed (or any other model), only the record's sizes count
  const installed = await resolveActiveImageInference(config as never, testDocs, { catalog: async () => ({ ...catalog, models: [option(standard, 'qwen-image')], standardModel: { name: standard, installed: true } }), modelDocs: async () => null })
  assert(installed.model.id !== undefined && installed.sizes === null, JSON.stringify({ model: installed.model, sizes: installed.sizes }))
})

test('the guide says the user\'s prompting words, the fixed LoRAs under keep, and nothing about LoRAs under none', () => {
  const withPage = (active: ReturnType<typeof resolveImageInference>) => ({ ...active, sizes: TEST_SIZES, model: { ...active.model, docs: PAGE } })
  const loras = stepsFromEntries([{ name: 'qwen/detail.safetensors', strength: 0.8 }])
  const lorasOn = (agent?: Record<string, string>) => resolveImageInference({ ...TEST_IMAGE_INFERENCE, loras, ...(agent ? { agent } : {}) }, () => null, prompting)

  const words = generationGuide(withPage(lorasOn({ cardPrompting: 'Write the fox as a single line of ink.' })), testDocs)
  assert(words.includes('How to prompt this model (the user\'s own words, follow them over the card):') && words.includes('Write the fox as a single line of ink.'), 'the user\'s words follow the model docs')
  assert(words.indexOf('How to prompt this model') > words.indexOf('Trigger words: ink sketch'), 'and sit after the model page')

  // the default keeps the user's stack; "Its choice" in /config frees it
  const byDefault = generationGuide(withPage(lorasOn()), testDocs)
  assert(byDefault.includes('fixed the LoRAs in /config') && !byDefault.includes('How to prompt this model'), 'the default keeps the stack and adds no words')
  const free = generationGuide(withPage(lorasOn({ loraPolicy: 'free' })), testDocs)
  assert(!free.includes('fixed the LoRAs in /config') && free.includes('This LoRA tree is applied'), 'free keeps the LoRA lines and no fixed line')

  const kept = generationGuide(withPage(lorasOn({ loraPolicy: 'keep' })), testDocs)
  assert(kept.includes('The user fixed the LoRAs in /config: the stack stays as it is.') && kept.includes('This LoRA tree is applied'), 'keep says the stack is fixed')

  // under none the run's LoRAs are already dropped (applyLoraPolicy, as the server resolves a run), so no LoRA line is left
  const offStack = resolveImageInference(applyLoraPolicy({ ...TEST_IMAGE_INFERENCE, loras, agent: { loraPolicy: 'none' } }), () => null, prompting)
  const none = generationGuide(withPage(offStack), testDocs)
  assert(!none.includes('This LoRA tree is applied') && !none.includes('fixed the LoRAs in /config') && !none.includes('LoRA "'), 'none says nothing about LoRAs')
})
