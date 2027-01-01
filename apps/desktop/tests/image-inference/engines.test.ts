import { test } from 'bun:test'
import { TEST_CATALOG } from '../support/settings.ts'
import { presetSteps, type ActiveImageEngine, type ActiveImageInference } from '../../src/lib/image-inference/config.ts'
import { checkEngineDeclaration } from '../../src/lib/engines/schema.ts'
import { engineRegistry } from '../../src/lib/engines/index.ts'
import { editGuide as editGuideWith, generationGuide as generationGuideWith } from '../../src/lib/image-inference/instructions.ts'
import { presetFor } from '../../src/lib/image-inference/prompting.ts'
import { editLabel, editOutput, planEdit, planGeneration, runPrompt, summarizeEdit as summarizeEditWith } from '../../src/lib/image-inference/plan.ts'
import { stepsFromEntries } from '../../src/lib/image-inference/loras.ts'
import { composePrompt, joinPromptParts, promptCapProblem, promptTokens, splitTags, withoutLeadingTriggers } from '../../src/lib/image-inference/prompt.ts'

import { defaultInference as defaultImageInference, engineText, preset, prompting, TEST_SIZES, testDocs } from '../support/agent-docs.ts'

const registry = engineRegistry(TEST_CATALOG)
const IMAGE_ENGINES = registry.image
const getEngine = (id: string) => registry.imageEngine(id)
const engineForWorkflow = (workflow: string) => registry.forWorkflow(workflow)
const keepsFrame = (workflow: string) => registry.keepsFrame(workflow)
const summarizeEdit = (workflow: string, parameters: Record<string, string | number | boolean>) => summarizeEditWith(workflow, parameters, TEST_CATALOG)
/** defineEngine's old single-engine check, now the registry's per-declaration validation. */
const defineEngine = <E extends { id: string; editing: unknown }>(engine: E) => { checkEngineDeclaration(engine as never); return engine }
const generationGuide = (active: ActiveImageInference) => generationGuideWith(active, testDocs)
const editGuide = (active: ActiveImageInference) => editGuideWith(active, testDocs)
const getPreset = (engine: { id: string }, id: string) => preset(engine.id, id)

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function rejects(operation: () => unknown, match: string) {
  try { operation() } catch (error) {
    assert(error instanceof Error && error.message.includes(match), String(error))
    return
  }
  throw new Error('Expected operation to throw')
}

const sdxl = getEngine('sdxl')
const qwen = getEngine('qwen-image')
const novaEngine: ActiveImageEngine = {
  engine: 'sdxl', definition: sdxl, clipSkip: null, steps: null, preset: preset('sdxl', 'illustrious'), sampling: { ...preset('sdxl', 'illustrious').sampling }, text: engineText('sdxl'), model: { name: 'sdxl/illustrious/nova.safetensors', title: 'Nova Anime XL', family: 'illustrious' },
  loraTree: stepsFromEntries([{ name: 'sdxl/ink.safetensors', strength: 0.8 }]),
  loras: [{ name: 'sdxl/ink.safetensors', strength: 0.8, title: 'Ink style', triggerWords: ['ink sketch', 'monochrome'] }],
  vae: { name: 'sdxl/sdxl_vae.safetensors', title: 'sdxl_vae' }, sizes: TEST_SIZES,
}
/** SDXL generates and re-draws its own images. */
const nova: ActiveImageInference = { ...novaEngine, edit: novaEngine }
/** SDXL generates, Qwen-Image edits (the default for SDXL). */
const novaQwenEdits: ActiveImageInference = { ...novaEngine, edit: defaultImageInference().edit }
const generation = { prompt: '1girl, solo, red hair', width: 832, height: 1216, steps: 28, seed: 5 }

test('the model family selects the most specific preset; unknown families use the engine\'s own', () => {
  const presets = prompting.sdxl.presets
  assert(presetFor(presets, ['noobai', 'illustrious', 'sdxl']).id === 'noobai')
  assert(presetFor(presets, ['illustrious', 'sdxl']).id === 'illustrious')
  assert(presetFor(presets, ['pony', 'sdxl']).id === 'pony')
  assert(presetFor(presets, ['sdxl']).id === 'sdxl' && presetFor(presets, []).id === 'sdxl' && presetFor(presets, ['flux1']).id === 'sdxl')
  assert(presetFor(prompting['qwen-image'].presets, ['qwen-image-2.1', 'qwen-image']).id === 'qwen-image')
  assert(presets[0].id === 'sdxl' && prompting['qwen-image'].presets[0].id === 'qwen-image', 'an engine\'s own preset comes first')
})

test('presets from the docs inherit from their parent and override what they name', () => {
  const illustrious = getPreset(sdxl, 'illustrious')
  const noobai = getPreset(sdxl, 'noobai')
  const pony = getPreset(sdxl, 'pony')
  assert(illustrious.qualityTags.includes('masterpiece') && illustrious.sampling.cfg === 5 && illustrious.sampling.clip_layer === -2 && illustrious.sampling.sampler === 'euler_ancestral')
  assert(noobai.sampling.sampler === 'euler_ancestral' && noobai.sampling.scheduler === 'normal' && noobai.sampling.cfg === 5 && noobai.sampling.steps === 28 && noobai.sampling.clip_layer === -2, 'NoobAI sets its own eps sampling: Euler a, cfg 5, 28 steps, clip skip 2')
  assert(noobai.rules.length === illustrious.rules.length + 1 && noobai.rules.filter((rule) => !rule.startsWith('V-pred models')).join() === illustrious.rules.join() && noobai.rules.some((rule) => rule.startsWith('V-pred models') && rule.includes('Euler only') && rule.includes('RescaleCFG to 0.2')), 'NoobAI keeps the Illustrious rules and adds its v-pred rule')
  assert(noobai.example === illustrious.example, 'NoobAI keeps the Illustrious example')
  assert(noobai.negativeTags.join() === [...illustrious.negativeTags, 'old', 'early', 'logo'].join(), '{{inherited}} extends the inherited tags')
  assert(pony.qualityTags[0] === 'score_9' && pony.rules[0].includes('source_anime') && pony.style === 'tags')
  assert(getPreset(sdxl, 'sdxl').sampling.clip_layer === -1 && getPreset(sdxl, 'sdxl').qualityTags.length === 0, 'plain SDXL: no quality tags, no clip skip')
  assert(illustrious.rules.at(-1) === 'Text in the image is unreliable; avoid asking for words.' && !illustrious.rules.some((rule) => rule.startsWith('Tags and short concrete phrases')), 'the engine\'s prompt rules follow the preset\'s own')
  assert(illustrious.length.max === 60 && getPreset(qwen, 'qwen-image').length.min === 300, 'Prompt length is inherited')
  let refused = false
  try { defineEngine({ ...sdxl, editing: { mode: 'img2img', denoise: { min: 0.5, max: 0.4, default: 0.45 } } }) } catch { refused = true }
  assert(refused, 'denoise bounds are checked')
})

test('tag prompts get quality tags and trigger words first, each tag once, and composing twice changes nothing', () => {
  const preset = getPreset(sdxl, 'illustrious')
  const once = composePrompt(preset, { prompt: 'Best Quality, 1girl, (red hair:1.2), pokemon \\(creature\\), 1girl', negative: 'hat, lowres' }, { triggerWords: ['ink sketch'], guidance: true })
  assert(once.prompt.startsWith('masterpiece, best quality, amazing quality, very aesthetic, absurdres, ink sketch, 1girl'), once.prompt)
  assert(once.prompt.includes('(red hair:1.2)') && once.prompt.includes('pokemon \\(creature\\)') && once.prompt.split('1girl').length === 2, 'weights and escapes survive, duplicates go')
  assert(once.negative.startsWith('lowres, worst quality') && once.negative.endsWith('blurry, hat'), once.negative)
  const twice = composePrompt(preset, { prompt: once.prompt, negative: once.negative }, { triggerWords: ['ink sketch'], guidance: true })
  assert(twice.prompt === once.prompt && twice.negative === once.negative, 'idempotent')
  assert(splitTags('a, (b, c:1.2), [d, e]\nf').join('|') === 'a|(b, c:1.2)|[d, e]|f')
})

test('prose prompts get missing trigger words in front and no negative prompt without guidance', () => {
  const preset = getPreset(qwen, 'qwen-image')
  const composed = composePrompt(preset, { prompt: 'The image shows a lighthouse.', negative: 'blurry' }, { triggerWords: ['ohwx style'], guidance: false })
  assert(composed.prompt === 'ohwx style. The image shows a lighthouse.' && composed.negative === '')
  assert(composePrompt(preset, { prompt: composed.prompt }, { triggerWords: ['ohwx style'], guidance: false }).prompt === composed.prompt)
  assert(joinPromptParts(['1girl, solo,', '', 'grey background'], 'tags') === '1girl, solo, grey background')
  assert(joinPromptParts(['One sentence.', 'Two.'], 'prose') === 'One sentence. Two.')
})

test('a label from the prompt skips the trigger words it starts with, whole words only', () => {
  const triggers = ['90s_anime_aesthetic', '1990s (style)', 'Claymation style', 'retro']
  assert(withoutLeadingTriggers('90s_anime_aesthetic, 1990s (style), retro, Claymation style. An old lighthouse keeper.', triggers) === 'An old lighthouse keeper.')
  assert(withoutLeadingTriggers('retrofuturist diner at night', triggers) === 'retrofuturist diner at night', 'a whole trigger only')
  assert(withoutLeadingTriggers('A keeper in a retro coat', triggers) === 'A keeper in a retro coat')
  assert(withoutLeadingTriggers('Claymation style', triggers) === 'Claymation style', 'nothing else left: the prompt itself')
})

test('engine → workflow: Qwen generates and edits by instruction; SDXL generates and re-draws with its preset sampling', () => {
  const qwenRun = planGeneration(defaultImageInference(), { ...generation, prompt: 'A lighthouse.' })
  assert(qwenRun.workflow === 'qwen-image-generate' && !('model' in qwenRun.parameters) && !('negative' in qwenRun.parameters) && !('cfg' in qwenRun.parameters), 'Qwen keeps its workflow defaults')
  const keep = planEdit(defaultImageInference(), { mode: 'instruction', instruction: 'Fix the wrist.', keepFrame: true, seed: 1 })
  assert(keep.workflow === 'qwen-image-edit-consistency' && planEdit(defaultImageInference(), { mode: 'instruction', instruction: 'Turn.', keepFrame: false, seed: 1 }).workflow === 'qwen-image-edit')

  const run = planGeneration(nova, { ...generation, negative: 'hat' })
  assert(run.workflow === 'sdxl-generate' && run.parameters.model === 'sdxl/illustrious/nova.safetensors')
  assert(JSON.stringify(run.parameters.loras) === JSON.stringify([{ name: 'sdxl/ink.safetensors', strength: 0.8 }]) && run.parameters.vae === 'sdxl/sdxl_vae.safetensors')
  assert(!('vae' in planGeneration({ ...nova, vae: null }, generation).parameters), 'no override runs the checkpoint\'s own VAE')
  assert(run.parameters.sampler === 'euler_ancestral' && run.parameters.cfg === 5 && run.parameters.clip_layer === -2 && run.parameters.width === 832)
  assert(run.prompt === run.parameters.prompt && run.prompt.startsWith('masterpiece') && run.prompt.includes('ink sketch, monochrome, 1girl'))
  assert(String(run.parameters.negative).endsWith(', hat'))
  assert(runPrompt(nova, '1girl, solo, red hair') === run.prompt.replace(', hat', ''), 'runPrompt is what a run sends')

  const pony = planGeneration({ ...nova, preset: preset('sdxl', 'pony'), sampling: { ...preset('sdxl', 'pony').sampling }, loraTree: [], loras: [] }, generation)
  assert(pony.prompt.startsWith('score_9, score_8_up, score_7_up, score_6_up, score_5_up, score_4_up, 1girl') && pony.parameters.cfg === 7 && JSON.stringify(pony.parameters.loras) === '[]', pony.prompt)

  const redraw = planEdit(nova, { mode: 'img2img', prompt: '1girl, blue hair', denoise: 0.4, seed: 9 })
  assert(redraw.workflow === 'sdxl-edit' && redraw.parameters.denoise === 0.4 && redraw.parameters.model === nova.model.name && redraw.parameters.seed === 9)
  rejects(() => planEdit(nova, { mode: 'img2img', prompt: 'x', denoise: 0.95, seed: 1 }), 'denoise must be between 0.2 and 0.85')
  rejects(() => planEdit(nova, { mode: 'instruction', instruction: 'Remove the hat.', keepFrame: false, seed: 1 }), 'does not follow instructions')
  rejects(() => planEdit(defaultImageInference(), { mode: 'img2img', prompt: 'x', denoise: 0.5, seed: 1 }), 'follow a written instruction')
  rejects(() => planGeneration({ ...nova, model: { name: null, title: null, family: null } }, generation), 'Type /config')

  const qwenEdit = planEdit(novaQwenEdits, { mode: 'instruction', instruction: 'Make her hair blue.', keepFrame: false, seed: 3 })
  assert(qwenEdit.workflow === 'qwen-image-edit' && qwenEdit.prompt === 'Make her hair blue.', 'an SDXL image is edited by Qwen-Image, without SDXL quality tags or trigger words')
  assert(!('model' in qwenEdit.parameters) && JSON.stringify(qwenEdit.parameters.loras) === '[]' && !('cfg' in qwenEdit.parameters) && !('vae' in qwenEdit.parameters), 'edits use the edit choice\'s model, LoRA stack, VAE and sampling')
  assert(planEdit(novaQwenEdits, { mode: 'instruction', instruction: 'Fix the hand.', keepFrame: true, seed: 3 }).workflow === 'qwen-image-edit-consistency')
  rejects(() => planEdit(novaQwenEdits, { mode: 'img2img', prompt: 'x', denoise: 0.5, seed: 1 }), 'follow a written instruction')
  assert(planGeneration(novaQwenEdits, generation).workflow === 'sdxl-generate', 'generation stays on SDXL')
})

test('recorded edits are read back by their workflow', () => {
  assert(engineForWorkflow('sdxl-edit') === sdxl && engineForWorkflow('qwen-image-edit-consistency') === qwen && engineForWorkflow('other') === null)
  assert(keepsFrame('qwen-image-edit-consistency') && !keepsFrame('sdxl-edit'))
  assert(editLabel(summarizeEdit('sdxl-edit', { denoise: 0.55 })) === 're-drawn · denoise 0.55')
  assert(editLabel(summarizeEdit('qwen-image-edit-consistency', {})) === 'keep framing' && editLabel(summarizeEdit('qwen-image-edit', {})) === 'free edit')
})

test('agent rules come only from the active engine and preset', () => {
  const tags = `${generationGuide(nova)}\n${editGuide(nova)}`
  assert(tags.includes('Illustrious XL') && tags.includes('Danbooru') && tags.includes('masterpiece, best quality'), 'Illustrious tag rules')
  assert(tags.includes('ink sketch, monochrome') && tags.includes('Ink style'), 'the LoRA and its trigger words')
  assert(tags.includes('denoise between 0.2 and 0.85') && tags.includes('832×1216') && tags.includes('pass negative'))
  assert(!/observer|keep_frame|<image2>|Qwen/.test(tags), 'no Qwen rules on SDXL')
  const prose = `${generationGuide(defaultImageInference())}\n${editGuide(defaultImageInference())}`
  assert(prose.includes('observer') && prose.includes('keep_frame') && prose.includes('896×1344'))
  assert(!/Danbooru|denoise|score_9|pass negative|masterpiece, best/.test(prose), 'no SDXL rules on Qwen')
  const mixed = editGuide(novaQwenEdits)
  assert(mixed.includes('keep_frame') && mixed.includes('Edits run on Qwen-Image') && mixed.includes('plain English sentences, not tags'), 'SDXL generation with Qwen edits explains the edits')
  assert(!/denoise|Danbooru/.test(mixed) && !/Edits run on/.test(editGuide(nova)) && !/Edits run on/.test(editGuide(defaultImageInference())))
  const documented = generationGuide({ ...nova, loras: [{ ...nova.loras[0], docs: { title: 'Ink', url: null, creator: null, baseModel: 'Illustrious', family: 'illustrious', triggerWords: ['ink sketch'], tags: ['style'], text: 'Put "chastity cage" in the negative.', examples: [{ prompt: '1girl, ink sketch, smile', negative: 'lowres' }], loras: [], loraSample: 0 } }] })
  assert(documented.includes('its model page') && documented.includes('Trigger words: ink sketch') && documented.includes('Base model: Illustrious') && documented.includes('Put "chastity cage" in the negative.') && documented.includes('1. 1girl, ink sketch, smile\n   negative: lowres'), 'the LoRA\'s docs follow the generation rules')
  assert(!generationGuide(nova).includes('its model page'), 'no docs section without docs')
  const withNotes = (notes: { topic: string; verdict: string; text: string; prompting: string | null; strength: number | null; author: string }[]) => generationGuide({ ...nova, loras: [{ ...nova.loras[0], docs: { title: 'Ink', url: null, creator: null, baseModel: null, family: null, triggerWords: [], tags: [], text: 'Page.', examples: [], loras: [], loraSample: 0, notes } }] })
  const noted = withNotes([{ topic: 'ink style', verdict: 'recommended', text: 'Clean lines.', prompting: 'ink sketch', strength: 0.8, author: 'scout' }, { topic: 'faces', verdict: 'rejected', text: 'Warps them.', prompting: null, strength: null, author: 'scout' }])
  assert(noted.includes('What the model assistant learned (follow it over the page when they differ):') && noted.includes('- [recommended] ink style: Clean lines. Prompting: ink sketch Strength: 0.8') && noted.includes('- [rejected] faces: Warps them.'), 'the notes follow the page')
  assert(!withNotes([]).includes('What the model assistant learned'), 'no heading without notes')
  assert(generationGuide(novaQwenEdits).includes('every generated image (not to edits)') && generationGuide(nova).includes('every image, generated or edited'), 'the agent knows where the LoRA stack applies')
  assert(IMAGE_ENGINES.every((engine) => prompting[engine.id].presets.every((item) => item.rules.length && item.length.max > item.length.min)))
})

test('clip skip: the preset\'s by default, the /config choice, or one run\'s own; engines without one refuse it', () => {
  const illustrious = { ...nova, clipSkip: 2 }
  assert(planGeneration(illustrious, generation).parameters.clip_layer === -2, 'the preset\'s clip skip (2)')
  assert(planGeneration({ ...illustrious, clipSkip: 1 }, generation).parameters.clip_layer === -1, 'the /config choice')
  assert(planGeneration({ ...illustrious, clipSkip: 1 }, { ...generation, clipSkip: 3 }).parameters.clip_layer === -3, 'one run\'s own')
  assert(planEdit({ ...illustrious, edit: illustrious }, { mode: 'img2img', prompt: '1girl', denoise: 0.5, seed: 1, clipSkip: 4 }).parameters.clip_layer === -4)
  rejects(() => planGeneration(illustrious, { ...generation, clipSkip: 13 }), 'Clip skip is 1–12')
  rejects(() => planGeneration(defaultImageInference(), { ...generation, prompt: 'A fox.', clipSkip: 2 }), 'has no clip skip')
  assert(!('clip_layer' in planGeneration(defaultImageInference(), { ...generation, prompt: 'A fox.' }).parameters), 'Qwen has none')
  assert(generationGuide(illustrious).includes('Clip skip is 2') && !generationGuide(defaultImageInference()).includes('Clip skip'))
})

test('FLUX.1 [dev]: prose prompts without negatives, its guidance sampling, and img2img edits with its model and standard VAE', async () => {
  const flux = getEngine('flux1-dev')
  const active: ActiveImageEngine = {
    engine: 'flux1-dev', definition: flux, clipSkip: null, steps: null, preset: preset('flux1-dev', 'flux1-dev'), sampling: { ...preset('flux1-dev', 'flux1-dev').sampling }, text: engineText('flux1-dev'),
    model: { name: 'flux1/flux1-dev.safetensors', title: 'FLUX.1 [dev]', family: 'flux1-dev' }, loraTree: [], loras: [], vae: { name: 'flux1/ae.safetensors', title: 'ae' },
  }
  const inference: ActiveImageInference = { ...active, edit: active }
  const run = planGeneration(inference, { prompt: 'A lighthouse at dusk.', width: 1024, height: 1024, steps: 28, seed: 1, negative: 'fog' })
  assert(run.workflow === 'flux1-dev-generate' && !('negative' in run.parameters), 'guidance-distilled: no negative prompt')
  assert(run.parameters.guidance === 3.5 && run.parameters.cfg === 1 && run.parameters.sampler === 'euler' && run.parameters.vae === 'flux1/ae.safetensors')
  const edit = planEdit(inference, { mode: 'img2img', prompt: 'A lighthouse in snow.', denoise: 0.72, seed: 2 })
  assert(edit.workflow === 'flux1-dev-edit' && edit.parameters.denoise === 0.72 && edit.parameters.model === 'flux1/flux1-dev.safetensors')
  rejects(() => planEdit(inference, { mode: 'instruction', instruction: 'Add snow.', keepFrame: false, seed: 1 }), 'does not follow instructions')
})

test('Krea 2: Turbo sampling from its preset (8 steps over the session default, cfg 1, er_sde), no negative prompt; a run\'s own steps win', () => {
  const krea = getEngine('krea2')
  const active: ActiveImageEngine = {
    engine: 'krea2', definition: krea, clipSkip: null, preset: preset('krea2', 'krea2'), sampling: { ...preset('krea2', 'krea2').sampling }, text: engineText('krea2'), steps: presetSteps(preset('krea2', 'krea2')),
    model: { name: 'krea2/redcraft.safetensors', title: 'RedCraft', family: 'krea2' }, loraTree: [], loras: [], vae: { name: 'qwen_image_vae.safetensors', title: 'Qwen-Image VAE' },
  }
  const inference: ActiveImageInference = { ...active, edit: active }
  const run = planGeneration(inference, { prompt: 'A lighthouse at dusk.', width: 1024, height: 1024, defaultSteps: 40, seed: 1, negative: 'fog' })
  assert(run.workflow === 'krea2-generate' && !('negative' in run.parameters), 'cfg 1: no negative prompt')
  assert(run.parameters.steps === 8 && run.parameters.cfg === 1 && run.parameters.sampler === 'er_sde' && run.parameters.scheduler === 'simple', 'the preset\'s Turbo sampling')
  assert(planGeneration(inference, { prompt: 'A lighthouse.', width: 1024, height: 1024, steps: 20, defaultSteps: 40, seed: 1 }).parameters.steps === 20, 'a run\'s own steps')
  // a /config step count (a 4-step LoRA) beats the preset's; edits on the same choice use it too
  const fourStep: ActiveImageInference = { ...inference, steps: 4, edit: { ...active, steps: 4 } }
  assert(planGeneration(fourStep, { prompt: 'A lighthouse.', width: 1024, height: 1024, defaultSteps: 40, seed: 1 }).parameters.steps === 4, 'the /config steps')
  assert(planEdit(fourStep, { mode: 'instruction', instruction: 'Make it night.', keepFrame: false, seed: 1 }).parameters.steps === 4, 'edits use the choice\'s steps')
  assert(planGeneration({ ...inference, steps: null }, { prompt: 'A lighthouse.', width: 1024, height: 1024, defaultSteps: 40, seed: 1 }).parameters.steps === 40, 'no model or /config steps: the session default')
})

test('every shipped engine runs workflows that declare every parameter its plans send, and has its own preset', async () => {
  const { loadWorkflow } = await import('../../src/server/comfy/workflows.ts')
  const { findRepositoryPath } = await import('../../src/server/workspace-root.ts')
  const { join } = await import('node:path')
  const directory = findRepositoryPath(join('infrastructure', 'configuration', 'workflows', 'comfyui'))!
  for (const engine of IMAGE_ENGINES) {
    const own = preset(engine.id, engine.id)
    assert(own.families.length === 0, `${engine.id}: its own preset names no families`)
    const active: ActiveImageEngine = {
      engine: engine.id, definition: engine, clipSkip: null, steps: null, preset: own, sampling: { ...own.sampling }, text: engineText(engine.id),
      model: { name: 'model.safetensors', title: 'Model', family: null },
      loraTree: stepsFromEntries([{ name: 'lora.safetensors', strength: 1 }]), loras: [{ name: 'lora.safetensors', strength: 1, title: 'LoRA', triggerWords: [] }],
      vae: engine.vae ? { name: 'vae.safetensors', title: 'VAE' } : null,
    }
    const inference: ActiveImageInference = { ...active, edit: active }
    const runs = [planGeneration(inference, { prompt: 'A lighthouse.', width: 1024, height: 1024, steps: 20, seed: 1 })]
    // an engine with no edits (Ideogram 4) plans generation alone
    if (engine.editing.mode !== 'none') {
      runs.push(engine.editing.mode === 'img2img'
        ? planEdit(inference, { mode: 'img2img', prompt: 'A lighthouse.', denoise: engine.editing.denoise.default, seed: 1 })
        : planEdit(inference, { mode: 'instruction', instruction: 'Add snow.', keepFrame: false, seed: 1 }))
      // an edit at another size and shape: every fit the engine takes
      const source = { width: 540, height: 768 }
      const fits = engine.editing.mode === 'instruction' ? ['extend', 'crop', 'reframe'] as const : ['crop'] as const
      for (const fit of fits) {
        const output = editOutput({ definition: engine, sizes: null }, source, { size: '16:10', fit }, { min: 256, max: 4096, multiple: 16 })
        runs.push(engine.editing.mode === 'img2img'
          ? planEdit(inference, { mode: 'img2img', prompt: 'A lighthouse.', denoise: engine.editing.denoise.default, seed: 1, size: source, output })
          : planEdit(inference, { mode: 'instruction', instruction: 'Add snow.', keepFrame: false, seed: 1, size: source, output }))
      }
      if (engine.editing.mode === 'instruction' && engine.editing.keepFrameWorkflow) {
        runs.push(planEdit(inference, { mode: 'instruction', instruction: 'Fix the wrist.', keepFrame: true, seed: 1, size: source, output: editOutput({ definition: engine, sizes: null }, source, {}, { min: 256, max: 4096, multiple: 16 }) }))
      }
    }
    for (const run of runs) {
      const definition = await loadWorkflow(run.workflow, directory)
      for (const key of Object.keys(run.parameters)) assert(key in definition.parameters, `${run.workflow} does not declare ${key}`)
    }
  }
})

test('engine performance reaches its workflows: PyTorch attention on Qwen-Image (INT8 ConvRot), Comfy Kitchen attention on FLUX.1 [dev] and Krea 2, FLUX.1 [dev] cast to fp8 while loading, SDXL on its defaults', () => {
  const parameters = (id: string) => {
    const engine = IMAGE_ENGINES.find((item) => item.id === id)!
    const own = preset(id, id)
    const active: ActiveImageEngine = {
      engine: id, definition: engine, clipSkip: null, steps: null, preset: own, sampling: { ...own.sampling }, text: engineText(id),
      model: { name: 'model.safetensors', title: 'Model', family: null }, loraTree: [], loras: [], vae: null,
    }
    return planGeneration({ ...active, edit: active }, { prompt: 'A lighthouse.', width: 1024, height: 1024, steps: 20, seed: 1 }).parameters
  }
  const qwen = parameters('qwen-image'), flux = parameters('flux1-dev'), krea = parameters('krea2'), sdxl = parameters('sdxl')
  assert(qwen.attention === 'pytorch attention' && !('weight_dtype' in qwen), JSON.stringify(qwen))
  assert(flux.attention === 'comfy kitchen attention' && flux.weight_dtype === 'fp8_e4m3fn_fast', JSON.stringify(flux))
  assert(krea.attention === 'comfy kitchen attention' && !('weight_dtype' in krea), JSON.stringify(krea))
  assert(!('attention' in sdxl) && !('weight_dtype' in sdxl), JSON.stringify(sdxl))
})

test('an edit that extends the picture to a new shape has the engine\'s own words fill the new space; other shapes add nothing', () => {
  const inference = defaultImageInference()
  const source = { width: 540, height: 768 }
  const plan = (fit: 'extend' | 'reframe', active = inference) => planEdit(active, {
    mode: 'instruction', instruction: 'Add a mug on the table.', keepFrame: false, seed: 1, size: source,
    output: { width: 1280, height: 800, fit, ...(fit === 'extend' ? { place: { width: 563, height: 800, x: 358, y: 0 } } : {}) },
  })
  const extended = plan('extend')
  assert(extended.prompt.startsWith('Add a mug on the table. Outpaint the image: keep the whole picture exactly as it is and show more of the scene') && extended.parameters.extend === true && extended.parameters.fit_width === 563 && !('offset_x' in extended.parameters) && !('scale' in extended.parameters), extended.prompt)
  // a workflow that extends on a canvas of its own also takes where the source sits and how small its blurred copy starts
  const canvas = plan('extend', { ...inference, edit: { ...inference.edit, canvasWorkflows: [inference.edit.definition.workflows.edit!] } })
  assert(canvas.parameters.offset_x === 358 && canvas.parameters.offset_y === 0 && canvas.parameters.blur_width === 53 && canvas.parameters.blur_height === 33, JSON.stringify(canvas.parameters))
  const reframed = plan('reframe')
  assert(reframed.prompt === 'Add a mug on the table.' && reframed.parameters.reframe === true && !('scale' in reframed.parameters), reframed.prompt)
})

test('Qwen-Image reads at most 1,000 prompt tokens: a longer prompt or instruction comes back to be compressed, never cut, and the guides say so', () => {
  const active = defaultImageInference()
  assert(active.definition.promptTokens === 1000)
  // measured with Qwen's own tokenizer, the preset's example (378 words) is 456 tokens: the estimate reads a little high
  const example = getPreset(qwen, 'qwen-image').example!
  const estimate = promptTokens(example)
  assert(estimate >= 456 && estimate <= 480, `estimate ${estimate}`)
  const long = Array.from({ length: 12 }, () => example).join(' ')
  rejects(() => planGeneration(active, { prompt: long, width: 1024, height: 1024, steps: 8, seed: 1 }), 'Over the cap')
  rejects(() => planEdit(active, { mode: 'instruction', instruction: long, keepFrame: false, seed: 1, size: { width: 1024, height: 1024 } }), 'Over the cap')
  // within the cap the prompt goes whole: nothing is ever cut
  assert(planGeneration(active, { prompt: example, width: 1024, height: 1024, steps: 8, seed: 1 }).prompt.includes(example.slice(-80)), 'a prompt within the cap is sent whole')
  const guide = generationGuide(active)
  assert(guide.includes('1,000 tokens (about 800 words)') && guide.includes('over the cap'), guide)
  assert(editGuide(active).includes('1,000 tokens'), 'the edit guide names the cap for instruction edits')
  // an engine without a cap says and refuses nothing
  assert(!generationGuide(nova).includes('tokens (about'), 'SDXL has no cap')
  assert(promptCapProblem('x'.repeat(10_000), undefined, 'SDXL') === null)
})

/** A new engine's own preset on its own model, with no LoRA and no /config choice: the engine's steps and sampling (the Krea 2 pattern). */
function ownInference(id: string): ActiveImageInference {
  const definition = getEngine(id)
  const own = getPreset(definition, id)
  const active: ActiveImageEngine = {
    engine: id, definition, clipSkip: null, preset: own, sampling: { ...own.sampling }, text: engineText(id), steps: presetSteps(own),
    model: { name: `${id}/model.safetensors`, title: 'Model', family: null }, loraTree: [], loras: [], vae: definition.vae ? { name: 'vae.safetensors', title: 'VAE' } : null,
  }
  return { ...active, edit: active }
}

test('the six new image engines run their own presets: guidance decides the negative prompt, the preset sets steps, cfg and sampler, and edits take their own workflows', () => {
  const runs: [id: string, steps: number, cfg: number, sampler: string, guidance: boolean][] = [
    ['flux3-klein', 16, 1, 'euler', false], ['moss-image', 50, 3, 'euler', true], ['anima', 30, 4.5, 'er_sde', true],
    ['z-image', 8, 1, 'res_multistep', false], ['ponyv7', 30, 3.5, 'euler', true], ['chroma', 26, 3.8, 'euler', true],
  ]
  for (const [id, steps, cfg, sampler, guidance] of runs) {
    const run = planGeneration(ownInference(id), { prompt: 'A lighthouse at dusk.', width: 1024, height: 1024, defaultSteps: 40, seed: 1, negative: 'fog' })
    assert(run.workflow === `${id}-generate` && run.parameters.steps === steps && run.parameters.cfg === cfg && run.parameters.sampler === sampler, `${id}: ${run.workflow} ${JSON.stringify(run.parameters)}`)
    assert(('negative' in run.parameters) === guidance, `${id}: a negative prompt only where guidance is on`)
  }
  for (const [id, denoise] of [['moss-image', 0.55], ['anima', 0.55], ['z-image', 0.6], ['ponyv7', 0.6], ['chroma', 0.6]] as const) {
    const edit = planEdit(ownInference(id), { mode: 'img2img', prompt: 'A lighthouse at dusk.', denoise, seed: 1 })
    assert(edit.workflow === `${id}-edit` && edit.parameters.denoise === denoise, `${id}: img2img edits on its own workflow`)
  }
  const klein = planEdit(ownInference('flux3-klein'), { mode: 'instruction', instruction: 'Add snow.', keepFrame: false, seed: 1 })
  assert(klein.workflow === 'flux3-klein-edit', 'FLUX 3 Klein edits by instruction on its own workflow')
  assert(getEngine('moss-image').promptTokens === 4096 && getEngine('flux3-klein').promptTokens === 3584 && getEngine('anima').promptTokens === undefined, 'the declared prompt caps: MOSS-Image 4,096 and FLUX 3 Klein 3,584 (Anima has none)')
  assert(getEngine('anima').refine?.scale === 1.5 && getEngine('anima').face?.size === 1024, 'Anima declares a second pass and a face pass')
  assert(getEngine('z-image').control?.workflow === 'z-image-control', 'Z-Image declares its ControlNet workflow')
})

test('MiniMax H3 Image: 6 steps at cfg 1 with euler and no negative, instruction edits with references on its own workflow, its own support stage and a 4,096-token cap', () => {
  const h3 = getEngine('minimax-h3-image')
  assert(h3.target === 'comfyui/minimax-h3-image' && h3.supportStage === 'minimax-h3-image' && h3.promptTokens === 4096 && !h3.guidance, 'its Weightroom target, support stage, prompt cap and no guidance')
  assert(h3.editing.mode === 'instruction' && h3.editing.references && h3.workflows.edit === 'minimax-h3-image-edit', 'edits by instruction with references, on its own workflow')
  assert(registry.role('minimax-h3-image', 'model')?.standardStage === 'minimax-h3-image-model', 'the INT8 ConvRot DiT is its standard model stage')
  assert(registry.role('minimax-h3-image', 'vae')?.families.every((family) => 'is' in family && family.is === 'minimax-h3-image'), 'its own image VAE, never the H3 video VAE')
  const loraFits = (registry.role('minimax-h3-image', 'lora')?.families ?? []).map((family) => `${'within' in family ? family.within : family.is} ${family.fit}`)
  assert(JSON.stringify(loraFits) === JSON.stringify(['minimax-h3-image native', 'minimax-h3 compatible']), `its own LoRAs, and H3 video LoRAs as compatible: ${loraFits}`)
  const run = planGeneration(ownInference('minimax-h3-image'), { prompt: 'A lighthouse at dusk.', width: 2048, height: 2048, defaultSteps: 40, seed: 1, negative: 'fog' })
  assert(run.workflow === 'minimax-h3-image-generate' && run.parameters.steps === 6 && run.parameters.cfg === 1 && run.parameters.sampler === 'euler' && run.parameters.scheduler === 'simple', JSON.stringify(run.parameters))
  assert(!('negative' in run.parameters), 'no negative prompt reaches the workflow')
  const edit = planEdit(ownInference('minimax-h3-image'), { mode: 'instruction', instruction: 'Put the hat from <Picture 2> on the man in <Picture 1>.', keepFrame: false, seed: 1 })
  assert(edit.workflow === 'minimax-h3-image-edit' && edit.parameters.steps === 6 && !('negative' in edit.parameters), JSON.stringify(edit.parameters))
})

test('the two tier-2 image engines: HiDream-O1 is one checkpoint that edits by instruction with references; Ideogram 4 takes no edits, and its support stage and unconditional twin are its own', () => {
  const hidream = getEngine('hidream-o1')
  assert(hidream.model.kind === 'checkpoint' && !hidream.vae && !hidream.supportStage && !hidream.control, 'HiDream-O1 is one checkpoint: no separate encoder, VAE or control')
  assert(hidream.editing.mode === 'instruction' && hidream.editing.references && hidream.workflows.edit === 'hidream-o1-edit', 'HiDream-O1 edits by instruction, with references, on its own workflow')
  const ideogram = getEngine('ideogram4')
  assert(ideogram.editing.mode === 'none' && ideogram.workflows.edit === undefined && !ideogram.guidance, 'Ideogram 4 takes no edits and no negative prompt')
  assert(ideogram.supportStage === 'ideogram4' && ideogram.promptTokens === 2048 && ideogram.performance === undefined, 'Ideogram 4 loads its support stage, reads 2,048 prompt tokens and declares no performance settings')
  assert(registry.role('ideogram4', 'uncond')?.standardStage === 'ideogram4-uncond', 'the unconditional twin has a stage of its own')
  rejects(() => planEdit({ edit: { definition: ideogram } } as never, { mode: 'instruction', instruction: 'Add snow.', keepFrame: false, seed: 1 }), 'takes no edits')
})
