import { readFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { activeVisionEngine, createEngineRegistry, roleFits, type EngineDeclaration } from '../../../src/lib/engines/registry.ts'
import * as v from 'valibot'
import { checkEngineDeclaration, engineDeclarationSchema } from '../../../src/lib/engines/schema.ts'
import { engineRegistry } from '../../../src/lib/engines/index.ts'
import { TEST_CATALOG } from '../../support/settings.ts'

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

const sdxlDeclaration: EngineDeclaration = {
  id: 'sdxl', label: 'SDXL', short: 'SDXL', runtime: 'comfyui-image', target: 'comfyui/sdxl-illustrious',
  roles: [
    { role: 'model', label: 'Checkpoint', kinds: ['checkpoint'], families: [{ within: 'illustrious', fit: 'native' }], folder: 'checkpoints', required: true },
    { role: 'lora', label: 'LoRA', kinds: ['lora'], families: [{ within: 'illustrious', fit: 'native' }], folder: 'loras' },
    { role: 'vae', label: 'VAE', kinds: ['vae'], families: [{ within: 'sdxl', fit: 'native' }], folder: 'vae', standardStage: 'sdxl' },
  ],
  preferredFamily: 'illustrious', workflows: { generate: 'sdxl-generate', edit: 'sdxl-edit' },
  editing: { mode: 'img2img', denoise: { min: 0.2, max: 0.85, default: 0.55 } }, guidance: true,
}
const qwenDeclaration: EngineDeclaration = {
  id: 'qwen-image', label: 'Qwen-Image 2.1', short: 'Qwen 2.1', runtime: 'comfyui-image', target: 'comfyui/qwen-image-2.1',
  roles: [
    { role: 'model', label: 'Diffusion model', kinds: ['diffusion-model'], families: [{ is: 'qwen-image-2.1', fit: 'native' }], folder: 'diffusion_models' },
    { role: 'lora', label: 'LoRA', kinds: ['lora'], families: [{ within: 'qwen-image', fit: 'native' }], folder: 'loras' },
  ],
  preferredFamily: 'qwen-image-2.1', workflows: { generate: 'qwen-image-generate', edit: 'qwen-image-edit' },
  editing: { mode: 'instruction', keepFrameWorkflow: 'qwen-image-edit-consistency', references: true }, guidance: false,
}
test('the registry is deterministic: same input, same `all` order, regardless of declaration order', () => {
  const a = createEngineRegistry({ core: [sdxlDeclaration, qwenDeclaration], plugins: [] })
  const b = createEngineRegistry({ core: [qwenDeclaration, sdxlDeclaration], plugins: [] })
  assert(a.all.map((engine) => engine.id).join() === b.all.map((engine) => engine.id).join())
  assert(a.all.map((engine) => engine.id).join() === 'qwen-image,sdxl', 'sorted by id')
  assert(a.image.length === 2 && a.all.length === 2)
  assert(a.all.every((engine) => engine.origin === 'core'))
})

test('a duplicate engine id, core vs plugin or between plugins, throws naming both owners', () => {
  rejects(() => createEngineRegistry({ core: [sdxlDeclaration], plugins: [{ plugin: 'video', engines: [sdxlDeclaration] }] }),
    'Duplicate engine id "sdxl" (core and video)')
  rejects(() => createEngineRegistry({ core: [], plugins: [{ plugin: 'a', engines: [sdxlDeclaration] }, { plugin: 'b', engines: [{ ...sdxlDeclaration }] }] }),
    'Duplicate engine id "sdxl" (a and b)')
})

test('a plugin contributes its own engine, tagged with its plugin id as origin', () => {
  const registry = createEngineRegistry({ core: [qwenDeclaration], plugins: [{ plugin: 'video', engines: [sdxlDeclaration] }] })
  assert(registry.get('qwen-image')?.origin === 'core')
  assert(registry.get('sdxl')?.origin === 'video')
  assert(registry.image.length === 2)
})

test('duplicate workflow ids across engines throw', () => {
  const clashing: EngineDeclaration = { ...sdxlDeclaration, id: 'sdxl2', workflows: { generate: 'qwen-image-generate', edit: 'sdxl-edit' } }
  rejects(() => createEngineRegistry({ core: [qwenDeclaration, clashing], plugins: [] }), 'Duplicate workflow id "qwen-image-generate"')
})

test('workflow lookups: forWorkflow finds generate/edit/keep-frame, keepsFrame only the keep-frame workflow', () => {
  const registry = createEngineRegistry({ core: [sdxlDeclaration, qwenDeclaration], plugins: [] })
  assert(registry.forWorkflow('sdxl-edit')?.id === 'sdxl')
  assert(registry.forWorkflow('qwen-image-edit-consistency')?.id === 'qwen-image')
  assert(registry.forWorkflow('nope') === null)
  assert(registry.keepsFrame('qwen-image-edit-consistency') && !registry.keepsFrame('qwen-image-edit') && !registry.keepsFrame('sdxl-edit'))
})

test('imageEngine throws by name for an unknown id; image engines expose model/lora/vae accessors from their roles', () => {
  const registry = createEngineRegistry({ core: [sdxlDeclaration, qwenDeclaration], plugins: [] })
  rejects(() => registry.imageEngine('nope'), 'Unknown image engine "nope".')
  const sdxl = registry.imageEngine('sdxl')
  assert(sdxl.model.kind === 'checkpoint' && sdxl.model.folder === 'checkpoints' && sdxl.model.required === true)
  assert(sdxl.lora.kind === 'lora' && sdxl.lora.folder === 'loras')
  assert(sdxl.vae?.kind === 'vae' && sdxl.vae.standardStage === 'sdxl')
  const qwen = registry.imageEngine('qwen-image')
  assert(qwen.vae === undefined, 'an engine without a vae role has no vae accessor')
})

test('role() looks up one role of one engine by name', () => {
  const registry = createEngineRegistry({ core: [sdxlDeclaration], plugins: [] })
  assert(registry.role('sdxl', 'vae')?.standardStage === 'sdxl')
  assert(registry.role('sdxl', 'nope') === null)
  assert(registry.role('nope', 'model') === null)
})

test('image engines must declare model and lora roles; role names are unique per engine', () => {
  rejects(() => createEngineRegistry({ core: [{ ...sdxlDeclaration, roles: sdxlDeclaration.roles.filter((role) => role.role !== 'lora') }], plugins: [] }), "image engines need a 'lora' role")
  rejects(() => createEngineRegistry({ core: [{ ...sdxlDeclaration, roles: [...sdxlDeclaration.roles, { ...sdxlDeclaration.roles[0]! }] }], plugins: [] }), 'role names must be unique')
})

test('modelRules: one rule per role (kinds in its families, formats and sources), without fit, deduplicated and sorted', () => {
  const registry = createEngineRegistry({ core: [sdxlDeclaration, qwenDeclaration], plugins: [] })
  const rules = registry.modelRules()
  assert(rules.length === 5, JSON.stringify(rules))
  const json = rules.map((rule) => JSON.stringify(rule))
  assert(json.every((rule, index) => index === 0 || json[index - 1]! <= rule), 'sorted')
  assert(json.includes(JSON.stringify({ kinds: ['vae'], families: [{ within: 'sdxl' }] })), 'a VAE family is wanted only for VAEs')
  assert(!json.some((rule) => rule.includes('fit')), 'fit is the app\'s own ranking, not scope')
  const twice = createEngineRegistry({ core: [sdxlDeclaration, { ...sdxlDeclaration, id: 'sdxl-copy', workflows: { generate: 'copy-generate', edit: 'copy-edit' } }], plugins: [] })
  assert(twice.modelRules().length === 3, 'identical roles of two engines are one rule')
  const hubOnly = createEngineRegistry({ core: [{ ...qwenDeclaration, roles: [{ ...qwenDeclaration.roles[0]!, sources: ['hf'] }, qwenDeclaration.roles[1]!] }], plugins: [] })
  assert(JSON.stringify(hubOnly.modelRules().find((rule) => rule.kinds.includes('diffusion-model'))!.sources) === '["hf"]')
})

test('roleFits: `is` takes only that family, `within` its lineage; an unknown family fits', () => {
  const lora = { families: [{ is: 'qwen-image-2.1', fit: 'native' as const }, { within: 'illustrious', fit: 'native' as const }] }
  assert(roleFits(lora, ['qwen-image-2.1', 'qwen-image']))
  assert(!roleFits(lora, ['qwen-image-edit', 'qwen-image']), 'a sibling family is not taken')
  assert(roleFits(lora, ['noobai', 'illustrious', 'sdxl']), 'a descendant of a `within` family is taken')
  assert(!roleFits(lora, ['sdxl']))
  assert(roleFits(lora, []))
})

test('a denoise range outside 0 < min <= default <= max <= 1 is refused', () => {
  rejects(() => createEngineRegistry({ core: [{ ...sdxlDeclaration, editing: { mode: 'img2img', denoise: { min: 0.5, max: 0.4, default: 0.45 } } }], plugins: [] }),
    'denoise bounds')
})

test('engineRegistry(catalog) is one registry per catalog object, and the enabled plugins come with the catalog', async () => {
  const a = engineRegistry(TEST_CATALOG)
  assert(a === engineRegistry(TEST_CATALOG), 'same catalog object: the same registry instance')
  const { enabledPluginIds } = await import('../../../src/lib/catalog/schema.ts')
  const ids = enabledPluginIds({ entries: { 'video': { enabled: false }, 'image-edit': { enabled: true } } })
  assert(ids.includes('image-edit') && !ids.includes('video') && ids.includes('model-library'), `enabled ones and required ones: ${ids.join()}`)
  const other = { ...TEST_CATALOG, enabledPlugins: ids }
  assert(engineRegistry(other) !== a, 'another catalog object gets its own registry')
})

test('the catalog declares image engines and the H3 video engine (LLMs are providers, not engines), and plugin engines contribute only when enabled', () => {
  const registry = engineRegistry(TEST_CATALOG)
  assert(registry.all.every((engine) => engine.runtime === 'comfyui-image' || engine.id === 'minimax-h3' || engine.id === 'minimax-music3'))
  const withPlugin = createEngineRegistry({ core: TEST_CATALOG.engines, plugins: [{ plugin: 'video', engines: [] }] })
  assert(withPlugin.all.length === registry.all.length, 'a plugin with no declared engines contributes nothing')
})

test('the video engine reads its roles, and its workflow cannot be shared', () => {
  const registry = engineRegistry(TEST_CATALOG)
  const h3 = registry.videoDeclaration('minimax-h3')
  assert(registry.video.length === 1 && h3.workflows.generate === 'minimax-h3-ref2va' && h3.supportStage === 'minimax-h3' && h3.modelStage === 'minimax-h3-model')
  assert(h3.model.folder === 'diffusion_models' && h3.lora.folder === 'loras' && registry.role('minimax-h3', 'audio-vae') && registry.role('minimax-h3', 'text-encoder'))
  assert(!registry.image.some((engine) => engine.id === 'minimax-h3'))
  assert(registry.imageEngine('krea2').workflows.keyframe === 'krea2-keyframe' && registry.forWorkflow('krea2-keyframe')?.id === 'krea2')
  rejects(() => registry.videoDeclaration('krea2'), 'Unknown video engine')
  const declared = TEST_CATALOG.engines.find((engine): engine is Extract<EngineDeclaration, { runtime: 'comfyui-video' }> => engine.id === 'minimax-h3' && engine.runtime === 'comfyui-video')!
  rejects(() => createEngineRegistry({ core: [declared, { ...declared, id: 'other-h3' }], plugins: [] }), 'Duplicate workflow id')
  rejects(() => createEngineRegistry({ core: [{ ...declared, workflows: { generate: 'minimax-h3-ref2va' } }], plugins: [] }), 'modes need a frames workflow')
})

test('the video engine\'s modes: quality first (the default) on the FL2VA and Ref2VA models, fast on FastH3 with VSA, turbo and turbo-4 with the lightx2v LoRAs', async () => {
  const h3 = engineRegistry(TEST_CATALOG).videoDeclaration('minimax-h3')
  assert(h3.workflows.frames === 'minimax-h3-fl2va' && h3.modes?.map((mode) => mode.id).join() === 'quality,quality-fp8,fast,turbo,turbo-nsfw,turbo-4', h3.modes?.map((mode) => mode.id).join())
  const mode = (id: string) => h3.modes!.find((one) => one.id === id)!
  const [quality, fast, turbo, turbo4] = [mode('quality'), mode('fast'), mode('turbo'), mode('turbo-4')]
  // the turbo modes sample with res_multistep (plain Euler at 4 and 8 steps thins the sound); Turbo NSFW runs the turbo at 0.55 over 12 steps
  assert([turbo, turbo4, mode('turbo-nsfw')].every((one) => one.frames.sampler === 'res_multistep' && one.references.sampler === 'res_multistep'))
  assert(mode('turbo-nsfw').frames.lora?.strength === 0.55 && mode('turbo-nsfw').frames.steps.final === 12 && mode('quality-fp8').frames.model.includes('fp8'))
  assert(quality!.frames.stage === 'minimax-h3-fl2va-model' && quality!.references.stage === 'minimax-h3-model' && !quality!.frames.lora && quality!.frames.steps.draft === 20)
  assert(h3.modes!.every((mode) => mode.frames.attention === 'kitchen' && mode.references.attention === 'kitchen'))
  assert(fast!.frames.sparse?.method === 'vsa' && fast!.frames.shift?.video === 10 && fast!.references.lora?.stage === 'minimax-h3-turbo')
  assert(turbo!.frames.lora?.stage === 'minimax-h3-fl2va-turbo-8-768' && turbo!.frames.shift?.video === 6 && turbo!.frames.steps.final === 8)
  assert(turbo4!.frames.lora?.stage === 'minimax-h3-turbo-768' && turbo4!.references.lora?.stage === 'minimax-h3-turbo-768' && turbo4!.frames.steps.final === 4 && turbo4!.references.steps.final === 4)
  // every file a mode names is pinned in the stack's manifest, in the stage it names
  const manifest = JSON.parse(await readFile(new URL('../../../../../infrastructure/configuration/models/comfyui.json', import.meta.url), 'utf8')) as { stages: Record<string, { as: string }[]> }
  const holds = (stage: string, name: string) => (manifest.stages[stage] ?? []).some((item) => item.as.split('/').pop() === name)
  for (const mode of h3.modes!) for (const setup of [mode.frames, mode.references]) {
    assert(holds(setup.stage, setup.model), `${mode.id}: ${setup.model} is not in stage ${setup.stage}`)
    if (setup.lora) assert(holds(setup.lora.stage, setup.lora.name), `${mode.id}: ${setup.lora.name} is not in stage ${setup.lora.stage}`)
  }
})

test('the music engine is an audio engine with its roles read out; audioDeclaration throws for an unknown id; its roles are in modelRules', () => {
  const registry = engineRegistry(TEST_CATALOG)
  const music = registry.audioDeclaration('minimax-music3')
  assert(registry.audio.map((engine) => engine.id).join() === 'minimax-music3' && registry.get('minimax-music3')?.runtime === 'comfyui-audio')
  assert(registry.all.some((engine) => engine.id === 'minimax-music3'))
  assert(music.model.kind === 'diffusion-model' && music.model.folder === 'diffusion_models' && music.model.label === 'Diffusion model' && music.model.required === false)
  assert(music.supportStage === 'minimax-music3' && music.modelStage === 'minimax-music3-model')
  assert(music.workflows.generate === 'minimax-music3' && music.sampling.steps === 30 && music.sampling.cfg === 1.7 && music.sampling.topK === 50)
  assert(music.seconds.min === 10 && music.seconds.max === 300 && music.seconds.default === 120)
  rejects(() => registry.audioDeclaration('minimax-h3'), 'Unknown audio engine "minimax-h3".')
  rejects(() => registry.audioDeclaration('nope'), 'Unknown audio engine "nope".')
  const rules = registry.modelRules().map((rule) => JSON.stringify(rule))
  assert(rules.some((rule) => rule.includes('"minimax-music3-text"') && rule.includes('text-encoder')), 'Weightroom opens the Music 3 text encoder')
  assert(rules.some((rule) => rule.includes('"within":"minimax-music3"') && rule.includes('diffusion-model')), 'and its checkpoints')
  assert(rules.some((rule) => rule.includes('"is":"minimax-music3"') && rule.includes('"vae"')), 'and its audio VAE')
  // an audio workflow belongs to no image engine
  assert(registry.forWorkflow('minimax-music3') === null)
})

test('an audio engine needs a model role and a workflow of its own; the H3 engine declares the conversion its checkpoints run by', () => {
  const music = TEST_CATALOG.engines.find((engine): engine is Extract<EngineDeclaration, { runtime: 'comfyui-audio' }> => engine.id === 'minimax-music3' && engine.runtime === 'comfyui-audio')!
  rejects(() => createEngineRegistry({ core: [{ ...music, roles: music.roles.filter((role) => role.role !== 'model') }], plugins: [] }), "audio engines need a 'model' role")
  rejects(() => createEngineRegistry({ core: [music, { ...music, id: 'other-music' }], plugins: [] }), 'Duplicate workflow id "minimax-music3"')
  const h3 = engineRegistry(TEST_CATALOG).videoDeclaration('minimax-h3')
  assert(h3.performance?.convert === 'int8-convrot', JSON.stringify(h3.performance))
})

const visionDeclaration: Extract<EngineDeclaration, { runtime: 'vision' }> = {
  id: 'yolo26-dwpose', label: 'YOLO26 + DWPose', short: 'YOLO26', runtime: 'vision', service: 'vision', stage: 'vision',
  pipeline: {
    id: 'yolo26-dwpose', label: 'YOLO26 + DWPose',
    analyzers: [
      { id: 'objects', kind: 'yolo-seg', weights: 'vision/yolo26x-seg.pt', imgsz: 1024, conf: 0.25 },
      { id: 'people', kind: 'yolo-pose', weights: 'vision/yolo26x-pose.pt', imgsz: 1024, conf: 0.25 },
      { id: 'wholebody', kind: 'dwpose', weights: 'vision/dw-ll_ucoco_384.onnx', on: 'people', conf: 0.3 },
    ],
  },
}

test('a vision engine is its own runtime: apart from the image, video and audio lists, active = the first core one', () => {
  const registry = engineRegistry(TEST_CATALOG)
  const active = activeVisionEngine(registry)
  assert(active?.id === 'yolo26-dwpose' && active.service === 'vision' && active.stage === 'vision' && active.origin === 'core', JSON.stringify(active))
  assert(registry.vision.length === 1 && !registry.all.some((engine) => engine.id === 'yolo26-dwpose') && registry.get('yolo26-dwpose') === null)
  assert(registry.modelRules().length > 0, 'vision engines add no Weightroom rules and break none')
  assert(activeVisionEngine(createEngineRegistry({ core: [qwenDeclaration], plugins: [] })) === null)
  const plugin = createEngineRegistry({ core: [{ ...visionDeclaration, id: 'zz' }], plugins: [{ plugin: 'p', engines: [{ ...visionDeclaration, id: 'aa' }] }] })
  assert(activeVisionEngine(plugin)?.id === 'zz', 'a core engine wins over a plugin\'s')
  rejects(() => createEngineRegistry({ core: [visionDeclaration, visionDeclaration], plugins: [] }), 'Duplicate engine id "yolo26-dwpose"')
})

test('a vision pipeline is checked: unique analyzers, dwpose on an earlier yolo-pose, sizes, confidences and weights paths', () => {
  const [objects, people, wholebody] = visionDeclaration.pipeline.analyzers as [Extract<typeof visionDeclaration.pipeline.analyzers[number], { imgsz: number }>, Extract<typeof visionDeclaration.pipeline.analyzers[number], { imgsz: number }>, Extract<typeof visionDeclaration.pipeline.analyzers[number], { on: string }>]
  const make = (analyzers: unknown[]) => () => createEngineRegistry({ core: [{ ...visionDeclaration, pipeline: { ...visionDeclaration.pipeline, analyzers } } as EngineDeclaration], plugins: [] })
  make([objects, people, wholebody])()
  rejects(make([objects, { ...people, id: 'objects' }]), 'analyzer ids must be unique')
  rejects(make([wholebody, people]), 'must read an earlier yolo-pose analyzer')
  rejects(make([objects, { ...wholebody, on: 'objects' }]), 'must read an earlier yolo-pose analyzer')
  const bad = (change: object) => v.safeParse(engineDeclarationSchema, { ...visionDeclaration, pipeline: { ...visionDeclaration.pipeline, analyzers: [{ ...objects, ...change }] } }).success
  assert(bad({}), 'the shipped shape is valid')
  assert(!bad({ imgsz: 1000 }) && !bad({ imgsz: 288 }) && !bad({ imgsz: 2080 }) && bad({ imgsz: 320 }) && bad({ imgsz: 2048 }), 'a multiple of 32 within 320-2048')
  assert(!bad({ conf: 1.5 }) && !bad({ conf: -0.1 }) && bad({ conf: 0 }) && bad({ conf: 1 }), 'confidence 0-1')
  assert(!bad({ kind: 'segment' }) && bad({ kind: 'yolo-detect' }), 'the analyzer kinds')
  assert(!bad({ weights: '../vision/x.pt' }) && !bad({ weights: 'vision/../x.pt' }) && !bad({ weights: '/etc/x.pt' }) && bad({ weights: 'vision/x.pt' }), 'a relative weights path without ..')
})

const NEW_IMAGE_ENGINES = ['flux3-klein', 'moss-image', 'anima', 'z-image', 'ponyv7', 'chroma', 'hidream-o1', 'ideogram4', 'minimax-h3-image']

test('each new image engine validates, its workflows are files, and the files they default to are pinned in the stages the engine names', async () => {
  const { join } = await import('node:path')
  const { loadWorkflow } = await import('../../../src/server/comfy/workflows.ts')
  const { findRepositoryPath } = await import('../../../src/server/workspace-root.ts')
  const directory = findRepositoryPath(join('infrastructure', 'configuration', 'workflows', 'comfyui'))!
  const manifest = JSON.parse(await readFile(new URL('../../../../../infrastructure/configuration/models/comfyui.json', import.meta.url), 'utf8')) as { stages: Record<string, { as: string }[]> }
  const holds = (stage: string | undefined, path: string) => (manifest.stages[stage ?? ''] ?? []).some((item) => item.as === path)
  const registry = engineRegistry(TEST_CATALOG)
  for (const id of NEW_IMAGE_ENGINES) {
    const declaration = TEST_CATALOG.engines.find((engine) => engine.id === id)!
    assert(v.safeParse(engineDeclarationSchema, declaration).success, `${id} validates`)
    checkEngineDeclaration(declaration as never)
    const own = declaration as unknown as { support?: string; workflows: { generate: string; edit?: string }; control?: { workflow: string; stage: string; model: string } }
    const names = [own.workflows.generate, ...(own.workflows.edit ? [own.workflows.edit] : []), ...(own.control ? [own.control.workflow] : [])]
    const definitions = await Promise.all(names.map((name) => loadWorkflow(name, directory)))
    const defaultOf = (index: number, parameter: string) => String(definitions[index]?.parameters[parameter]?.default)
    const model = registry.role(id, 'model')!
    assert(holds(model.standardStage, `${model.folder}/${defaultOf(0, 'model')}`), `${id}: ${defaultOf(0, 'model')} is pinned in ${model.standardStage}`)
    // a checkpoint (HiDream-O1) carries its own encoder and VAE, so only an engine with a support stage names them
    if (own.support) assert(holds(own.support, `vae/${defaultOf(0, 'vae')}`) && holds(own.support, `text_encoders/${defaultOf(0, 'text_encoder')}`), `${id}: its VAE and text encoder are pinned in ${own.support}`)
    const uncond = registry.role(id, 'uncond')
    if (uncond) assert(holds(uncond.standardStage, `${uncond.folder}/${defaultOf(0, 'uncond')}`), `${id}: its unconditional twin is pinned in ${uncond.standardStage}`)
    if (own.control) assert(holds(own.control.stage, `model_patches/${own.control.model}`) && defaultOf(definitions.length - 1, 'control_model') === own.control.model, `${id}: its control model is pinned in ${own.control.stage}`)
  }
})

test('an edit workflow goes with edits: an engine with no edits names none, and one with instruction or img2img edits must name one', () => {
  const noEdits = { ...sdxlDeclaration, id: 'no-edits', workflows: { generate: 'no-edits-generate' }, editing: { mode: 'none' } } as EngineDeclaration
  createEngineRegistry({ core: [noEdits], plugins: [] })
  rejects(() => createEngineRegistry({ core: [{ ...noEdits, workflows: { generate: 'no-edits-generate', edit: 'no-edits-edit' } } as EngineDeclaration], plugins: [] }), 'edit workflow')
  rejects(() => createEngineRegistry({ core: [{ ...sdxlDeclaration, id: 'no-edit-workflow', workflows: { generate: 'no-edit-workflow-generate' } } as EngineDeclaration], plugins: [] }), 'edit workflow')
})
