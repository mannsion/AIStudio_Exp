import { test } from 'bun:test'
import * as v from 'valibot'
import { TEST_CATALOG } from '../support/settings.ts'
import { engineRegistry } from '../../src/lib/engines/index.ts'
import { engineDeclarationSchema } from '../../src/lib/engines/schema.ts'
import { planEdit, planGeneration } from '../../src/lib/image-inference/plan.ts'
import type { ImageControl } from '../../src/lib/image-inference/control.ts'
import { controlArgumentSchema, controlFromArgument, imageControlSchema } from '../../src/lib/image-inference/control-schema.ts'
import { controlNotes, withoutControlNotes } from '../../src/lib/image-inference/control-plan.ts'
import { controlFromDraft, EMPTY_CONTROL_DRAFT } from '../../src/lib/image-inference/control-draft.ts'
import { ensureEngineSupport, type SupportDeps } from '../../src/server/image-runs/support.ts'
import { defaultInference, preset, engineText } from '../support/agent-docs.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function throws(operation: () => unknown, match: string) {
  try { operation() } catch (error) {
    assert(error instanceof Error && error.message.includes(match), String(error))
    return
  }
  throw new Error('Expected operation to throw')
}

const registry = engineRegistry(TEST_CATALOG)
const generation = { prompt: 'A lighthouse.', width: 832, height: 1216, steps: 28, seed: 5 }
const picture = (type: ImageControl['type'], preprocess = true): ImageControl => ({ type, source: { kind: 'image', preprocess }, strength: 1, start: 0, end: 1 })
const pose = { canvas_width: 512, canvas_height: 512, people: [{ pose_keypoints_2d: [0, 0, 1] }] }

test('the shipped engines declare ControlNet, and the registry knows their control workflows', () => {
  for (const id of ['qwen-image', 'flux1-dev', 'sdxl', 'krea2']) assert(registry.imageEngine(id).control, `${id} declares control`)
  assert(registry.forWorkflow('sdxl-control')?.id === 'sdxl' && registry.forWorkflow('qwen-image-edit-control')?.id === 'qwen-image')
  assert(registry.isControlWorkflow('krea2-control') && !registry.isControlWorkflow('krea2-generate'))
  assert(!registry.imageEngine('sdxl').control?.editWorkflow, 'only Qwen-Image edits take control')
})

test('an engine declaration validates its control block and refuses unknown fields or types', () => {
  const declaration = JSON.parse(JSON.stringify(registry.imageEngine('sdxl')))
  for (const key of ['model', 'lora', 'vae', 'supportStage', 'origin']) delete declaration[key]
  assert(v.safeParse(engineDeclarationSchema, declaration).success, 'the shipped shape is valid')
  assert(!v.safeParse(engineDeclarationSchema, { ...declaration, control: { ...declaration.control, types: ['nope'] } }).success)
  assert(!v.safeParse(engineDeclarationSchema, { ...declaration, control: { ...declaration.control, extra: 1 } }).success)
})

test('a generation with control runs the control workflow with the mapped parameters', () => {
  const run = planGeneration(defaultInference(), { ...generation, control: { ...picture('pose'), strength: 0.8, start: 0.1, end: 0.9 } })
  const engine = registry.imageEngine('qwen-image')
  assert(run.workflow === 'qwen-image-control', run.workflow)
  assert(run.parameters.pre_pose === true && run.parameters.control_strength === 0.8 && run.parameters.control_start === 0.1 && run.parameters.control_end === 0.9, JSON.stringify(run.parameters))
  assert(run.parameters.control_model === engine.control!.model && !('control_type' in run.parameters) && !('pose_json' in run.parameters))
  assert(planGeneration(defaultInference(), generation).workflow === 'qwen-image-generate', 'without control nothing changes')
  assert(!Object.keys(planGeneration(defaultInference(), generation).parameters).some((name) => name.startsWith('control') || name.startsWith('pre_')))
})

test('a pose source sends its JSON; union engines also send the control type', () => {
  const sdxl = registry.imageEngine('sdxl')
  const active = { ...defaultInference(), engine: 'sdxl', definition: sdxl, preset: preset('sdxl', 'illustrious'), sampling: { ...preset('sdxl', 'illustrious').sampling }, text: engineText('sdxl'), model: { name: 'sdxl/m.safetensors', title: 'M', family: 'illustrious' }, sigmaWorkflows: [] }
  const run = planGeneration(active as never, { ...generation, control: { type: 'pose', source: { kind: 'pose', pose }, strength: 1, start: 0, end: 1 } })
  assert(run.workflow === 'sdxl-control' && run.parameters.control_type === 'openpose' && run.parameters.pose_json === JSON.stringify(pose), JSON.stringify(run.parameters))
  assert(!Object.keys(run.parameters).some((name) => name.startsWith('pre_')), 'a drawn pose is not preprocessed')
})

test('control is refused when the engine has none, does not support the type, or the request contradicts itself', () => {
  const bare = defaultInference()
  const noControl = { ...bare, definition: { ...bare.definition, control: undefined } }
  throws(() => planGeneration(noControl, { ...generation, control: picture('pose') }), 'has no ControlNet')
  throws(() => planGeneration(defaultInference(), { ...generation, control: picture('scribble', false) }), 'does not support scribble')
  throws(() => planGeneration(defaultInference(), { ...generation, control: picture('hed') }), 'does not support hed')
  throws(() => planGeneration(defaultInference(), { ...generation, control: { ...picture('depth'), strength: 3 } }), 'strength')
  throws(() => planGeneration(defaultInference(), { ...generation, control: { ...picture('depth'), start: 0.6, end: 0.4 } }), 'start')
  throws(() => planGeneration(defaultInference(), { ...generation, control: { type: 'depth', source: { kind: 'pose', pose }, strength: 1, start: 0, end: 1 } }), 'pose control type')
})

test('an edit with control runs the edit control workflow; keep_frame and engines without one refuse', () => {
  const run = planEdit(defaultInference(), { mode: 'instruction', instruction: 'Turn the jacket red.', keepFrame: false, seed: 1, control: picture('depth') })
  assert(run.workflow === 'qwen-image-edit-control' && run.parameters.pre_depth === true, JSON.stringify(run))
  assert(planEdit(defaultInference(), { mode: 'instruction', instruction: 'Turn.', keepFrame: false, seed: 1 }).workflow === 'qwen-image-edit', 'no control: as before')
  throws(() => planEdit(defaultInference(), { mode: 'instruction', instruction: 'Fix.', keepFrame: true, seed: 1, control: picture('pose') }), 'keep_frame')
  const sdxl = { ...defaultInference(), edit: { ...defaultInference().edit, definition: registry.imageEngine('sdxl') } }
  throws(() => planEdit(sdxl as never, { mode: 'img2img', prompt: 'x', denoise: 0.5, seed: 1, control: picture('pose') }), 'edits')
})

test('the control note is recorded with a run but never sent to the workflow', () => {
  const parameters = { control_source: 'img-1', control_strength: 1 }
  assert(controlNotes(parameters).control_source === 'img-1' && !('control_strength' in controlNotes(parameters)))
  assert(!('control_source' in withoutControlNotes(parameters)) && withoutControlNotes(parameters).control_strength === 1)
})

test('the agents\' control argument is a picture or a pose, never both or neither', () => {
  const schema = controlArgumentSchema(v.string())
  const parsed = v.parse(schema, { type: 'pose', picture: 'img-2' })
  assert(parsed.preprocess === true && parsed.strength === 1 && parsed.start === 0 && parsed.end === 1)
  const made = controlFromArgument(parsed)
  assert(made.picture === 'img-2' && made.control.source.kind === 'image' && v.safeParse(imageControlSchema, made.control).success)
  assert(controlFromArgument(v.parse(schema, { type: 'pose', pose })).control.source.kind === 'pose')
  throws(() => controlFromArgument(v.parse(schema, { type: 'pose', picture: 'a', pose })), 'not both')
  throws(() => controlFromArgument(v.parse(schema, { type: 'depth' })), 'needs a picture')
  assert(!v.safeParse(schema, { type: 'depth', picture: 'a', strength: 5 }).success && !v.safeParse(schema, { type: 'mystery', picture: 'a' }).success)
})

test('the Control form makes a request only when it is on and complete', () => {
  assert(controlFromDraft(EMPTY_CONTROL_DRAFT) === null, 'off by default')
  const ready = { ...EMPTY_CONTROL_DRAFT, on: true, type: 'depth' as const, pictureId: 'img-3' }
  const made = controlFromDraft(ready)
  assert(made && 'control' in made && made.pictureId === 'img-3' && made.control.source.kind === 'image' && made.control.source.preprocess)
  assert('problem' in controlFromDraft({ ...ready, pictureId: '' })!)
  assert('problem' in controlFromDraft({ ...ready, type: 'scribble' })!, 'scribble cannot be made from a picture')
  assert('control' in controlFromDraft({ ...ready, type: 'scribble', preprocess: false })!)
  assert('problem' in controlFromDraft({ ...ready, source: 'pose', type: 'pose', poseText: '{' })!)
  assert('control' in controlFromDraft({ ...ready, source: 'pose', type: 'pose', poseText: JSON.stringify(pose) })!)
})

test('a control run waits for the engine\'s control model, and for the preprocessors only when it preprocesses', async () => {
  const asked: string[] = []
  const deps: SupportDeps = { catalog: async () => TEST_CATALOG, stage: async (name) => { asked.push(name); return [] }, changed: async () => {} }
  const signal = new AbortController().signal
  await ensureEngineSupport({ workflow: 'qwen-image-control', parameters: { model: 'm.safetensors', pre_pose: true } }, signal, () => {}, deps)
  assert(asked.includes('qwen-image-control') && asked.includes('control'), asked.join())
  asked.length = 0
  await ensureEngineSupport({ workflow: 'qwen-image-control', parameters: { model: 'm.safetensors', pose_json: '{}' } }, signal, () => {}, deps)
  assert(asked.includes('qwen-image-control') && !asked.includes('control'), asked.join())
  asked.length = 0
  await ensureEngineSupport({ workflow: 'qwen-image-generate', parameters: { model: 'm.safetensors' } }, signal, () => {}, deps)
  assert(!asked.includes('qwen-image-control') && !asked.includes('control'), 'a run without control fetches no control files')
})

test('a second control maps to the _2 parameters; one control sends none; engines without a second input refuse it', () => {
  const second = { type: 'depth' as const, preprocess: true, strength: 0.8, start: 0, end: 0.5 }
  const two = planGeneration(defaultInference(), { ...generation, control: { ...picture('pose'), second } })
  assert(two.workflow === 'qwen-image-control' && two.parameters.pre_pose === true && two.parameters.control_strength === 1, JSON.stringify(two.parameters))
  assert(two.parameters.control_strength_2 === 0.8 && two.parameters.control_start_2 === 0 && two.parameters.control_end_2 === 0.5 && two.parameters.pre_depth_2 === true, JSON.stringify(two.parameters))
  const one = planGeneration(defaultInference(), { ...generation, control: picture('pose') })
  assert(!Object.keys(one.parameters).some((name) => name.endsWith('_2')), 'a single control sends no second parameters')
  const edit = planEdit(defaultInference(), { mode: 'instruction', instruction: 'Turn.', keepFrame: false, seed: 1, control: { ...picture('pose'), second: { ...second, preprocess: false } } })
  assert(edit.workflow === 'qwen-image-edit-control' && edit.parameters.control_end_2 === 0.5 && !('pre_depth_2' in edit.parameters), JSON.stringify(edit.parameters))
  throws(() => planGeneration(defaultInference(), { ...generation, control: { ...picture('pose'), second: { ...second, strength: 3 } } }), 'second control strength')
  const sdxl = registry.imageEngine('sdxl')
  const active = { ...defaultInference(), engine: 'sdxl', definition: sdxl, preset: preset('sdxl', 'illustrious'), sampling: { ...preset('sdxl', 'illustrious').sampling }, text: engineText('sdxl'), model: { name: 'sdxl/m.safetensors', title: 'M', family: 'illustrious' }, sigmaWorkflows: [] }
  throws(() => planGeneration(active as never, { ...generation, control: { ...picture('pose'), second } }), 'a second one is not supported')
})

test('Krea setup selects Adhit explicitly and preserves the existing pose route', () => {
  const engine = registry.imageEngine('krea2')
  const base = defaultInference()
  const active = { ...base, engine: 'krea2', definition: engine, params: {}, sigmaWorkflows: [] }
  const guide = { type: 'pose', source: { kind: 'pose', pose }, strength: 1, start: 0, end: 1 } as const
  assert(planGeneration(active as never, { ...generation, control: guide }).workflow === 'krea2-control')
  const configured = { ...active, params: { krea_pose_model: 'adhit', krea_pose_json: JSON.stringify(pose) } }
  const run = planGeneration(configured as never, { ...generation, steps: 8 })
  assert(run.workflow === 'krea2-pose' && run.parameters.pose_json === JSON.stringify(pose))
  const standardVae = { ...configured, vae: { name: 'qwen_image_vae.safetensors', title: null } }
  assert(planGeneration(standardVae as never, { ...generation, steps: 8 }).workflow === 'krea2-pose')
  throws(() => planGeneration({ ...standardVae, configVae: 'custom.safetensors' } as never, { ...generation, steps: 8 }), 'Clear these overrides: VAE')
  const agentPose = planGeneration(configured as never, { ...generation, steps: 8, control: guide })
  assert(agentPose.workflow === 'krea2-pose' && agentPose.parameters.pose_json === JSON.stringify(pose))
  assert(!('krea_pose_model' in run.parameters) && !('krea_pose_json' in run.parameters))
  throws(() => planGeneration(configured as never, generation), 'exactly 8 steps')
  throws(() => planGeneration({ ...configured, loraTree: [{ kind: 'base', name: 'style.safetensors', strength: 1 }] } as never, { ...generation, steps: 8 }), 'does not support style LoRAs')
  assert(registry.forWorkflow(run.workflow)?.id === 'krea2' && registry.isControlWorkflow(run.workflow))
  throws(() => planGeneration({ ...configured, params: { krea_pose_model: 'adhit', krea_pose_json: 'bad' } } as never, generation), 'valid Krea pose JSON')
})
