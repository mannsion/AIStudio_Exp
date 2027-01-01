import { test } from 'bun:test'
import { engineRegistry } from '../../src/lib/engines/index.ts'
import { compileSpec } from '../../src/lib/h3/compile.ts'
import type { H3Blocking, H3Sampling, H3Spec } from '../../src/lib/h3/types.ts'
import type { H3Words } from '../../src/lib/video/types.ts'
import { loadWorkflow, resolveGraph, resolveParameters, type WorkflowValue } from '../../src/server/comfy/workflows.ts'
import { TEST_CATALOG } from '../support/settings.ts'

/** A depth video of the staged set follows the layout's depth control in place of the repeated plate: what the compile sends and how both workflows wire it. */

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const file = (name: string) => ({ name, bytes: new Uint8Array([1, 2, 3]) })
const base = { prompt: 'words', seed: 7, width: 832, height: 480, length: 124 }

/** The compiled workflow of a parameter set, the way the runner submits it (media as the names ComfyUI knows them by); every link must land on a node. */
async function graphOf(workflow: string, params: Record<string, WorkflowValue | undefined>) {
  const definition = await loadWorkflow(workflow)
  const values = resolveParameters(definition, { ...base, ...params })
  const submitted = Object.fromEntries(Object.entries(values).map(([name, value]) => [name, value && typeof value === 'object' && 'bytes' in value ? `aistudio/${name} [temp]` : value]))
  const graph = resolveGraph(definition, submitted as Record<string, string | number | boolean | null>)
  for (const [id, node] of Object.entries(graph)) {
    for (const [input, value] of Object.entries(node.inputs)) {
      if (Array.isArray(value) && typeof value[0] === 'string') assert(value[0] in graph, `${workflow} node ${id} input ${input} links to the missing node ${value[0]}`)
    }
  }
  return graph
}

const classes = (graph: Record<string, { class_type: string }>) => Object.values(graph).map((node) => node.class_type)
const link = (value: unknown) => JSON.stringify(value)
const CONTROLS = { control_patch: 'patch.safetensors', control_layout_track: '{"frames":124,"entities":[]}' }

test('both H3 workflows declare control_depth_video as a video and keep its nodes behind that parameter', async () => {
  for (const name of ['minimax-h3-fl2va', 'minimax-h3-ref2va']) {
    const definition = await loadWorkflow(name)
    assert(definition.parameters.control_depth_video?.type === 'video', `${name} declares control_depth_video as a video`)
    for (const id of ['dv1', 'dv2', 'dv3', 'cdv']) assert(definition.graph[id]?._when === 'control_depth_video', `${name} node ${id} is optional on the depth video`)
    assert(definition.graph.cdv._otherwise?.join() === 'model', `${name} passes the model through when there is no depth video`)
    assert(definition.description?.includes('control_depth_video'), `${name} says what the depth video is`)
  }
})

test('FL2VA: a depth video is read, scaled to the canvas and applied after the layout in place of the plate', async () => {
  const graph = await graphOf('minimax-h3-fl2va', { ...CONTROLS, control_video: file('clip'), width: 1344, height: 768, control_depth_video: file('depth'), control_depth_strength: 0.5, sparse_tau: 1.3 })
  assert(graph.dv1.class_type === 'LoadVideo' && graph.dv1.inputs.file === 'aistudio/control_depth_video [temp]', JSON.stringify(graph.dv1))
  assert(graph.dv2.class_type === 'GetVideoComponents' && link(graph.dv2.inputs.video) === '["dv1",0]')
  assert(graph.dv3.class_type === 'ImageScale' && link(graph.dv3.inputs.image) === '["dv2",0]' && graph.dv3.inputs.upscale_method === 'lanczos' && graph.dv3.inputs.crop === 'center', 'the frames are scaled with lanczos, cropped from the middle')
  assert(graph.dv3.inputs.width === 1344 && graph.dv3.inputs.height === 768, 'the frames take the canvas of the latent')
  assert(graph.cdv.class_type === 'MiniMaxH3FunControlNetApply' && link(graph.cdv.inputs.control_video) === '["dv3",0]' && link(graph.cdv.inputs.model_patch) === '["cp",0]', JSON.stringify(graph.cdv))
  assert(link(graph.cdv.inputs.model) === '["cl",0]', 'with no plate the depth video follows the layout control')
  assert(graph.cdv.inputs.strength === 0.5 && graph.cdv.inputs.start_percent === 0 && graph.cdv.inputs.end_percent === 0.7, 'the depth strength is shared; start and end keep their defaults')
  assert(!graph.dp && !graph.dd && !graph.dr && !graph.cd && !classes(graph).includes('RepeatImageBatch') && !classes(graph).includes('DepthAnythingV2Preprocessor'), 'no plate nodes are left behind')
  assert(link(graph['2t'].inputs.model) === '["cdv",0]', 'the sparse nodes run on the depth video control')
})

test('FL2VA: the plate alone is as it was, and with both the depth video follows the plate', async () => {
  const plate = await graphOf('minimax-h3-fl2va', { ...CONTROLS, control_video: file('clip'), control_depth_plate: file('plate'), sparse_tau: 1.3 })
  assert(link(plate.cd.inputs.model) === '["cl",0]' && link(plate.cd.inputs.control_video) === '["dr",0]' && link(plate['2t'].inputs.model) === '["cd",0]', 'the plate is applied where it always was')
  assert(!plate.cdv && !plate.dv1 && !plate.dv2 && !plate.dv3, 'no depth video nodes without a depth video')
  const both = await graphOf('minimax-h3-fl2va', { ...CONTROLS, control_video: file('clip'), control_depth_plate: file('plate'), control_depth_video: file('depth'), sparse_tau: 1.3 })
  assert(link(both.cd.inputs.model) === '["cl",0]' && link(both.cdv.inputs.model) === '["cd",0]' && link(both.cdv.inputs.control_video) === '["dv3",0]' && link(both.cd.inputs.control_video) === '["dr",0]', 'layout, then the plate, then the video')
  assert(link(both['2t'].inputs.model) === '["cdv",0]')
})

test('FL2VA: with neither depth input the sparse nodes still run on the layout control', async () => {
  const graph = await graphOf('minimax-h3-fl2va', { ...CONTROLS, control_video: file('clip'), sparse_tau: 1.3 })
  assert(!graph.cd && !graph.cdv && !graph.dv1 && !graph.dv3, 'neither depth control is in the graph')
  assert(link(graph['2t'].inputs.model) === '["cl",0]', 'the graph is the one the layout alone made')
  const vsa = await graphOf('minimax-h3-fl2va', { ...CONTROLS, control_video: file('clip'), sparse_vsa: 10, control_depth_video: file('depth') })
  assert(link(vsa['2v'].inputs.model) === '["cdv",0]', 'FastH3\'s sparse node reads the depth video control')
})

test('Ref2VA: a depth video is applied after the layout, and without one the graph is the layout alone', async () => {
  const video = await graphOf('minimax-h3-ref2va', { ...CONTROLS, control_depth_video: file('depth'), width: 1344, height: 768 })
  assert(video.dv3.class_type === 'ImageScale' && video.dv3.inputs.width === 1344 && video.dv3.inputs.height === 768 && link(video.dv3.inputs.image) === '["dv2",0]')
  assert(link(video.cdv.inputs.model) === '["cl",0]' && link(video.cdv.inputs.control_video) === '["dv3",0]' && !video.cd && !video.dr, JSON.stringify(video.cdv))
  assert(link(video['2a'].inputs.model) === '["cdv",0]', 'attention follows the depth video control')
  const sla = await graphOf('minimax-h3-ref2va', { ...CONTROLS, control_depth_video: file('depth'), sparse_sla: 10 })
  assert(link(sla['2l'].inputs.model) === '["cdv",0]', 'the sparse node reads the depth video control')
  const layoutOnly = await graphOf('minimax-h3-ref2va', CONTROLS)
  assert(!layoutOnly.cdv && !layoutOnly.dv1 && link(layoutOnly['2a'].inputs.model) === '["cl",0]', 'without a depth video the layout is the last control')
  const plate = await graphOf('minimax-h3-ref2va', { ...CONTROLS, control_depth_plate: file('plate') })
  assert(link(plate['2a'].inputs.model) === '["cd",0]' && !plate.cdv, 'the plate alone is as it was')
})

// ---- the compile ------------------------------------------------------------------------------

const engine = engineRegistry(TEST_CATALOG).videoDeclaration('minimax-h3')
const sampling: H3Sampling = {
  model: 'minimax_h3_fl2va_int8_convrot.safetensors', stage: null, loras: [], steps: 20, sampler: 'res_multistep', scheduler: 'simple', shift: null,
  attention: 'pytorch', sparse: null, refDetail: 'match', files: { textEncoder: null, vae: null, audioVae: null }, crf: null,
}
const words: H3Words = {
  style: 'Cinematic.', shots: [{ id: 'shot-1', at: 0, text: 'A man walks through a hall.' }], speakers: [], lines: [],
  soundscape: 'Footsteps echo.', music: '', summary: '', embeddings: [], raw: null,
}
const blocking: H3Blocking = {
  camera: { angle: 'plate', height: 'eye', move: null },
  entities: [{ name: 'Kai', kind: 'character', start: { x: 0.2, y: 0.3, w: 0.2, h: 0.6 }, end: null, facing: 'front', inside: null, worn: null }],
}
const depth = { strength: 0.4, start: 0.1, end: 0.6 }
const spec = (layoutDepth: typeof depth | null): H3Spec => ({
  task: 'frames', frames: 124, width: 1344, height: 768, first: null, last: null, pins: [], audioPins: [], pictures: [], videos: [], audios: [], continueFrom: null,
  control: null, blocking, layout: { strength: 0.9, start: 0, end: 0.7, depth: layoutDepth }, words, sampling, seed: 7,
})
const TRACK = '{"frames":124,"entities":[]}'
const compiled = (layoutDepth: typeof depth | null, layout?: { track: string; depthPlate?: string | null; depthVideo?: string | null }) =>
  compileSpec(spec(layoutDepth), { engine, media: () => null, ...layout ? { layout } : {} })

test('compile: a depth video is sent as control_depth_video, not the plate, with the depth control\'s strength, start and end', () => {
  const result = compiled(depth, { track: TRACK, depthVideo: 'depth-video' })
  assert(result.workflow === 'minimax-h3-fl2va')
  assert(result.files.control_depth_video === 'depth-video' && result.files.control_depth_plate === undefined, JSON.stringify(result.files))
  assert(result.params.control_depth_strength === 0.4 && result.params.control_depth_start === 0.1 && result.params.control_depth_end === 0.6, JSON.stringify(result.params))
  assert(result.params.control_resolution === 768 && result.params.control_layout_track === TRACK && typeof result.params.control_patch === 'string', 'the layout and the patch go with it')
})

test('compile: given both, the depth video wins and the plate is not sent', () => {
  const result = compiled(depth, { track: TRACK, depthPlate: 'plate', depthVideo: 'depth-video' })
  assert(result.files.control_depth_video === 'depth-video' && result.files.control_depth_plate === undefined, JSON.stringify(result.files))
})

test('compile: the plate alone is sent as it was', () => {
  const result = compiled(depth, { track: TRACK, depthPlate: 'plate' })
  assert(result.files.control_depth_plate === 'plate' && result.files.control_depth_video === undefined, JSON.stringify(result.files))
  assert(result.params.control_depth_strength === 0.4 && result.params.control_depth_start === 0.1 && result.params.control_depth_end === 0.6 && result.params.control_resolution === 768)
})

test('compile: with no depth control in the spec, or no layout from the caller, no depth input is sent', () => {
  const none = compiled(null, { track: TRACK, depthPlate: 'plate', depthVideo: 'depth-video' })
  assert(none.files.control_depth_video === undefined && none.files.control_depth_plate === undefined && none.params.control_depth_strength === undefined && none.params.control_layout_track === TRACK, JSON.stringify(none.files))
  const without = compiled(depth)
  assert(without.files.control_depth_video === undefined && without.files.control_depth_plate === undefined && without.params.control_layout_track === undefined && without.params.control_patch === undefined)
  const nothing = compiled(depth, { track: TRACK })
  assert(nothing.files.control_depth_video === undefined && nothing.files.control_depth_plate === undefined && nothing.params.control_depth_strength === undefined, 'a layout with neither a plate nor a video has no depth control')
})

test('compile: the compiled depth video resolves against the workflow it names', async () => {
  const result = compiled(depth, { track: TRACK, depthVideo: 'depth-video' })
  const files = Object.fromEntries(Object.entries(result.files).map(([parameter, key]) => [parameter, file(key)]))
  const graph = await graphOf(result.workflow, { ...result.params as Record<string, WorkflowValue>, ...files })
  assert(graph.dv1.inputs.file === 'aistudio/control_depth_video [temp]' && graph.dv3.inputs.width === 1344 && graph.dv3.inputs.height === 768, JSON.stringify(graph.dv3))
  assert(link(graph.cdv.inputs.model) === '["cl",0]' && graph.cdv.inputs.strength === 0.4 && graph.cdv.inputs.start_percent === 0.1 && graph.cdv.inputs.end_percent === 0.6, JSON.stringify(graph.cdv))
  assert(!graph.dp && !graph.cd, 'the plate is not in the graph')
})
