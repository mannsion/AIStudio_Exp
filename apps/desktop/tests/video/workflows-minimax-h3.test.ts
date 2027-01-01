import { test } from 'bun:test'
import { loadWorkflow, resolveGraph, resolveParameters, type WorkflowValue } from '../../src/server/comfy/workflows.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const file = (name: string) => ({ name, bytes: new Uint8Array([1, 2, 3]) })
const base = { prompt: 'words', seed: 7, width: 832, height: 480, length: 124 }

async function compile(workflow: string, params: Record<string, WorkflowValue | undefined>) {
  const definition = await loadWorkflow(workflow)
  const values = resolveParameters(definition, { ...base, ...params })
  // media parameters arrive as the names ComfyUI knows them by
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

test('H3 workflows: with none of the video options set, the graph is the one the Studio always had', async () => {
  const frames = await compile('minimax-h3-fl2va', { first: file('first'), last: file('last'), guide_1: file('g'), guide_1_frame: 12, loras: [{ name: 'a.safetensors', strength: 0.5 }], shift_video: 6, sparse_tau: 1.3 })
  // the same nodes (integer-like keys enumerate first in JavaScript, so compare them sorted)
  assert(Object.keys(frames).sort().join() === ['1', '2_0', '2s', '2t', '2a', '2f', '2h', '3', '4', '5', 'f1', 'f2', '8', 'g1', 'a1', '9', '10', '11', '12', '13', '14', '15', '17', '18'].sort().join(), Object.keys(frames).join())
  // the exact memory patches (KJNodes) sit after the attention backend; the guider and the scheduler sample the patched model
  assert(JSON.stringify(frames['2f'].inputs.model) === '["2a",0]' && JSON.stringify(frames['2h'].inputs.model) === '["2f",0]' && JSON.stringify(frames['10'].inputs.model) === '["2h",0]' && JSON.stringify(frames['12'].inputs.model) === '["2h",0]')
  assert(JSON.stringify(frames['10'].inputs.conditioning) === '["a1",0]' && JSON.stringify(frames['2s'].inputs.model) === '["2_0",0]')
  assert((frames['2t'].inputs as Record<string, unknown>).verbose === true, 'sparse_verbose defaults to true')
  assert((frames['2t'].inputs as Record<string, unknown>).end_percent === 1)
  const refs = await compile('minimax-h3-ref2va', { ref_1: file('r'), ref_2: file('r2') })
  assert(!classes(refs).some((name) => ['LoadVideo', 'LoadAudio', 'MiniMaxH3FunControlNetApply', 'ModelPatchLoader'].includes(name)))
  assert(JSON.stringify(refs['10'].inputs.conditioning) === '["8",0]' && JSON.stringify(refs['10'].inputs.model) === '["2h",0]' && refs['2h'].class_type === 'MiniMaxLowVRAMAttention' && refs['2f'].class_type === 'MiniMaxChunkFeedForward')
})

test('H3 workflows: up to eight guides chain in order, a continued clip and an audio guide follow them', async () => {
  const guides = Object.fromEntries([1, 2, 3, 4, 5, 6, 7, 8].flatMap((n) => [[`guide_${n}`, file(`g${n}`)], [`guide_${n}_frame`, n * 10]]))
  const graph = await compile('minimax-h3-fl2va', { ...guides, continue_clip: file('clip'), continue_audio: true, audio_guide: file('line'), audio_guide_frame: 30 })
  for (let n = 2; n <= 8; n++) assert(JSON.stringify(graph[`a${n}`].inputs.positive) === `["a${n - 1}",0]`, `a${n}`)
  assert(JSON.stringify(graph.ac.inputs.positive) === '["a8",0]' && JSON.stringify(graph.ac.inputs.audio) === '["cc3",0]' && graph.ac.inputs.frame_idx === 0)
  assert(JSON.stringify(graph.au.inputs.positive) === '["ac",0]' && graph.au.inputs.frame_idx === 30 && JSON.stringify(graph['10'].inputs.conditioning) === '["au",0]')
  const silent = await compile('minimax-h3-fl2va', { continue_clip: file('clip') })
  assert(!silent.cc3 && silent.ac.inputs.audio === undefined, 'a continued clip without continue_audio brings no sound')
  // Ref2VA continues a clip the same way, beside its reference video
  const refs = await compile('minimax-h3-ref2va', { ref_video_1: file('v1'), ref_video_audio_1: true, continue_clip: file('clip'), continue_audio: true })
  assert(JSON.stringify(refs.ac.inputs.positive) === '["8",0]' && JSON.stringify(refs.ac.inputs.image) === '["cc2",0]' && refs.ac.inputs.frame_idx === 0 && JSON.stringify(refs['10'].inputs.conditioning) === '["ac",0]', JSON.stringify(refs.ac))
})

test('Ref2VA: reference videos, their own sound and standalone audio fill the autogrow groups by slot', async () => {
  const graph = await compile('minimax-h3-ref2va', { ref_1: file('p'), ref_video_1: file('v1'), ref_video_audio_1: true, ref_video_2: file('v2'), ref_audio_1: file('a1'), ref_audio_3: file('a3') })
  const inputs = graph['8'].inputs
  assert(JSON.stringify(inputs['ref_videos.ref_video_0']) === '["rc1",0]' && JSON.stringify(inputs['ref_videos.ref_video_1']) === '["rc2",0]' && !('ref_videos.ref_video_2' in inputs))
  assert(JSON.stringify(inputs['ref_video_audios.ref_video_audio_0']) === '["rg1",0]' && !('ref_video_audios.ref_video_audio_1' in inputs))
  assert(JSON.stringify(inputs['ref_audios.ref_audio_0']) === '["ra1",0]' && JSON.stringify(inputs['ref_audios.ref_audio_2']) === '["ra3",0]' && !('ref_audios.ref_audio_1' in inputs))
  assert(graph.rg1.class_type === 'AudioAdjustVolume' && graph.rg1.inputs.volume === 0 && !graph.rg2)
})

test('Fun ControlNet: sits after the LoRAs and before the shift and attention patches; the control video comes from a clip, a pose track or a mask over a source', async () => {
  const lora = [{ name: 'a.safetensors', strength: 1 }]
  const pose = await compile('minimax-h3-fl2va', { loras: lora, shift_video: 6, control_patch: 'patch.safetensors', control_strength: 0.8, control_end: 0.6, control_video: file('clip'), control_pre: 'pose' })
  assert(classes(pose).includes('DWPreprocessor') && !classes(pose).includes('DepthAnythingV2Preprocessor') && !classes(pose).includes('Canny'))
  assert(JSON.stringify(pose.ca.inputs.model) === '["2s",0]' && JSON.stringify(pose['2s'].inputs.model) === '["2_0",0]' && JSON.stringify(pose.ca.inputs.control_video) === '["cv3",0]' && pose.ca.inputs.strength === 0.8 && pose.ca.inputs.end_percent === 0.6)
  assert(JSON.stringify(pose['2a'].inputs.model) === '["ca",0]', 'the shift comes before the user control, and attention after it')
  const ready = await compile('minimax-h3-ref2va', { control_patch: 'patch.safetensors', control_video: file('map') })
  assert(JSON.stringify(ready.ca.inputs.control_video) === '["cv2",0]' && JSON.stringify(ready['2a'].inputs.model) === '["ca",0]', 'no control_pre: the clip is the control map')
  const depth = await compile('minimax-h3-ref2va', { control_patch: 'patch.safetensors', control_video: file('clip'), control_pre: 'depth' })
  assert(JSON.stringify(depth.ca.inputs.control_video) === '["cv4",0]' && !classes(depth).includes('DWPreprocessor'))
  const track = await compile('minimax-h3-fl2va', { control_patch: 'patch.safetensors', control_pose_track: '{"keys":[]}' })
  assert(track.ct1.class_type === 'AIStudioPoseTrackFromJSON' && track.ct1.inputs.width === 832 && JSON.stringify(track.ca.inputs.control_video) === '["ct2",0]' && !track.cv1)
  const inpaint = await compile('minimax-h3-fl2va', { control_patch: 'patch.safetensors', control_mask: file('mask'), control_source: file('src') })
  assert(JSON.stringify(inpaint.ca.inputs.mask) === '["cm2",0]' && JSON.stringify(inpaint.ca.inputs.source_video) === '["cs2",0]' && inpaint.ca.inputs.control_video === undefined)
  const moving = await compile('minimax-h3-fl2va', { control_patch: 'patch.safetensors', control_mask_video: file('mask'), control_source: file('src') })
  assert(JSON.stringify(moving.ca.inputs.mask) === '["cm5",0]' && !moving.cm2)
})

test('H3 workflows: the sparse attention methods chain, the SLA one reads sparse_sla and every one stops at sparse_end', async () => {
  const graph = await compile('minimax-h3-fl2va', { sparse_vsa: 10, sparse_sla: 20, sparse_tau: 1.3, sparse_end: 0.6 })
  assert(JSON.stringify(graph['2l'].inputs.model) === '["2v",0]' && JSON.stringify(graph['2t'].inputs.model) === '["2l",0]' && JSON.stringify(graph['2a'].inputs.model) === '["2t",0]')
  assert((graph['2l'].inputs as Record<string, unknown>)['selection.keep_percent'] === 20 && (graph['2l'].inputs as Record<string, unknown>).selection === 'sla')
  assert(['2v', '2l', '2t'].every((id) => (graph[id].inputs as Record<string, unknown>).end_percent === 0.6))
})

test('a _when written name=text keeps its node for that text only', async () => {
  const definition = await loadWorkflow('minimax-h3-fl2va')
  const only = (control_pre: string | null) => resolveGraph(definition, { ...resolveParameters(definition, { ...base, control_patch: 'p', control_video: file('v'), ...(control_pre ? { control_pre } : {}) }), control_video: 'v.mp4' } as Record<string, string | number | boolean | null>)
  assert(only('canny').cv5 && !only('canny').cv3 && !only(null).cv5 && !only('hed').cv3)
})

test('H3 workflows: the flow shift comes first, then the layout and depth controls, then the sparse nodes and attention', async () => {
  const graph = await compile('minimax-h3-fl2va', { loras: [{ name: 'a.safetensors', strength: 1 }], shift_video: 6, control_patch: 'patch.safetensors', control_video: file('clip'), control_layout_track: '{"frames":124,"entities":[]}', control_layout_strength: 0.8, control_depth_plate: file('plate'), control_depth_end: 0.5, sparse_tau: 1.3 })
  assert(JSON.stringify(graph['2s'].inputs.model) === '["2_0",0]' && JSON.stringify(graph.ca.inputs.model) === '["2s",0]', 'the shift follows the LoRAs and the user control follows the shift')
  assert(JSON.stringify(graph.cl.inputs.model) === '["ca",0]' && JSON.stringify(graph.cl.inputs.model_patch) === '["cp",0]' && JSON.stringify(graph.cl.inputs.control_video) === '["lt",0]', 'the layout control follows the user control')
  assert(graph.cl.inputs.strength === 0.8 && graph.cl.inputs.start_percent === 0 && graph.cl.inputs.end_percent === 0.7, 'the layout takes its strength, start and end')
  assert(graph.lt.class_type === 'AIStudioLayoutTrackFrames' && graph.lt.inputs.track_json === '{"frames":124,"entities":[]}')
  assert(JSON.stringify(graph.cd.inputs.model) === '["cl",0]' && JSON.stringify(graph.cd.inputs.control_video) === '["dr",0]' && graph.cd.inputs.strength === 0.3 && graph.cd.inputs.end_percent === 0.5, 'the depth control follows the layout')
  assert(graph.dp.inputs.image === 'aistudio/control_depth_plate [temp]' && graph.dd.class_type === 'DepthAnythingV2Preprocessor' && graph.dd.inputs.resolution === 768)
  assert(graph.dr.class_type === 'RepeatImageBatch' && graph.dr.inputs.amount === 124 && JSON.stringify(graph.dr.inputs.image) === '["dd",0]')
  assert(JSON.stringify(graph['2t'].inputs.model) === '["cd",0]' && JSON.stringify(graph['2a'].inputs.model) === '["2t",0]', 'the sparse nodes run on the depth control and attention comes last')
  const layoutOnly = await compile('minimax-h3-ref2va', { control_patch: 'patch.safetensors', control_layout_track: '{}' })
  assert(!classes(layoutOnly).includes('RepeatImageBatch') && JSON.stringify(layoutOnly['2a'].inputs.model) === '["cl",0]', 'without a depth plate the layout is the last control')
})

test('H3 workflows: Veda comes last on the model wire, after attention, with the percentages the node reads', async () => {
  const flow = await compile('minimax-h3-fl2va', { loras: [{ name: 'a.safetensors', strength: 1 }], sparse_veda: 90, veda_reference: 0 })
  assert(flow['2x'].class_type === 'VedaSparseAttention' && flow['2x'].inputs.generated_sparsity === '90%' && flow['2x'].inputs.reference_sparsity === '0%', JSON.stringify(flow['2x']))
  assert(flow['2x'].inputs.predictor === 'minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors' && flow['2x'].inputs.full_attention_layers === '' && flow['2x'].inputs.verbose === true)
  assert(JSON.stringify(flow['2x'].inputs.model) === '["2h",0]', JSON.stringify(flow['2x'].inputs.model))
  const ref = await compile('minimax-h3-ref2va', { sparse_veda: 99.5, veda_predictor: 'minimax_h3_r2va_veda_preview_fp8.safetensors', sparse_dense_blocks: '0, 1, 47-49', sparse_verbose: false })
  assert(ref['2x'].inputs.generated_sparsity === '99.5%' && ref['2x'].inputs.reference_sparsity === '0%' && ref['2x'].inputs.predictor === 'minimax_h3_r2va_veda_preview_fp8.safetensors', JSON.stringify(ref['2x']))
  assert(ref['2x'].inputs.full_attention_layers === '0, 1, 47-49' && ref['2x'].inputs.verbose === false && JSON.stringify(ref['2x'].inputs.model) === '["2h",0]')
  assert(!classes(await compile('minimax-h3-fl2va', {})).includes('VedaSparseAttention'), 'Veda is only in the graph when sparse_veda is set')
})

test('H3 workflows: a continued latent is pinned at the start in place of the continued clip, and a saved latent is a second output', async () => {
  const definition = await loadWorkflow('minimax-h3-fl2va')
  assert(definition.outputs.latent?.node === 'lf' && definition.outputs.latent.kind === 'latents' && definition.outputs.video.node === '18', 'the saved latent is declared beside the video')
  const relay = await compile('minimax-h3-fl2va', { continue_latent: file('take-latent') })
  assert(relay.rs1.inputs.string === 'aistudio/continue_latent [temp]' && relay.rs1.inputs.find === ' [temp]' && relay.rs2.inputs.string_a === '/tmp/comfyui/temp/' && JSON.stringify(relay.rs2.inputs.string_b) === '["rs1",0]')
  assert(JSON.stringify(relay.rl.inputs.explicit_path) === '["rs2",0]' && relay.rb.class_type === 'H3RelayCopyBridge' && JSON.stringify(relay.rb.inputs.context_latent) === '["rl",0]' && relay.rb.inputs.context_frames === 22)
  assert(JSON.stringify(relay.rb.inputs.latent) === '["8",1]' && JSON.stringify(relay['13'].inputs.latent_image) === '["rb",0]' && !relay.ac, 'the sampler starts from the bridge, and the continued clip is not sent')
  const saved = await compile('minimax-h3-fl2va', { save_latent: true, latent_run: 'take-7' })
  assert(saved.ls.class_type === 'H3RelayLatentSave' && JSON.stringify(saved.ls.inputs.latent) === '["13",0]' && saved.ls.inputs.run_id === 'take-7' && saved.ls.inputs.stage_index === 0)
  assert(saved.lf.class_type === 'AIStudioLatentOutput' && JSON.stringify(saved.lf.inputs.path) === '["ls",1]')
  const plain = await compile('minimax-h3-fl2va', {})
  assert(!plain.ls && !plain.lf && !plain.rl && !plain.rb && JSON.stringify(plain['13'].inputs.latent_image) === '["8",1]', 'without them the sampler starts from the image-to-video latent')
  const ref = await compile('minimax-h3-ref2va', { continue_latent: file('take-latent'), save_latent: true })
  assert(JSON.stringify(ref['13'].inputs.latent_image) === '["rb",0]' && JSON.stringify(ref.rb.inputs.latent) === '["8",1]' && !!ref.lf, 'Ref2VA takes the same continuation')
})

test('H3 workflows: a decode-only LightVAE file decodes in place of the video VAE, and the encoder keeps vae', async () => {
  const light = await compile('minimax-h3-fl2va', { vae_light: 'lightvae-lite-h3-decoder-int8-convrot.safetensors' })
  assert(light['4l'].class_type === 'VAELoader' && light['4l'].inputs.vae_name === 'lightvae-lite-h3-decoder-int8-convrot.safetensors')
  assert(JSON.stringify(light['14'].inputs.vae) === '["4l",0]' && JSON.stringify(light['8'].inputs.vae) === '["4",0]', 'the guides are encoded by the video VAE')
  const plain = await compile('minimax-h3-ref2va', {})
  assert(!plain['4l'] && JSON.stringify(plain['14'].inputs.vae) === '["4",0]')
  const refLight = await compile('minimax-h3-ref2va', { vae_light: 'lightvae-lite-h3-decoder-int8-convrot.safetensors' })
  assert(JSON.stringify(refLight['14'].inputs.vae) === '["4l",0]' && JSON.stringify(refLight['8'].inputs.vae) === '["4",0]')
})
