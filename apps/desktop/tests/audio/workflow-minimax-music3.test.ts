import { test } from 'bun:test'
import { loadWorkflow, resolveGraph, resolveParameters, type WorkflowValue } from '../../src/server/comfy/workflows.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

async function compile(params: Record<string, WorkflowValue | undefined>) {
  const definition = await loadWorkflow('minimax-music3')
  const values = resolveParameters(definition, { caption: 'Global Metadata: pop, 120 bpm', lyrics: '[verse]\nla la', seed: 7, ...params })
  const graph = resolveGraph(definition, values as Record<string, string | number | boolean | null>)
  for (const [id, node] of Object.entries(graph)) {
    for (const [input, value] of Object.entries(node.inputs)) {
      if (Array.isArray(value) && typeof value[0] === 'string') assert(value[0] in graph, `node ${id} input ${input} links to the missing node ${value[0]}`)
    }
  }
  return { definition, graph }
}

test('Music 3 workflow: the parameters fill the loaders, the encoder and the sampler, and the encoder\'s seconds size the empty latent', async () => {
  const { definition, graph } = await compile({ seconds: 90, steps: 24, cfg: 2, sampler: 'euler', scheduler: 'simple', encoder_cfg: 1.4, top_k: 40, model: 'copy.safetensors' })
  assert(Object.keys(definition.parameters).sort().join() === ['caption', 'cfg', 'encoder_cfg', 'lyrics', 'model', 'sampler', 'scheduler', 'seconds', 'seed', 'steps', 'text_encoder', 'top_k', 'vae'].join())
  const byClass = (name: string) => Object.entries(graph).filter(([, node]) => node.class_type === name)
  assert(byClass('UNETLoader')[0][1].inputs.unet_name === 'copy.safetensors')
  assert(byClass('CLIPLoader')[0][1].inputs.type === 'minimax')
  const [encodeId, encode] = byClass('MiniMaxMusic3TextEncode')[0]
  assert(String(encode.inputs.caption).startsWith('Global Metadata') && encode.inputs.lyrics === '[verse]\nla la' && encode.inputs.max_duration === 90 && encode.inputs.cfg_scale === 1.4 && encode.inputs.top_k === 40 && encode.inputs.seed === 7)
  const latent = byClass('EmptyMiniMaxMusic3LatentAudio')[0][1]
  assert(JSON.stringify(latent.inputs.seconds) === JSON.stringify([encodeId, 1]), 'the latent takes the encoder\'s seconds output')
  const sampler = byClass('KSampler')[0][1]
  assert(sampler.inputs.steps === 24 && sampler.inputs.cfg === 2 && sampler.inputs.sampler_name === 'euler' && sampler.inputs.scheduler === 'simple' && sampler.inputs.denoise === 1 && sampler.inputs.seed === 7)
  assert(JSON.stringify(byClass('ConditioningZeroOut')[0][1].inputs.conditioning) === JSON.stringify([encodeId, 0]))
  const output = definition.outputs.audio
  assert(output.kind === 'audio' && graph[String(output.node)].class_type === 'PreviewAudio')
})

test('Music 3 workflow: with only a caption the defaults are the official template\'s (30 steps, cfg 1.7, euler/simple, the engine\'s own files)', async () => {
  const { graph } = await compile({})
  const sampler = Object.values(graph).find((node) => node.class_type === 'KSampler')!
  assert(sampler.inputs.steps === 30 && sampler.inputs.cfg === 1.7 && sampler.inputs.sampler_name === 'euler')
  const encode = Object.values(graph).find((node) => node.class_type === 'MiniMaxMusic3TextEncode')!
  assert(encode.inputs.max_duration === 120 && encode.inputs.top_k === 50)
  const files = Object.values(graph).flatMap((node) => ['unet_name', 'clip_name', 'vae_name'].map((key) => node.inputs[key]).filter(Boolean))
  assert(files.join() === 'minimax_music3_dit_fp16.safetensors,minimax_music3_text_encoder_pruned_int8_convrot.safetensors,minimax_music3_dav.safetensors', files.join())
})
