import { test } from 'bun:test'
import { join } from 'node:path'
import { loadWorkflow, resolveGraph, resolveParameters, type WorkflowValue } from '../../src/server/comfy/workflows.ts'
import { findRepositoryPath } from '../../src/server/workspace-root.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const directory = findRepositoryPath(join('infrastructure', 'configuration', 'workflows', 'comfyui'))!
const MAP = { name: 'map.png', bytes: new Uint8Array([1, 2, 3]) }
type Values = Record<string, WorkflowValue>

test('MOSS control compiles with both maps: the adapter LoRA, the scaled maps and the control node feed the sampler', async () => {
  const definition = await loadWorkflow('moss-image-control', directory)
  const values = { ...resolveParameters(definition, { prompt: '{"caption":"x"}', color_map: MAP, control_image: MAP }, () => 1) as Values, color_map: 'aistudio/c.png', control_image: 'aistudio/d.png' }
  const graph = resolveGraph(definition, values)
  assert(graph.cl.class_type === 'LoraLoaderModelOnly' && graph.cl.inputs.lora_name === 'moss-image/moss_image_color_depth_control.safetensors' && graph.cl.inputs.strength_model === 1, 'adapter LoRA at 1.0')
  assert(graph.cs.inputs.upscale_method === 'nearest-exact' && graph.cs.inputs.width === 1344 && graph.ds.inputs.height === 1024, 'maps fitted to the frame, colours kept flat')
  const control = graph.ct.inputs
  assert(graph.ct.class_type === 'MOSSImageControl' && JSON.stringify(control.color_map) === '["cs",0]' && JSON.stringify(control.depth_map) === '["ds",0]', 'both maps reach the control node')
  assert(control.strength === 1 && control.start_percent === 0 && control.end_percent === 0.5, 'defaults 1.0, 0, 0.5')
  assert(JSON.stringify(graph['14'].inputs.positive) === '["ct",0]' && JSON.stringify(graph['14'].inputs.negative) === '["ct",1]', 'the sampler reads the control node')
  assert(JSON.stringify(graph['14'].inputs.model) === '["cl",0]', 'the sampler reads the adapter-patched model')
})

test('MOSS control drops the map nodes it was not given', async () => {
  const definition = await loadWorkflow('moss-image-control', directory)
  const graph = resolveGraph(definition, { ...resolveParameters(definition, { prompt: 'x', control_image: MAP }, () => 1) as Values, control_image: 'aistudio/d.png' })
  assert(!graph.cm && !graph.cs && !('color_map' in graph.ct.inputs) && JSON.stringify(graph.ct.inputs.depth_map) === '["ds",0]', 'depth only')
})
