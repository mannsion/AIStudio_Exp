import { test } from 'bun:test'
import { join } from 'node:path'
import { loadWorkflow, resolveGraph, resolveParameters } from '../../src/server/comfy/workflows.ts'
import { findRepositoryPath } from '../../src/server/workspace-root.ts'

const directory = findRepositoryPath(join('infrastructure', 'configuration', 'workflows', 'comfyui'))!
const PNG = { name: 'a.png', bytes: new Uint8Array([1, 2, 3]) }
type Values = Record<string, string | number | boolean | null>
const CONSISTENCY = 'flux3-klein/flux-3-image-klein-consistency.safetensors'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('the Klein consistency edit always applies its LoRA at 1.0 before the user\'s LoRAs, and keeps every parameter of the plain edit', async () => {
  const plain = await loadWorkflow('flux3-klein-edit', directory)
  const workflow = await loadWorkflow('flux3-klein-edit-consistency', directory)
  assert(JSON.stringify(Object.keys(workflow.parameters)) === JSON.stringify(Object.keys(plain.parameters)), 'same parameters as flux3-klein-edit')
  const compile = (values: Record<string, unknown>) => resolveGraph(workflow, {
    ...(resolveParameters(workflow, { image: PNG, prompt: 'A hand.', ...values } as never, () => 3) as Values), image: 'aistudio/a.png',
  })

  const bare = compile({})
  assert(bare['2c'].class_type === 'LoraLoaderModelOnly' && bare['2c'].inputs.lora_name === CONSISTENCY && bare['2c'].inputs.strength_model === 1, 'the consistency LoRA is always there at 1.0')
  assert(JSON.stringify(bare['2c'].inputs.model) === '["mg",0]' || JSON.stringify(bare['2c'].inputs.model) === '["1",0]', 'it sits on the loaded model')
  assert(JSON.stringify(bare['2a'].inputs.model) === '["2c",0]', 'without user LoRAs the attention kernel reads the consistency LoRA')

  const stacked = compile({ loras: [{ name: 'a.safetensors', strength: 0.5 }, { name: 'b.safetensors', strength: 0.7 }] })
  const loras = Object.entries(stacked).filter(([id, node]) => id !== '2c' && node.class_type === 'LoraLoaderModelOnly')
  assert(loras.length === 2, 'both user LoRAs are applied')
  assert(JSON.stringify(loras[0][1].inputs.model) === '["2c",0]', 'the first user LoRA reads the consistency LoRA')
  assert(JSON.stringify(stacked['2a'].inputs.model) === JSON.stringify([loras[1][0], 0]), 'the attention kernel reads the last user LoRA')
  assert(stacked['2c'].inputs.lora_name === CONSISTENCY, 'the consistency LoRA stays in front')
})
