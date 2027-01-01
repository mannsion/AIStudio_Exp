import { test } from 'bun:test'
import { gpuSwapPair, swapGpuDevices } from '../../src/lib/setup/runtime-draft.ts'
import type { ServiceConnection } from '../../../../infrastructure/conductor/contracts/setup.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
const connection = (id: string, backend: string): ServiceConnection => ({ mode: 'local', url: '', device: { kind: 'nvidia', id }, computeBackend: backend, configuration: { [`o-${id}`]: id } })

test('GPU swap pairs exactly two local NVIDIA holders', () => {
  const connections = { comfyui: connection('GPU-A', 'cuda'), 'comfyui-video': connection('GPU-B', 'cuda'), media: { ...connection('x', 'cpu'), device: null } }
  assert(gpuSwapPair(connections, ['comfyui', 'comfyui-video', 'media'])?.join() === 'comfyui,comfyui-video')
  assert(gpuSwapPair(connections, ['comfyui']) === null)
  assert(gpuSwapPair({ ...connections, media: connection('GPU-C', 'cuda') }, ['comfyui', 'comfyui-video', 'media']) === null)
})

test('GPU swap exchanges only the devices', () => {
  const connections = { comfyui: connection('GPU-A', 'cuda'), 'comfyui-video': connection('GPU-B', 'rocm') }
  const swapped = swapGpuDevices(connections, ['comfyui', 'comfyui-video'])
  assert(JSON.stringify(swapped.comfyui) === JSON.stringify({ ...connections.comfyui, device: { kind: 'nvidia', id: 'GPU-B' } }))
  assert(JSON.stringify(swapped['comfyui-video']) === JSON.stringify({ ...connections['comfyui-video'], device: { kind: 'nvidia', id: 'GPU-A' } }))
})
