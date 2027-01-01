import { test } from 'bun:test'
import { decodeTrace, f32ToF16 } from '../../src/plugins/model-studio/domain/trace.ts'
import { attribute, signatureFrom } from '../../src/plugins/model-studio/domain/attribution.ts'
import type { TraceHeader } from '../../src/plugins/model-studio/contracts/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

/** 1 LoRA, 1 block module of rank 3, 2 steps, 1 bucket, 1 feature. Component 0 is specific, 1 is everywhere, 2 is silent. */
function trace() {
  const insideValues = [1, 1, 0]
  const outsideValues = [0.1, 1, 0]
  const pushValues = [0.5, 0.5]
  const header: TraceHeader = {
    version: 1, steps: 2, buckets: [0], grid: [1, 1], features: ['f'],
    arrays: [
      { name: 'push', dtype: 'f16', shape: [1, 1, 2], offset: 0 },
      { name: 'inside', dtype: 'f16', shape: [1, 1, 3, 1, 1], offset: 4 },
      { name: 'outside', dtype: 'f16', shape: [1, 1, 3, 1], offset: 10 },
    ],
    loras: [{ sha256: 'aa', name: 'A', strength: 1, modules: [{ name: 'attn.to_q', block: 5, rank: 3 }] }],
  }
  const bytes = new Uint8Array(16)
  const view = new DataView(bytes.buffer)
  const write = (offset: number, values: number[]) => values.forEach((value, i) => view.setUint16(offset + i * 2, f32ToF16(value), true))
  write(0, pushValues); write(4, insideValues); write(10, outsideValues)
  return decodeTrace(header, bytes)
}

test('attribution ranks specific components first and drops silent ones', () => {
  const result = attribute(trace(), 0, { top: 1 })
  assert(result.ranked.length === 1 && result.ranked[0].ref.k === 0)
  assert(result.ranked[0].specificity > 5 && result.ranked[0].stepsActive === 2)
  assert(Math.abs(result.ranked[0].score - 1 * Math.log(1 + result.ranked[0].specificity)) < 1e-6)
  assert(result.loras[0].sha256 === 'aa' && result.blocks[0].block === 5)
  assert(Math.abs(result.unexplained - 0.5) < 0.01, `unexplained ${result.unexplained}`)
})

test('signatureFrom keeps evidence and scale 1', () => {
  const components = signatureFrom(attribute(trace(), 0, { top: 5 }).ranked, 2)
  assert(components.length === 2 && components.every((item) => item.scale === 1 && item.evidence.inside > 0))
})
