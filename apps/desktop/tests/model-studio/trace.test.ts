import { test } from 'bun:test'
import type { TraceHeader } from '../../src/plugins/model-studio/contracts/types.ts'
import { componentKey, decodeTrace, f16ToF32, f32ToF16, inside, moduleIndex, moduleKey, outside, parseComponentKey, push, spatial } from '../../src/plugins/model-studio/domain/trace.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const close = (a: number, b: number, eps = 1e-2) => assert(Math.abs(a - b) <= eps * Math.max(1, Math.abs(b)), `${a} != ${b}`)

/** A tiny trace: 1 LoRA, 2 modules of rank 2, 4 steps, 2 buckets, 2 features, a 2x2 grid; every value is its flat index / 8. */
export function tinyTrace(): { header: TraceHeader; bytes: Uint8Array } {
  const shapes: [TraceHeader['arrays'][number]['name'], number[]][] = [['push', [1, 2, 4]], ['inside', [1, 2, 2, 2, 2]], ['outside', [1, 2, 2, 2]], ['spatial', [1, 2, 2, 2, 2]]]
  let offset = 0
  const arrays = shapes.map(([name, shape]) => {
    const entry = { name, dtype: 'f16' as const, shape, offset }
    offset += shape.reduce((a, b) => a * b, 1) * 2
    return entry
  })
  const bytes = new Uint8Array(offset)
  const view = new DataView(bytes.buffer)
  arrays.forEach((array) => {
    const n = array.shape.reduce((a, b) => a * b, 1)
    for (let i = 0; i < n; i++) view.setUint16(array.offset + i * 2, f32ToF16(i / 8), true)
  })
  const header: TraceHeader = {
    version: 1, steps: 4, buckets: [0, 2], grid: [2, 2], features: ['hat', ''], arrays,
    loras: [{ sha256: 'aa', name: 'A', strength: 1, modules: [{ name: 'attn.to_q', block: 0, rank: 2 }, { name: 'proj_out', block: 'global', rank: 2 }] }],
  }
  return { header, bytes }
}

test('f16 round trips common values', () => {
  for (const value of [0, 1, -2, 0.5, 0.125, 1024, 65504, 2 ** -24]) close(f16ToF32(f32ToF16(value)), value, 1e-3)
  assert(f16ToF32(0x7c00) === Infinity)
})

test('decodeTrace exposes indexed accessors', () => {
  const { header, bytes } = tinyTrace()
  const trace = decodeTrace(header, bytes)
  close(push(trace, 0, 1, 2), (1 * 4 + 2) / 8)
  close(inside(trace, 0, 1, 1, 0, 1), (((0 * 2 + 1) * 2 + 1) * 2 + 0) * 2 / 8 + 1 / 8)
  close(outside(trace, 0, 1, 1, 1), (((0 * 2 + 1) * 2 + 1) * 2 + 1) / 8)
  const grid = spatial(trace, 0, 1, 1)
  assert(grid.length === 4)
  close(grid[3], ((1 * 2 + 1) * 4 + 3) / 8)
})

test('module keys and indexes', () => {
  const { header } = tinyTrace()
  assert(moduleKey(3, 'attn.to_k') === '3.attn.to_k' && moduleKey('global', 'proj_out') === 'global.proj_out')
  assert(moduleIndex(header, 0, 'global.proj_out') === 1 && moduleIndex(header, 0, '9.x') === -1)
  const ref = { sha256: 'ab', block: 'global' as const, module: 'time_text_embed.linear_1', k: 7 }
  const back = parseComponentKey(componentKey(ref))
  assert(back.module === ref.module && back.block === 'global' && back.k === 7 && back.sha256 === 'ab')
  assert(parseComponentKey(componentKey({ sha256: 'x', block: 4, module: 'attn.to_out.0', k: 1 })).block === 4)
})

test('a short file throws', () => {
  const { header, bytes } = tinyTrace()
  let failed = false
  try { decodeTrace(header, bytes.subarray(0, 10)) } catch { failed = true }
  assert(failed)
})
