import { test } from 'bun:test'
import { assert, assertAlmostEquals, assertEquals, assertThrows } from '@weightroom/core/test-assert'
import { applyScale, bf16Bytes, convrotRotate, floatsOf, isConvrotGroupSize, quantizeConvrot, quantizeRowsInt8, readSafetensorsHeader, safetensorsHeader } from '../mod.ts'
import { memReader } from './helpers.ts'

/** ComfyUI's INT8 ConvRot math: the regular Hadamard rotation, per-row INT8, float decoding and the header writer. */

const H4 = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]

test('ConvRot rotates by the normalized regular Hadamard: x·H for 4 inputs, and twice is the identity (H is symmetric and orthogonal)', () => {
  const unit = new Float32Array([0, 1, 0, 0])
  convrotRotate(unit, 4, 4)
  assertEquals([...unit], H4[1].map((value) => value / 2), 'the second row of H4 / √4')
  const values = Float32Array.from({ length: 2 * 512 }, (_, index) => Math.sin(index * 0.37) * (index % 7))
  const original = Float32Array.from(values)
  convrotRotate(values, 512, 256)
  assert(values.some((value, index) => Math.abs(value - original[index]) > 1e-3), 'it changes the values')
  convrotRotate(values, 512, 256)
  for (let index = 0; index < values.length; index++) assertAlmostEquals(values[index], original[index], 1e-4)
  assert(isConvrotGroupSize(256) && isConvrotGroupSize(4) && !isConvrotGroupSize(128) && !isConvrotGroupSize(8) && !isConvrotGroupSize(2))
  assertThrows(() => convrotRotate(new Float32Array(300), 300, 256), Error, 'groups of 256')
})

test('per-row INT8: scale is max |row| / 127, values round half to even, rows are independent', () => {
  const { q, scales } = quantizeRowsInt8(new Float32Array([0.5, -1, 0.25, 0, 2, 1, 0, 0]), 4)
  assertAlmostEquals(scales[0], 1 / 127, 1e-9)
  assertEquals([...q.slice(0, 4)], [64, -127, 32, 0], '63.5 rounds to the even 64, 31.75 to 32')
  assertAlmostEquals(scales[1], 2 / 127, 1e-9)
  assertEquals([...q.slice(4)], [127, 64, 0, 0], '63.5 again rounds to 64')
  const zero = quantizeRowsInt8(new Float32Array(4), 4)
  assert(zero.scales[0] > 0 && zero.q.every((value) => value === 0), 'an all-zero row keeps a tiny scale and zeros')
})

test('a ConvRot weight dequantizes and rotates back to within one quantization step of the original', () => {
  const cols = 512
  const weight = Float32Array.from({ length: 3 * cols }, (_, index) => Math.cos(index * 1.7) * 0.02 + (index % 97 === 0 ? 0.3 : 0))
  const { q, scales } = quantizeConvrot(Float32Array.from(weight), cols, 256)
  const back = Float32Array.from(q, (value, index) => value * scales[Math.floor(index / cols)])
  convrotRotate(back, cols, 256)
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < cols; col++) assert(Math.abs(back[row * cols + col] - weight[row * cols + col]) <= scales[row] * 0.51 * 16, `row ${row} col ${col}`)
  }
})

test('floats decode from BF16, F16 and F32 little-endian bytes', () => {
  const bytes = (...words: number[]) => new Uint8Array(words.flatMap((word) => [word & 0xff, word >> 8]))
  assertEquals([...floatsOf(bytes(0x3f80, 0xc000, 0x3e80), 'BF16')], [1, -2, 0.25])
  assertEquals([...floatsOf(bytes(0x3c00, 0x3800, 0xc000, 0x0001), 'F16')], [1, 0.5, -2, 2 ** -24])
  assertEquals([...floatsOf(new Uint8Array(new Float32Array([1.5, -3]).buffer), 'F32')], [1.5, -3])
})

test('fp8 bytes decode as torch reads them: E4M3 (fn: no infinity, 0x7f is NaN, 448 at most) and E5M2, subnormals included', () => {
  assertEquals([...floatsOf(new Uint8Array([0x38, 0x40, 0xc0, 0x7e, 0x01, 0x00]), 'F8_E4M3')], [1, 2, -2, 448, 2 ** -9, 0])
  assert(Number.isNaN(floatsOf(new Uint8Array([0x7f]), 'F8_E4M3')[0]))
  assertEquals([...floatsOf(new Uint8Array([0x3c, 0x40, 0xbc, 0x01]), 'F8_E5M2')], [1, 2, -1, 2 ** -16])
  assertEquals(floatsOf(new Uint8Array([0x7c]), 'F8_E5M2')[0], Number.POSITIVE_INFINITY)
})

test('a scale multiplies a whole tensor or each row; BF16 bytes round to the nearest even and read back', () => {
  const whole = new Float32Array([1, 2, 3, 4])
  applyScale(whole, new Float32Array([0.5]))
  assertEquals([...whole], [0.5, 1, 1.5, 2])
  const rows = new Float32Array([1, 2, 3, 4])
  applyScale(rows, new Float32Array([2, 10]))
  assertEquals([...rows], [2, 4, 30, 40])
  assertThrows(() => applyScale(new Float32Array(5), new Float32Array(2)), Error, 'rows')
  const bytes = bf16Bytes(new Float32Array([1, -2, 0.25, 1 + 2 ** -8, 1 + 3 * 2 ** -9]))
  assertEquals([...floatsOf(bytes, 'BF16')], [1, -2, 0.25, 1, 1 + 2 ** -7], 'a tie goes to the even mantissa, more than half rounds up')
  assert(Number.isNaN(floatsOf(bf16Bytes(new Float32Array([Number.NaN])), 'BF16')[0]))
})

test('the header writer lays tensors out back to back, aligned, and reads back with offsets and metadata', async () => {
  const header = safetensorsHeader([
    { name: 'a.weight', dtype: 'I8', shape: [2, 4], byteLength: 8 },
    { name: 'a.weight_scale', dtype: 'F32', shape: [2, 1], byteLength: 8 },
    { name: 'a.comfy_quant', dtype: 'U8', shape: [3], byteLength: 3 },
  ], { format: 'pt' })
  assertEquals((header.length - 8) % 8, 0, 'the data starts on an 8-byte boundary')
  const read = await readSafetensorsHeader(memReader(new Uint8Array([...header, ...new Uint8Array(19)])))
  assertEquals(read.metadata, { format: 'pt' })
  assertEquals(read.offsets, { 'a.weight': [0, 8], 'a.weight_scale': [8, 16], 'a.comfy_quant': [16, 19] })
  assertThrows(() => safetensorsHeader([{ name: 'x', dtype: 'U8', shape: [1], byteLength: 1 }, { name: 'x', dtype: 'U8', shape: [1], byteLength: 1 }]), Error, 'twice')
})
