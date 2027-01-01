import { test } from 'bun:test'
import { assert, assertEquals, assertRejects } from '@weightroom/core/test-assert'
import { readSafetensorsHeader } from '../mod.ts'
import { buildSafetensorsBytes, loadSafetensorsFixture, memReader } from './helpers.ts'

test('readSafetensorsHeader: round trips tensors and __metadata__', async () => {
  const bytes = buildSafetensorsBytes({
    metadata: { 'modelspec.architecture': 'flux-1-dev', format: 'pt' },
    tensors: [
      { name: 'double_blocks.0.img_attn.proj.weight', dtype: 'BF16', shape: [3072, 3072] },
      { name: 'double_blocks.0.img_attn.proj.bias', dtype: 'BF16', shape: [3072] },
    ],
  })
  const header = await readSafetensorsHeader(memReader(bytes))
  assertEquals(header.metadata['modelspec.architecture'], 'flux-1-dev')
  assertEquals(header.metadata.format, 'pt')
  assertEquals(header.tensors.length, 2)
  assertEquals(header.tensors[0], { name: 'double_blocks.0.img_attn.proj.weight', dtype: 'BF16', shape: [3072, 3072] })
})

test('readSafetensorsHeader: no __metadata__ is fine', async () => {
  const bytes = buildSafetensorsBytes({ metadata: {}, tensors: [{ name: 'a.weight', dtype: 'F32', shape: [2, 2] }] })
  const header = await readSafetensorsHeader(memReader(bytes))
  assertEquals(header.metadata, {})
  assertEquals(header.tensors.length, 1)
})

test('readSafetensorsHeader: truncated 8-byte length prefix rejects', async () => {
  await assertRejects(() => readSafetensorsHeader(memReader(new Uint8Array([1, 2, 3]))), Error, 'truncated')
})

test('readSafetensorsHeader: zero-length header rejects', async () => {
  const buf = new Uint8Array(8) // all zero → headerSize 0
  await assertRejects(() => readSafetensorsHeader(memReader(buf)), Error, 'invalid safetensors header size')
})

test('readSafetensorsHeader: header longer than the buffer rejects', async () => {
  const buf = new Uint8Array(8)
  new DataView(buf.buffer).setBigUint64(0, 1000n, true) // claims 1000 bytes of header, buffer has none
  await assertRejects(() => readSafetensorsHeader(memReader(buf)), Error, 'truncated')
})

test('readSafetensorsHeader: header size over the 100 MiB ceiling rejects', async () => {
  const buf = new Uint8Array(8)
  new DataView(buf.buffer).setBigUint64(0, 200n * 1024n * 1024n, true)
  await assertRejects(() => readSafetensorsHeader(memReader(buf)), Error, 'too large')
})

test('readSafetensorsHeader: invalid JSON rejects', async () => {
  const jsonBytes = new TextEncoder().encode('{not valid json')
  const buf = new Uint8Array(8 + jsonBytes.length)
  new DataView(buf.buffer).setBigUint64(0, BigInt(jsonBytes.length), true)
  buf.set(jsonBytes, 8)
  await assertRejects(() => readSafetensorsHeader(memReader(buf)), Error, 'invalid safetensors header JSON')
})

test('readSafetensorsHeader: a JSON array instead of an object rejects', async () => {
  const jsonBytes = new TextEncoder().encode('[1,2,3]')
  const buf = new Uint8Array(8 + jsonBytes.length)
  new DataView(buf.buffer).setBigUint64(0, BigInt(jsonBytes.length), true)
  buf.set(jsonBytes, 8)
  await assertRejects(() => readSafetensorsHeader(memReader(buf)), Error, 'expected a JSON object')
})

test('readSafetensorsHeader: real fixture (sdxl_vae) parses with plausible tensor count and dtype', async () => {
  const fixture = await loadSafetensorsFixture('sdxl-vae')
  const header = await readSafetensorsHeader(memReader(buildSafetensorsBytes(fixture)))
  assert(header.tensors.length > 50)
  assert(header.tensors.some((t) => t.name === 'decoder.conv_in.weight' && t.dtype === 'F32'))
})
