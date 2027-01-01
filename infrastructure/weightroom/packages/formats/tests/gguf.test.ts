import { test } from 'bun:test'
import { assert, assertEquals, assertRejects } from '@weightroom/core/test-assert'
import { claimsFromGgufArchitecture, readGgufMetadata } from '../mod.ts'
import { buildGgufBytes, loadGgufFixture, memReader } from './helpers.ts'

test('readGgufMetadata: round trips scalar kv of every type', async () => {
  const bytes = buildGgufBytes({
    version: 3,
    kv: {
      'general.architecture': 'wan',
      'general.file_type': 7,
      'general.quantization_version': 2,
      'some.float': 3.5,
      'some.bool': true,
    },
  })
  const meta = await readGgufMetadata(memReader(bytes))
  assertEquals(meta.version, 3)
  assertEquals(meta.tensorCount, 0)
  assertEquals(meta.kv['general.architecture'], 'wan')
  assertEquals(meta.kv['general.file_type'], 7)
  assertEquals(meta.kv['general.quantization_version'], 2)
  assertEquals(meta.kv['some.float'], 3.5)
  assertEquals(meta.kv['some.bool'], true)
})

test('readGgufMetadata: small arrays are kept as real values', async () => {
  const bytes = buildGgufBytes({ version: 3, kv: { 'tokenizer.ggml.bos_token_id': 1, 'rope.dims': [0, 1, 2, 3] } })
  const meta = await readGgufMetadata(memReader(bytes))
  assertEquals(meta.kv['rope.dims'], [0, 1, 2, 3])
})

test('readGgufMetadata: a large array is summarized, never materialized', async () => {
  const bigArray = Array.from({ length: 150_000 }, (_, i) => i % 256)
  const bytes = buildGgufBytes({ version: 3, kv: { 'tokenizer.ggml.scores': bigArray } })
  const meta = await readGgufMetadata(memReader(bytes))
  assertEquals(meta.kv['tokenizer.ggml.scores'], { type: 'array', length: 150_000 })
})

test('readGgufMetadata: tensor infos are parsed with shape and type', async () => {
  const bytes = buildGgufBytes({
    version: 3,
    kv: { 'general.architecture': 'wan' },
    tensors: [
      { name: 'blocks.0.cross_attn.q.weight', type: 8, shape: [5120, 5120] },
      { name: 'patch_embedding.bias', type: 0, shape: [5120] },
    ],
  })
  const meta = await readGgufMetadata(memReader(bytes))
  assertEquals(meta.tensorCount, 2)
  assertEquals(meta.tensors?.length, 2)
  assertEquals(meta.tensors?.[0], { name: 'blocks.0.cross_attn.q.weight', type: 8, shape: [5120, 5120] })
})

test('readGgufMetadata: a ~10 MB tokenizer-heavy header takes a handful of reads, not one per 64 KiB', async () => {
  // a remote preflight pays one HTTP round trip per read: a Qwen GGUF header is ~10.5 MB (tokenizer tokens/merges)
  const bytes = buildGgufBytes({ version: 3, kv: { 'tokenizer.ggml.merges': { type: 'array', length: 10 * 1024 * 1024 } }, tensors: [{ name: 'output.weight', type: 8, shape: [4096, 151936] }] })
  const inner = memReader(bytes)
  let reads = 0
  const meta = await readGgufMetadata({ ...inner, read: (offset, length, signal) => { reads++; return inner.read(offset, length, signal) } })
  assertEquals(meta.tensors?.[0].name, 'output.weight')
  assert(reads <= 4, `expected at most 4 reads, got ${reads}`)
})

test('readGgufMetadata: bad magic rejects', async () => {
  const bytes = new Uint8Array([0x00, 0x00, 0x00, 0x00, 3, 0, 0, 0])
  await assertRejects(() => readGgufMetadata(memReader(bytes)), Error, 'not a GGUF file')
})

test('readGgufMetadata: unsupported version rejects', async () => {
  const bytes = buildGgufBytes({ version: 1, kv: {} })
  await assertRejects(() => readGgufMetadata(memReader(bytes)), Error, 'unsupported GGUF version')
})

test('readGgufMetadata: truncated file (cut mid-header) rejects', async () => {
  const full = buildGgufBytes({ version: 3, kv: { 'general.architecture': 'wan', 'general.name': 'test-model' } })
  const truncated = full.subarray(0, full.length - 5)
  await assertRejects(() => readGgufMetadata(memReader(truncated)), Error, 'truncated')
})

test('readGgufMetadata: real fixture (wan-gguf-q8) — confirmed general.architecture="wan", file_type=7', async () => {
  const fixture = await loadGgufFixture('wan-gguf-q8')
  const meta = await readGgufMetadata(memReader(buildGgufBytes(fixture)))
  assertEquals(meta.kv['general.architecture'], 'wan')
  assertEquals(meta.kv['general.file_type'], 7)
  assert(meta.tensors && meta.tensors.length > 0)
  assert(meta.tensors!.some((t) => t.name === 'patch_embedding.weight'))
})

test('claimsFromGgufArchitecture: a Strata model header (qwen4exp) is an LLM of the Qwen3.8-Flash-Next family', () => {
  const claims = claimsFromGgufArchitecture('qwen4exp')
  assertEquals(claims.find((c) => c.attr === 'kind')?.value, 'llm')
  assertEquals(claims.find((c) => c.attr === 'family')?.value, 'qwen3.8-flash-next')
})

test('claimsFromGgufArchitecture: an mmproj header (clip) is an LLM projector, not a family of its own', () => {
  assertEquals(claimsFromGgufArchitecture('clip'), [{ attr: 'kind', value: 'llm-projector', from: 'gguf:general.architecture=clip', weight: 0.95 }])
})
