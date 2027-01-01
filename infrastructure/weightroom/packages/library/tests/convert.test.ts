import { tmpdir } from 'node:os'
import { mkdtemp, rm, stat } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals, assertRejects } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import { openLibrary } from '../mod.ts'
import { convrotRotate, floatsOf, readSafetensorsHeader, safetensorsHeader } from '../../formats/mod.ts'
import { fileReader } from '../../formats/file.ts'
import { makeRecord, seedRecord, seedStoreFile } from './fixtures.ts'

/**
 * Converted copies: a Qwen-Image 2.1 diffusion model's attention and MLP weights become INT8 ConvRot layers (the official
 * file's layout) in a record of its own beside the source; everything else is copied as it was; the copy is found again,
 * never made twice, and goes when its source goes.
 */

const bf16 = (values: number[]) => {
  const floats = new Float32Array(values)
  const bits = new Uint32Array(floats.buffer)
  const out = new Uint8Array(values.length * 2)
  for (let index = 0; index < values.length; index++) {
    const half = bits[index] >>> 16
    out[index * 2] = half & 0xff
    out[index * 2 + 1] = half >> 8
  }
  return out
}

/** A tiny Qwen-Image 2.1 transformer: two converted layers, one norm and one input projection left alone. */
function fakeQwen(prefix = '') {
  const tensors = [
    { name: `${prefix}img_in.weight`, shape: [4, 16], values: Array.from({ length: 64 }, (_, index) => index / 64) },
    { name: `${prefix}transformer_blocks.0.attn.to_q.weight`, shape: [4, 256], values: Array.from({ length: 1024 }, (_, index) => Math.sin(index) * 0.05) },
    { name: `${prefix}transformer_blocks.0.attn.norm_q.weight`, shape: [8], values: Array.from({ length: 8 }, () => 1) },
    { name: `${prefix}transformer_blocks.0.img_mlp.out.weight`, shape: [2, 512], values: Array.from({ length: 1024 }, (_, index) => Math.cos(index) * 0.03) },
  ]
  const data = tensors.map((tensor) => bf16(tensor.values))
  const header = safetensorsHeader(tensors.map((tensor, index) => ({ name: tensor.name, dtype: 'BF16', shape: tensor.shape, byteLength: data[index].length })), { format: 'pt' })
  const bytes = new Uint8Array(header.length + data.reduce((sum, part) => sum + part.length, 0))
  bytes.set(header)
  let at = header.length
  for (const part of data) { bytes.set(part, at); at += part.length }
  return { bytes, tensors }
}

async function withLibrary(run: (ctx: { home: string; library: Awaited<ReturnType<typeof openLibrary>>; sourceId: string }) => Promise<void>, prefix = '') {
  const home = await mkdtemp(join(tmpdir(), 'weightroom-convert-'))
  try {
    const sourceId = '01JSOURCE0000000000000000A'
    const { bytes } = fakeQwen(prefix)
    const path = `store/${sourceId}/qwen_custom_bf16.safetensors`
    await seedStoreFile(home, path, bytes)
    await seedRecord(home, makeRecord({
      id: sourceId, name: 'Custom Qwen', version: 'v1',
      source: { type: 'civitai', modelId: 1, versionId: 2 },
      files: [{ path, name: 'qwen_custom_bf16.safetensors', size: bytes.length, sha256: null, role: 'model', format: 'safetensors' }],
      classification: { kind: 'diffusion-model', family: 'qwen-image-2.1', format: 'safetensors', precision: null, confidence: 0.9, claims: [], conflicts: [] },
      links: [{ view: 'comfyui', folder: 'diffusion_models', name: 'qwen-image/qwen_custom_bf16.safetensors' }],
      triggerWords: ['qwenstyle'],
    }))
    const library = await openLibrary(home, { create: true })
    await run({ home, library, sourceId })
  } finally {
    await rm(home, { recursive: true, force: true })
  }
}

const progress = () => {}

test('a Qwen-Image 2.1 model converts to INT8 ConvRot beside its source, in the official layout, everything else unchanged', () => withLibrary(async ({ home, library, sourceId }) => {
  assertEquals(await library.conversionProblem(sourceId, 'int8-convrot'), null)
  const copy = await library.convert(sourceId, 'int8-convrot', { progress, signal: new AbortController().signal })
  assertEquals(copy.origin, { via: 'convert', at: copy.origin.at, from: sourceId, recipe: 'int8-convrot' })
  assertEquals(copy.links, [{ view: 'comfyui', folder: 'diffusion_models', name: 'qwen-image/qwen_custom_bf16.int8-convrot.safetensors' }])
  assertEquals([copy.name, copy.version, copy.triggerWords], ['Custom Qwen', 'v1 · INT8 ConvRot', ['qwenstyle']])
  assert(copy.files[0].sha256 && copy.files[0].name === 'qwen_custom_bf16.int8-convrot.safetensors')

  const reader = await fileReader(join(home, copy.files[0].path))
  try {
    const header = await readSafetensorsHeader(reader)
    const byName = Object.fromEntries(header.tensors.map((tensor) => [tensor.name, tensor]))
    assertEquals(header.tensors.map((tensor) => tensor.name), [
      'img_in.weight', 'transformer_blocks.0.attn.to_q.weight', 'transformer_blocks.0.attn.to_q.weight_scale', 'transformer_blocks.0.attn.to_q.comfy_quant',
      'transformer_blocks.0.attn.norm_q.weight', 'transformer_blocks.0.img_mlp.out.weight', 'transformer_blocks.0.img_mlp.out.weight_scale', 'transformer_blocks.0.img_mlp.out.comfy_quant',
    ])
    assertEquals([byName['transformer_blocks.0.attn.to_q.weight'].dtype, byName['transformer_blocks.0.attn.to_q.weight_scale'].shape], ['I8', [4, 1]])
    assertEquals([byName['img_in.weight'].dtype, byName['transformer_blocks.0.attn.norm_q.weight'].dtype], ['BF16', 'BF16'], 'what the recipe does not name stays as it was')
    const data = 8 + header.headerSize
    const read = async (name: string) => { const [start, end] = header.offsets[name]; return await reader.read(data + start, end - start) }
    assertEquals(new TextDecoder().decode(await read('transformer_blocks.0.attn.to_q.comfy_quant')), '{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}')
    assertEquals(header.metadata['weightroom.variant'], 'int8-convrot')
    // the converted layer dequantizes and rotates back to the source weight
    const q = new Int8Array((await read('transformer_blocks.0.img_mlp.out.weight')).slice().buffer)
    const scales = new Float32Array((await read('transformer_blocks.0.img_mlp.out.weight_scale')).slice().buffer)
    const back = Float32Array.from(q, (value, index) => value * scales[Math.floor(index / 512)])
    convrotRotate(back, 512, 256)
    const original = floatsOf(bf16(fakeQwen().tensors[3].values), 'BF16')
    for (let index = 0; index < back.length; index++) assert(Math.abs(back[index] - original[index]) <= scales[Math.floor(index / 512)] * 8.2, `value ${index}`)
    assertEquals([...await read('img_in.weight')], [...bf16(fakeQwen().tensors[0].values)], 'copied byte for byte')
  } finally {
    reader.close()
  }

  const again = await library.convert(sourceId, 'int8-convrot', { progress, signal: new AbortController().signal })
  assertEquals(again.id, copy.id, 'one copy per model and recipe')
  assertEquals((await library.variantOf(sourceId, 'int8-convrot'))?.id, copy.id)
  const listed = await library.list({ limit: 10 })
  assertEquals(listed.items.find((item) => item.id === copy.id)?.derivedFrom, { record: sourceId, recipe: 'int8-convrot' })
  assert((await library.conversionProblem(copy.id, 'int8-convrot'))?.includes('converted copy'))
  await assertRejects(() => library.learn(copy.id, { assistant: {} as never, signal: new AbortController().signal }), Error, 'converted copy')

  await library.remove(sourceId, { files: false })
  assertEquals(await library.get(copy.id), null, 'the copy goes with its source')
  assert(!(await stat(join(home, 'store', copy.id)).then(() => true, () => false)), 'and so do its files')
}))

test('a checkpoint\'s loader prefix is kept and still matched; other families and already quantized files are refused with why', () => withLibrary(async ({ library, sourceId }) => {
  const copy = await library.convert(sourceId, 'int8-convrot', { progress, signal: new AbortController().signal })
  assert(copy.links[0].name.endsWith('.int8-convrot.safetensors'))
  assertEquals(await library.conversionProblem(sourceId, 'no-such-recipe'), 'There is no conversion "no-such-recipe".')
  await library.update(sourceId, { overrides: { family: 'sdxl' } })
  assert((await library.conversionProblem(sourceId, 'int8-convrot'))?.includes('no layer map'))
}, 'model.diffusion_model.'))

/** A safetensors file of these tensors, data back to back. */
function file(tensors: { name: string; dtype: string; shape: number[]; data: Uint8Array }[], metadata: Record<string, string> = { format: 'pt' }): Uint8Array {
  const header = safetensorsHeader(tensors.map((tensor) => ({ name: tensor.name, dtype: tensor.dtype, shape: tensor.shape, byteLength: tensor.data.length })), metadata)
  const bytes = new Uint8Array(header.length + tensors.reduce((sum, tensor) => sum + tensor.data.length, 0))
  bytes.set(header)
  let at = header.length
  for (const tensor of tensors) { bytes.set(tensor.data, at); at += tensor.data.length }
  return bytes
}
const text = (value: string) => new TextEncoder().encode(value)
const f32 = (...values: number[]) => new Uint8Array(new Float32Array(values).buffer)
/** fp8 E4M3 bytes cycling through 0.5, -0.25, 0.25, -0.5 (0x30, 0xa8, 0x28, 0xb0). */
const fp8 = (count: number) => Uint8Array.from({ length: count }, (_, index) => [0x30, 0xa8, 0x28, 0xb0][index % 4])

/** A tiny Krea 2 transformer in ComfyUI's scaled fp8 layout: a block layer, a text-fusion layer and a norm, as the community files are. */
function fakeKreaFp8(metadata?: Record<string, string>) {
  const prefix = 'model.diffusion_model.'
  const float8 = text('{"format": "float8_e4m3fn"}')
  return file([
    { name: `${prefix}blocks.0.attn.qknorm.qnorm.scale`, dtype: 'F8_E4M3', shape: [8], data: fp8(8) },
    { name: `${prefix}blocks.0.attn.wq.comfy_quant`, dtype: 'U8', shape: [float8.length], data: float8 },
    { name: `${prefix}blocks.0.attn.wq.input_scale`, dtype: 'F32', shape: [], data: f32(1) },
    { name: `${prefix}blocks.0.attn.wq.weight`, dtype: 'F8_E4M3', shape: [4, 256], data: fp8(1024) },
    { name: `${prefix}blocks.0.attn.wq.weight_scale`, dtype: 'F32', shape: [], data: f32(0.5) },
    { name: `${prefix}txtfusion.layerwise_blocks.0.attn.wq.comfy_quant`, dtype: 'U8', shape: [float8.length], data: float8 },
    { name: `${prefix}txtfusion.layerwise_blocks.0.attn.wq.weight`, dtype: 'F8_E4M3', shape: [2, 256], data: fp8(512) },
    { name: `${prefix}txtfusion.layerwise_blocks.0.attn.wq.weight_scale`, dtype: 'F32', shape: [], data: f32(2) },
  ], metadata)
}

async function withModel(bytes: Uint8Array, family: string, run: (ctx: { home: string; library: Awaited<ReturnType<typeof openLibrary>>; sourceId: string }) => Promise<void>) {
  const home = await mkdtemp(join(tmpdir(), 'weightroom-convert-'))
  try {
    const sourceId = '01JSOURCE0000000000000000B'
    const path = `store/${sourceId}/custom_fp8.safetensors`
    await seedStoreFile(home, path, bytes)
    await seedRecord(home, makeRecord({
      id: sourceId, name: 'Custom fp8', version: 'v1',
      source: { type: 'civitai', modelId: 3, versionId: 4 },
      files: [{ path, name: 'custom_fp8.safetensors', size: bytes.length, sha256: null, role: 'model', format: 'safetensors' }],
      classification: { kind: 'diffusion-model', family, format: 'safetensors', precision: null, confidence: 0.9, claims: [], conflicts: [] },
      links: [{ view: 'comfyui', folder: 'diffusion_models', name: `${family}/custom_fp8.safetensors` }],
    }))
    const library = await openLibrary(home, { create: true })
    await run({ home, library, sourceId })
  } finally {
    await rm(home, { recursive: true, force: true })
  }
}

test('a scaled fp8 Krea 2 model converts: its block layers to INT8 ConvRot from weight × scale, its other fp8 tensors to BF16, its scales dropped', () => withModel(fakeKreaFp8(), 'krea2', async ({ home, library, sourceId }) => {
  assertEquals(await library.conversionProblem(sourceId, 'int8-convrot'), null)
  const copy = await library.convert(sourceId, 'int8-convrot', { progress, signal: new AbortController().signal })
  assertEquals(copy.links[0].name, 'krea2/custom_fp8.int8-convrot.safetensors')
  const reader = await fileReader(join(home, copy.files[0].path))
  try {
    const header = await readSafetensorsHeader(reader)
    const prefix = 'model.diffusion_model.'
    assertEquals(header.tensors.map((tensor) => [tensor.name.slice(prefix.length), tensor.dtype]), [
      ['blocks.0.attn.qknorm.qnorm.scale', 'BF16'],
      ['blocks.0.attn.wq.weight', 'I8'], ['blocks.0.attn.wq.weight_scale', 'F32'], ['blocks.0.attn.wq.comfy_quant', 'U8'],
      ['txtfusion.layerwise_blocks.0.attn.wq.weight', 'BF16'],
    ], 'a norm named "scale" is a weight, not an fp8 scale; input scales and float8 descriptions go')
    const data = 8 + header.headerSize
    const read = async (name: string) => { const [start, end] = header.offsets[prefix + name]; return await reader.read(data + start, end - start) }
    assertEquals(new TextDecoder().decode(await read('blocks.0.attn.wq.comfy_quant')), '{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}')
    assertEquals([...floatsOf(await read('txtfusion.layerwise_blocks.0.attn.wq.weight'), 'BF16')].slice(0, 4), [1, -0.5, 0.5, -1], 'multiplied out by its scale of 2')
    assertEquals([...floatsOf(await read('blocks.0.attn.qknorm.qnorm.scale'), 'BF16')].slice(0, 4), [0.5, -0.25, 0.25, -0.5], 'no scale: read as it is')
    const q = new Int8Array((await read('blocks.0.attn.wq.weight')).slice().buffer)
    const scales = new Float32Array((await read('blocks.0.attn.wq.weight_scale')).slice().buffer)
    const back = Float32Array.from(q, (value, index) => value * scales[Math.floor(index / 256)])
    convrotRotate(back, 256, 256)
    const expected = Float32Array.from(fp8(1024), (byte) => floatsOf(new Uint8Array([byte]), 'F8_E4M3')[0] * 0.5)
    for (let index = 0; index < back.length; index++) assert(Math.abs(back[index] - expected[index]) <= scales[Math.floor(index / 256)] * 8.2, `value ${index}`)
  } finally {
    reader.close()
  }
}))

test('a file already in INT8 runs as it is: the recipe says why instead of converting it again', () => {
  const int8 = text('{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}')
  return withModel(file([
    { name: 'blocks.0.attn.wq.comfy_quant', dtype: 'U8', shape: [int8.length], data: int8 },
    { name: 'blocks.0.attn.wq.weight', dtype: 'I8', shape: [4, 256], data: new Uint8Array(1024) },
    { name: 'blocks.0.attn.wq.weight_scale', dtype: 'F32', shape: [4, 1], data: f32(1, 1, 1, 1) },
  ]), 'krea2', async ({ library, sourceId }) => {
    assert((await library.conversionProblem(sourceId, 'int8-convrot'))?.includes('already quantized'))
  })
})

test('a converted copy drops the metadata that describes the source\'s fp8 storage, which ComfyUI would apply over its INT8 layers', () => withModel(fakeKreaFp8({
  format: 'pt', author: 'someone', _quantization_metadata: '{"format": "fp8", "layers": {}}', quantized_tensor_count: '256', storage: 'FP8', target_format: 'fp8',
}), 'krea2', async ({ home, library, sourceId }) => {
  const copy = await library.convert(sourceId, 'int8-convrot', { progress, signal: new AbortController().signal })
  const reader = await fileReader(join(home, copy.files[0].path))
  try {
    const { metadata } = await readSafetensorsHeader(reader)
    for (const key of ['_quantization_metadata', 'quantized_tensor_count', 'storage', 'target_format']) assert(!(key in metadata), key)
    assertEquals([metadata.author, metadata.format, metadata['weightroom.variant']], ['someone', 'pt', 'int8-convrot'])
  } finally {
    reader.close()
  }
}))
