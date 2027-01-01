import { test } from 'bun:test'
import { assert, assertEquals, assertThrows } from '@weightroom/core/test-assert'
import { parseManifest } from '../manifest.ts'

test('parseManifest: "as" splits into link.folder/link.name, view defaults to comfyui', () => {
  const items = parseManifest({
    models: [{ ref: 'hf:Qwen/Qwen-Image-2.1', as: 'diffusion_models/qwen_image_2.1_bf16.safetensors' }],
  })
  assertEquals(items, [{
    ref: 'hf:Qwen/Qwen-Image-2.1',
    link: { view: 'comfyui', folder: 'diffusion_models', name: 'qwen_image_2.1_bf16.safetensors' },
  }])
})

test('parseManifest: a top-level "view" applies to every item; "folder"/"unsafe" map to asFolder/allowUnsafe', () => {
  const items = parseManifest({
    view: 'llm',
    models: [{ ref: 'hf:Qwen/Qwen3.8-Flash-Next-GGUF', as: 'qwen3.8-flash-next/model.gguf', folder: true, unsafe: true, sha256: 'a'.repeat(64), title: 'Flash Next' }],
  })
  assertEquals(items, [{
    ref: 'hf:Qwen/Qwen3.8-Flash-Next-GGUF',
    link: { view: 'llm', folder: 'qwen3.8-flash-next', name: 'model.gguf' },
    asFolder: true,
    sha256: 'a'.repeat(64),
    allowUnsafe: true,
    title: 'Flash Next',
  }])
})

test('parseManifest: "files" (incl. a trailing-/ folder entry) and "exclude" pass through untouched', () => {
  const items = parseManifest({
    models: [{
      ref: 'hf:tencent/Hunyuan3D-2',
      as: 'diffusers/hunyuan3d-paint-v2-0',
      folder: true,
      files: ['hunyuan3d-paint-v2-0/'],
      exclude: ['*/unet/diffusion_pytorch_model.bin'],
    }],
  })
  assertEquals(items[0].files, ['hunyuan3d-paint-v2-0/'])
  assertEquals(items[0].exclude, ['*/unet/diffusion_pytorch_model.bin'])
})

test('parseManifest: a ref-less item is allowed when sha256 is given (dryRun-only check, e.g. a local conversion output)', () => {
  const items = parseManifest({ models: [{ as: 'other/converted.safetensors', sha256: 'b'.repeat(64) }] })
  assertEquals(items, [{ link: { view: 'comfyui', folder: 'other', name: 'converted.safetensors' }, sha256: 'b'.repeat(64) }])
})

test('parseManifest: rejects a missing "models", a bad "view", a malformed "as", and an item with neither ref nor sha256', () => {
  assertThrows(() => parseManifest({}), Error, 'models')
  assertThrows(() => parseManifest({ models: [] }), Error, 'models')
  assertThrows(() => parseManifest({ view: 'strata', models: [{ ref: 'hf:x/y', as: 'a/b' }] }), Error, 'view')
  assertThrows(() => parseManifest({ models: [{ ref: 'hf:x/y', as: 'no-slash' }] }), Error, 'as')
  assertThrows(() => parseManifest({ models: [{ ref: 'hf:x/y', as: 'folder/' }] }), Error, 'as')
  assertThrows(() => parseManifest({ models: [{ as: 'folder/name' }] }), Error, 'needs')
})

test('parseManifest: "files"/"exclude" must be string arrays', () => {
  assertThrows(() => parseManifest({ models: [{ ref: 'hf:x/y', as: 'a/b', files: 'not-an-array' }] }), Error, 'files')
  assertThrows(() => parseManifest({ models: [{ ref: 'hf:x/y', as: 'a/b', exclude: [1, 2] }] }), Error, 'exclude')
})

test('parseManifest: several models in one manifest each parse independently', () => {
  const items = parseManifest({
    models: [
      { ref: 'hf:Qwen/Qwen-Image-2.1', as: 'diffusion_models/qwen_image_2.1_bf16.safetensors' },
      { ref: 'civitai:1@2', as: 'loras/style.safetensors', sha256: 'c'.repeat(64) },
    ],
  })
  assertEquals(items.length, 2)
  assert(items[1].sha256)
})
