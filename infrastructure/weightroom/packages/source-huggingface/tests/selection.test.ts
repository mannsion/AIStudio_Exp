import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { selectHfFiles } from '../mod.ts'

test('selectHfFiles: a pure diffusers repo (only subfolder weights + model_index.json) selects the whole repo, unchanged', () => {
  const files = [
    { path: 'model_index.json', size: 100 },
    { path: 'unet/config.json', size: 200 },
    { path: 'unet/diffusion_pytorch_model.safetensors', size: 1_000_000 },
    { path: 'vae/config.json', size: 100 },
    { path: 'vae/diffusion_pytorch_model.safetensors', size: 500_000 },
    { path: 'README.md', size: 300 },
  ]
  const result = selectHfFiles(files)
  assertEquals(result.kind, 'diffusers')
  assertEquals(result.selected.sort(), files.map((f) => f.path).sort())
})

// --- Real-world root-vs-diffusers-component ambiguity (stabilityai/sdxl-vae,
// stabilityai/stable-diffusion-xl-base-1.0, madebyollin/sdxl-vae-fp16-fix — live layouts/sizes
// recorded 2026-10-05) — a target like ComfyUI wants the single root file, not the diffusers copy
// or the whole multi-GB pipeline folder. ------------------------------------------------------

test('selectHfFiles: stabilityai/sdxl-vae — a root VAE file plus its own diffusers-component duplicate picks the root file', () => {
  const files = [
    { path: '.gitattributes', size: 1649 },
    { path: 'README.md', size: 2000 },
    { path: 'config.json', size: 551 },
    { path: 'diffusion_pytorch_model.bin', size: 334643276 },
    { path: 'diffusion_pytorch_model.safetensors', size: 334641190 },
    { path: 'sdxl_vae.safetensors', size: 334641162 },
  ]
  const result = selectHfFiles(files)
  assertEquals(result.kind, 'single')
  assertEquals(result.selected, ['sdxl_vae.safetensors'])
})

test('selectHfFiles: stabilityai/stable-diffusion-xl-base-1.0 — a diffusers pipeline with root checkpoints picks the base checkpoint, not the whole folder', () => {
  const files = [
    { path: 'model_index.json', size: 609 },
    { path: 'LICENSE.md', size: 15000 },
    { path: 'sd_xl_base_1.0.safetensors', size: 6938078334 },
    { path: 'sd_xl_base_1.0_0.9vae.safetensors', size: 6938078334 }, // same size as the base — a real tie
    { path: 'sd_xl_offset_example-lora_1.0.safetensors', size: 49553604 },
    { path: 'text_encoder/config.json', size: 600 },
    { path: 'text_encoder/model.safetensors', size: 246144152 },
    { path: 'unet/config.json', size: 1700 },
    { path: 'unet/diffusion_pytorch_model.safetensors', size: 5135149760 },
    { path: 'vae/config.json', size: 600 },
    { path: 'vae/diffusion_pytorch_model.safetensors', size: 334641162 },
  ]
  const result = selectHfFiles(files)
  assertEquals(result.kind, 'single')
  // tied on size with '..._0.9vae.safetensors' — the shorter name wins, deterministically
  assertEquals(result.selected, ['sd_xl_base_1.0.safetensors'])
})

test('selectHfFiles: madebyollin/sdxl-vae-fp16-fix — two equal-sized root aliases plus a diffusers duplicate', () => {
  const files = [
    { path: '.gitattributes', size: 1688 },
    { path: 'README.md', size: 3143 },
    { path: 'config.json', size: 631 },
    { path: 'diffusion_pytorch_model.bin', size: 334712113 },
    { path: 'diffusion_pytorch_model.safetensors', size: 334643238 },
    { path: 'images/fix-fp16.png', size: 1567575 },
    { path: 'sdxl.vae.safetensors', size: 334641162 },
    { path: 'sdxl_vae.safetensors', size: 334641162 },
  ]
  const result = selectHfFiles(files)
  assertEquals(result.kind, 'single')
  // the two root aliases tie on size and name length — '.' sorts before '_', so it wins; either
  // one is the same bytes in practice, but the choice must be deterministic
  assertEquals(result.selected, ['sdxl.vae.safetensors'])
})

test('selectHfFiles: a stray root .safetensors next to a sharded index does not hijack the sharded selection', () => {
  // this is the Cloudflare/clef shape (see tests/fixtures): a 12-shard LLM plus an unrelated small
  // standalone safetensors file at the root — the sharded-index signal must still win.
  const files = [
    { path: 'config.json', size: 3688 },
    { path: 'joint_head.safetensors', size: 256125024 },
    { path: 'joint_head_config.json', size: 119 },
    { path: 'model.safetensors.index.json', size: 111110 },
    { path: 'model-00001-of-00002.safetensors', size: 2542796928 },
    { path: 'model-00002-of-00002.safetensors', size: 2789094896 },
  ]
  const result = selectHfFiles(files)
  assertEquals(result.kind, 'sharded-safetensors')
  const selected = new Set(result.selected)
  assertEquals(selected.has('model.safetensors.index.json'), true)
  assertEquals(selected.has('joint_head.safetensors'), false)
})

test('selectHfFiles: diffusers drops a pickle/bin duplicate when a safetensors sibling exists', () => {
  const files = [
    { path: 'model_index.json', size: 100 },
    { path: 'unet/config.json', size: 200 },
    { path: 'unet/diffusion_pytorch_model.safetensors', size: 1_000_000 },
    { path: 'unet/diffusion_pytorch_model.bin', size: 1_000_000 }, // duplicate, should be dropped
    { path: 'vae/config.json', size: 100 },
    { path: 'vae/diffusion_pytorch_model.bin', size: 500_000 }, // no safetensors sibling — kept
  ]
  const result = selectHfFiles(files)
  assertEquals(result.kind, 'diffusers')
  const selected = new Set(result.selected)
  assertEquals(selected.has('unet/diffusion_pytorch_model.safetensors'), true)
  assertEquals(selected.has('unet/diffusion_pytorch_model.bin'), false)
  assertEquals(selected.has('vae/diffusion_pytorch_model.bin'), true)
})

test('selectHfFiles: a sharded safetensors repo selects the index, its shards, and small sidecars — not the whole repo', () => {
  const files = [
    { path: '.gitattributes', size: 100 },
    { path: 'README.md', size: 300 },
    { path: 'config.json', size: 500 },
    { path: 'tokenizer.json', size: 20_000_000 },
    { path: 'model.safetensors.index.json', size: 111_110 },
    { path: 'model-00001-of-00002.safetensors', size: 2_000_000_000 },
    { path: 'model-00002-of-00002.safetensors', size: 2_000_000_000 },
    { path: 'joint_head.safetensors', size: 256_000_000 }, // a separate artifact, not an index shard
    { path: 'joint_head_config.json', size: 100 },
  ]
  const result = selectHfFiles(files)
  assertEquals(result.kind, 'sharded-safetensors')
  const selected = new Set(result.selected)
  assertEquals(selected.has('model.safetensors.index.json'), true)
  assertEquals(selected.has('model-00001-of-00002.safetensors'), true)
  assertEquals(selected.has('model-00002-of-00002.safetensors'), true)
  assertEquals(selected.has('config.json'), true)
  assertEquals(selected.has('tokenizer.json'), true)
  assertEquals(selected.has('joint_head.safetensors'), false) // not referenced by the index — excluded
  assertEquals(selected.has('README.md'), false)
  assertEquals(selected.has('.gitattributes'), false)
})

test('selectHfFiles: GGUF repo prefers Q4_K_M, then Q5_K_M, then Q8_0, else the smallest', () => {
  const withQ4 = selectHfFiles([
    { path: 'model-Q4_K_M.gguf', size: 500 },
    { path: 'model-Q8_0.gguf', size: 900 },
    { path: 'model-bf16.gguf', size: 2000 },
  ])
  assertEquals(withQ4.kind, 'gguf')
  assertEquals(withQ4.selected, ['model-Q4_K_M.gguf'])

  const withoutQ4 = selectHfFiles([
    { path: 'model-Q5_K_M.gguf', size: 600 },
    { path: 'model-Q8_0.gguf', size: 900 },
  ])
  assertEquals(withoutQ4.selected, ['model-Q5_K_M.gguf'])

  const smallestOnly = selectHfFiles([
    { path: 'model-IQ3_XS.gguf', size: 400 },
    { path: 'model-bf16.gguf', size: 2000 },
  ])
  assertEquals(smallestOnly.selected, ['model-IQ3_XS.gguf'])
})

test('selectHfFiles: GGUF repo includes mmproj alongside the chosen quant', () => {
  const result = selectHfFiles([
    { path: 'model-Q4_K_M.gguf', size: 500 },
    { path: 'model-Q8_0.gguf', size: 900 },
    { path: 'mmproj-model-f16.gguf', size: 300 },
  ])
  assertEquals(result.kind, 'gguf')
  assertEquals(new Set(result.selected), new Set(['model-Q4_K_M.gguf', 'mmproj-model-f16.gguf']))
})

test('selectHfFiles: a single root .safetensors file (a LoRA) is the whole selection', () => {
  const result = selectHfFiles([
    { path: '.gitattributes', size: 10 },
    { path: 'README.md', size: 20 },
    { path: 'pixel-art-xl.safetensors', size: 170_000_000 },
  ])
  assertEquals(result.kind, 'single')
  assertEquals(result.selected, ['pixel-art-xl.safetensors'])
})

test('selectHfFiles: several root safetensors files with no other signal pick the largest, deterministically', () => {
  const result = selectHfFiles([
    { path: 'a.safetensors', size: 10 },
    { path: 'b.safetensors', size: 20 },
  ])
  assertEquals(result.kind, 'single')
  assertEquals(result.selected, ['b.safetensors'])
})

test('selectHfFiles: a tie on size falls back to the shortest name, then lexicographic order', () => {
  const result = selectHfFiles([
    { path: 'sdxl.vae.safetensors', size: 334_641_162 },
    { path: 'sdxl_vae.safetensors', size: 334_641_162 },
  ])
  assertEquals(result.selected, ['sdxl.vae.safetensors']) // same size, same length — '.' < '_'
})

test('selectHfFiles: nothing recognizable selects nothing', () => {
  const result = selectHfFiles([{ path: 'README.md', size: 10 }, { path: 'config.json', size: 10 }])
  assertEquals(result.kind, 'none')
  assertEquals(result.selected, [])
})
