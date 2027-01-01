import { readFileSync } from 'node:fs'
import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import { fileURLToPath as fromFileUrl } from 'node:url'
import { compareQuantizations, ggufQuantization, hfVariants, namePrecision, selectHfFiles } from '../mod.ts'
import type { HfModel } from '../mod.ts'

const FIXTURES = fromFileUrl(new URL('./fixtures/', import.meta.url))

function entriesOf(file: string) {
  const model = JSON.parse(readFileSync(join(FIXTURES, file), 'utf8')) as HfModel
  return (model.siblings ?? []).map((sibling) => ({ path: sibling.rfilename, size: sibling.size ?? sibling.lfs?.size ?? null }))
}

function treeOf(file: string) {
  const tree = JSON.parse(readFileSync(join(FIXTURES, file), 'utf8')) as { path: string; type: string; size?: number }[]
  return tree.filter((entry) => entry.type === 'file').map((entry) => ({ path: entry.path, size: entry.size ?? null }))
}

test('ggufQuantization: llama.cpp, bartowski and unsloth quant names, split parts and lower case', () => {
  const cases: [string, string | null][] = [
    ['Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf', 'Q8_0'],
    ['UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-00002-of-00003.gguf', 'UD-IQ1_M'],
    ['UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf', 'UD-Q4_K_XL'],
    ['google_gemma-3-1b-it-qat-Q2_K_L.gguf', 'Q2_K_L'],
    ['google_gemma-3-1b-it-qat-IQ3_XXS.gguf', 'IQ3_XXS'],
    ['gemma-3-4b-it-f16.gguf', 'F16'],
    ['BF16/Qwen3.8-Flash-Next-BF16-00001-of-00008.gguf', 'BF16'],
    ['model.Q4_K_M.gguf', 'Q4_K_M'],
    ['qwen-image-2.1-IQ4_NL.gguf', 'IQ4_NL'],
    ['Qwen3.8-Flash-Next.gguf', null],
  ]
  for (const [path, quant] of cases) assertEquals(ggufQuantization(path), quant, path)
  assertEquals(['Q8_0', 'BF16', 'UD-IQ1_M', 'Q4_K_M', 'IQ3_XXS'].sort(compareQuantizations), ['UD-IQ1_M', 'IQ3_XXS', 'Q4_K_M', 'Q8_0', 'BF16'])
})

test('namePrecision: precision tokens in single-file names', () => {
  assertEquals(namePrecision('diffusion_models/qwen_image_2.1_bf16.safetensors'), 'bf16')
  assertEquals(namePrecision('text_encoders/qwen3vl_8b_int8_convrot.safetensors'), 'int8')
  assertEquals(namePrecision('flux1-dev-fp8_e4m3fn.safetensors'), 'fp8_e4m3fn')
  assertEquals(namePrecision('pixel-art-xl.safetensors'), null)
})

test('hfVariants: a split-GGUF repo is one entry per quant with all its parts, the main model first, projectors last', () => {
  // unsloth/Qwen3.8-Flash-Next-GGUF (recorded 2026-10-05): quants in folders, split in parts, MTP draft heads beside them
  const variants = hfVariants(entriesOf('model-gguf-split.json'))
  const main = variants.filter((variant) => variant.group === 'Qwen3.8-Flash-Next')
  assertEquals(variants[0].group, 'Qwen3.8-Flash-Next')
  assertEquals(main.map((variant) => variant.label), [
    'UD-IQ1_M', 'UD-IQ1_S', 'UD-Q2_K_XL', 'UD-IQ3_XXS', 'UD-Q3_K_XL', 'UD-IQ4_XS', 'UD-Q4_K_XL', 'UD-Q5_K_XL', 'UD-Q6_K_XL', 'Q8_0', 'BF16',
  ])
  const q4 = main.find((variant) => variant.label === 'UD-Q4_K_XL')!
  assertEquals(q4.layout, 'split')
  assertEquals(q4.files.length, 4)
  assert(q4.files.every((file) => file.startsWith('UD-Q4_K_XL/')))
  assertEquals(q4.size, 10946624 + 49859583136 + 49376141504 + 12087983520)
  assertEquals(q4.recommended, true, 'the default pick: UD-Q4_K_XL of the main model, not the MTP head\'s Q4_K_M')
  assertEquals(variants.filter((variant) => variant.recommended && variant.role === 'weights').length, 1)
  // the MTP heads are their own groups, not quants of the main model
  assert(variants.some((variant) => variant.group === 'mtp-Qwen3.8-Flash-Next' && variant.label === 'Q4_K_M'))
  const projectors = variants.filter((variant) => variant.role === 'projector')
  assertEquals(projectors.map((variant) => variant.label), ['Projector BF16', 'Projector F16'])
  assertEquals(variants.slice(-2), projectors)
  assertEquals(projectors.find((variant) => variant.label === 'Projector F16')?.recommended, true)
  // the README, the imatrix file and .gitattributes belong to no variant
  const covered = new Set(variants.flatMap((variant) => variant.files))
  assertEquals(covered.has('README.md') || covered.has('imatrix_unsloth.gguf_file') || covered.has('MTP/README.md'), false)
})

test('selectHfFiles: the split-GGUF default is every part of the preferred quant plus one projector', () => {
  const { kind, selected } = selectHfFiles(entriesOf('model-gguf-split.json'))
  assertEquals(kind, 'gguf')
  assertEquals(selected.filter((path) => path.startsWith('UD-Q4_K_XL/')).length, 4)
  assertEquals(selected.filter((path) => path.startsWith('mmproj')), ['mmproj-F16.gguf'])
  assertEquals(selected.some((path) => path.startsWith('MTP/')), false)
})

test('hfVariants: ComfyUI-style single files are one entry each, grouped by folder, precision from the name', () => {
  // Comfy-Org/Qwen-Image-2.1 (recorded 2026-10-05)
  const variants = hfVariants(entriesOf('model-single-files.json'))
  assertEquals(variants.length, 10)
  assert(variants.every((variant) => variant.layout === 'single' && variant.files.length === 1))
  const groups = [...new Set(variants.map((variant) => variant.group))]
  assertEquals(new Set(groups), new Set(['diffusion_models', 'model_patches', 'text_encoders', 'vae']))
  const bf16 = variants.find((variant) => variant.label === 'qwen_image_2.1_bf16.safetensors')!
  assertEquals([bf16.group, bf16.quantization, bf16.size], ['diffusion_models', 'bf16', 14230280616])
  // a repo of separate components has no one default: nothing is picked until the person chooses
  assertEquals(variants.filter((variant) => variant.recommended).length, 0)
  assertEquals(selectHfFiles(entriesOf('model-single-files.json')).selected, [])
})

test('hfVariants: a diffusers pipeline is one entry; sharded components inside it are not models of their own', () => {
  const files = [
    { path: 'model_index.json', size: 400 },
    { path: 'README.md', size: 9000 },
    { path: 'assets/sample.png', size: 900_000 },
    { path: 'transformer/config.json', size: 500 },
    { path: 'transformer/diffusion_pytorch_model.safetensors.index.json', size: 100_000 },
    { path: 'transformer/diffusion_pytorch_model-00001-of-00002.safetensors', size: 5_000_000_000 },
    { path: 'transformer/diffusion_pytorch_model-00002-of-00002.safetensors', size: 4_000_000_000 },
    { path: 'vae/config.json', size: 300 },
    { path: 'vae/diffusion_pytorch_model.safetensors', size: 250_000_000 },
    { path: 'vae/diffusion_pytorch_model.bin', size: 250_000_000 },
  ]
  const variants = hfVariants(files)
  assertEquals(variants.length, 1)
  const [pipeline] = variants
  assertEquals([pipeline.layout, pipeline.label, pipeline.recommended], ['diffusers', 'Diffusers pipeline', true])
  assertEquals(pipeline.files.includes('vae/diffusion_pytorch_model.bin'), false, 'the pickle twin of a safetensors file is dropped')
  assertEquals(pipeline.files.includes('assets/sample.png') || pipeline.files.includes('README.md'), false)
  assertEquals(selectHfFiles(files).kind, 'diffusers', 'the component index no longer passes for a sharded model')
})

test('hfVariants: the recorded diffusers and sharded trees', () => {
  const diffusers = hfVariants(treeOf('tree-diffusers.json'))
  assertEquals(diffusers.map((variant) => variant.layout), ['diffusers'])
  const sharded = hfVariants(treeOf('tree-sharded.json'))
  const model = sharded.find((variant) => variant.layout === 'sharded')!
  assertEquals(model.recommended, true)
  assert(model.files.includes('model.safetensors.index.json') && model.files.includes('config.json'))
  assert(sharded.some((variant) => variant.label === 'joint_head.safetensors' && !variant.recommended))
})
