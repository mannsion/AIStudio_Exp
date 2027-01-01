import { mkdir, writeFile } from 'node:fs/promises'
/**
 * Dev tool (not part of the test suite itself): reads ONLY the header of a representative set of
 * real files under `/data/aimodels` — one safetensors header (8-byte length + JSON) or one GGUF
 * KV/tensor-info block per kind/family combination the signatures in `../../src/signatures.ts`
 * were derived from — and writes compact fixtures to `../fixtures/`.
 *
 * Trimming: a real checkpoint can have 2000+ tensors that only differ by a repeated block index
 * (`transformer_blocks.0…47`). Every signature in this package keys off the **normalized**
 * pattern (`transformer_blocks.N.attn.to_q.weight`), so keeping up to 3 raw tensors per
 * normalized pattern preserves full signature-matching fidelity (every unique shape/dtype/prefix
 * combination survives) and still shrinks e.g. the 2526-tensor Illustrious checkpoint header down
 * to a few hundred entries. `data_offsets` are dropped — nothing downstream reads tensor data.
 * This means a fixture's precision *shares* are a trimmed sample, not the real file's exact
 * weighted distribution — tests should assert `dominant`/`mixed`/`scaled`/`quantization`, not
 * exact percentages.
 *
 * Never modifies, moves, or writes anything under `/data/aimodels`; never reads past a header.
 * Run with: `bun run packages/formats/tests/tools/gen-fixtures.ts`
 */

import { fileReader } from '../../file.ts'
import { readGgufMetadata, readSafetensorsHeader } from '../../mod.ts'
import { normalizeTensorName } from '../../src/signatures.ts'

const LIBRARY_ROOT = '/data/aimodels'
const FIXTURES_DIR = new URL('../fixtures/', import.meta.url)

const SAFETENSORS_FILES: { slug: string; path: string }[] = [
  { slug: 'sdxl-checkpoint-illustrious', path: 'checkpoints/sdxl/illustrious/hassakuXLIllustrious_v34.safetensors' },
  { slug: 'sdxl-checkpoint-pony', path: 'checkpoints/sdxl/pony/autismmixSDXL_autismmixPony.safetensors' },
  { slug: 'krea2-checkpoint', path: 'checkpoints/sdxl/krea2/gonzalomoKrea2_v30.safetensors' },
  { slug: 'flux1-dev-checkpoint', path: 'checkpoints/flux1.d/picpongPrime_V1_full_bf16.safetensors' },
  { slug: 'flux1-kontext-scaled-fp8', path: 'diffusion_models/flux1-dev-kontext_fp8_scaled.safetensors' },
  { slug: 'chroma-checkpoint', path: 'checkpoints/chroma/catCollar_v10Bf16.safetensors' },
  { slug: 'chroma-nf4', path: 'checkpoints/chroma/cocoamixChroma_v08_diffusers-chroma-transformer_bnb4-nf4.safetensors' },
  { slug: 'qwen-image-2.1-diffusion-model', path: 'diffusion_models/qwen_image_2.1_bf16.safetensors' },
  { slug: 'qwen-image-edit-checkpoint-scaled-fp8', path: 'checkpoints/qwen-edit/qwnImageEdit_v16Fp8Scaled.safetensors' },
  { slug: 'svd-checkpoint', path: 'checkpoints/svd/svd_xt.safetensors' },
  { slug: 'hunyuan3d-dit', path: 'diffusion_models/hunyuan3d-dit-v2-mv-fp16.safetensors' },
  { slug: 'wan-diffusion-model-scaled-fp8', path: 'unet/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors' },
  { slug: 'qwen-image-2.1-lora', path: 'loras/qwen-image-2.1-consistency.safetensors' },
  { slug: 'qwen-image-edit-lora-lightning-bare-kohya', path: 'loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors' },
  { slug: 'qwen-image-edit-lora-diffusers-prefix', path: 'loras/qwen-image-edit-2511-multiple-angles-lora.safetensors' },
  { slug: 'flux1-kontext-lora-dual-stream', path: 'loras/flux/kontext/LORA_flux_kontext_depth_reference_cotrol.safetensors' },
  { slug: 'flux1-lora-kohya', path: 'loras/aidmaNSFWunlock-FLUX-V0.2.safetensors' },
  { slug: 'qwen-image-edit-lora-no-path-hint', path: 'loras/2511-AnyPose-base-000006250.safetensors' },
  { slug: 'sdxl-vae', path: 'vae/sdxl_vae.safetensors' },
  { slug: 'flux1-vae', path: 'vae/ae_flux1_vae_raw_fp32.safetensors' },
  { slug: 'wan-vae', path: 'vae/wan_2.1_vae.safetensors' },
  { slug: 'qwen-image-2.1-vae', path: 'vae/qwen_image_2.1_vae_bf16.safetensors' },
  { slug: 'sdxl-controlnet-union', path: 'controlnet/controlnet-union-sdxl-promax.safetensors' },
  { slug: 'sdxl-controlnet-illustrious-tile', path: 'controlnet/illustriousXL_tile_v2.5.safetensors' },
  { slug: 'ipadapter', path: 'ipadapter/noobIPAMARK1_mark1.safetensors' },
  { slug: 'upscaler', path: 'upscale_models/4xNomos8k_atd_jpg.safetensors' },
  { slug: 'clip-l-text-encoder', path: 'text_encoders/clip_l.safetensors' },
  { slug: 't5-xxl-text-encoder', path: 'text_encoders/t5xxl_fp16.safetensors' },
  { slug: 'qwen2.5-vl-text-encoder', path: 'text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors' },
  { slug: 'qwen3vl-text-encoder', path: 'text_encoders/qwen3vl_8b_bf16.safetensors' },
  { slug: 'clip-vision-bigg', path: 'clip_vision/CLIP-ViT-bigG-14-laion2B-39B-b160k.safetensors' },
]

const GGUF_FILES: { slug: string; path: string }[] = [
  { slug: 'wan-gguf-q8', path: 'unet/wan22EnhancedNSFWSVICamera_nsfwFASTMOVEV2Q8H.gguf' },
]

const MAX_PER_PATTERN = 3

function trimTensors<T extends { name: string }>(tensors: T[]): T[] {
  const counts = new Map<string, number>()
  const kept: T[] = []
  for (const t of tensors) {
    const pattern = normalizeTensorName(t.name)
    const n = counts.get(pattern) ?? 0
    if (n < MAX_PER_PATTERN) {
      kept.push(t)
      counts.set(pattern, n + 1)
    }
  }
  return kept
}

function bigintSafeReplacer(_key: string, value: unknown): unknown {
  return typeof value === 'bigint' ? (value <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(value) : value.toString()) : value
}

async function genSafetensorsFixture(slug: string, relPath: string): Promise<number> {
  const abs = `${LIBRARY_ROOT}/${relPath}`
  const reader = await fileReader(abs)
  try {
    const header = await readSafetensorsHeader(reader)
    const fixture = {
      sourcePath: relPath,
      format: 'safetensors' as const,
      metadata: scrubMetadata(header.metadata),
      tensorCountReal: header.tensors.length,
      tensors: trimTensors(header.tensors),
    }
    const json = JSON.stringify(fixture, bigintSafeReplacer, 2)
    const outPath = new URL(`${slug}.json`, FIXTURES_DIR)
    await writeFile(outPath, json, 'utf8')
    return json.length
  } finally {
    reader.close()
  }
}

async function genGgufFixture(slug: string, relPath: string): Promise<number> {
  const abs = `${LIBRARY_ROOT}/${relPath}`
  const reader = await fileReader(abs)
  try {
    const meta = await readGgufMetadata(reader)
    const fixture = {
      sourcePath: relPath,
      format: 'gguf' as const,
      version: meta.version,
      tensorCountReal: meta.tensorCount,
      kv: meta.kv,
      tensors: meta.tensors ? trimTensors(meta.tensors) : undefined,
    }
    const json = JSON.stringify(fixture, bigintSafeReplacer, 2)
    const outPath = new URL(`${slug}.json`, FIXTURES_DIR)
    await writeFile(outPath, json, 'utf8')
    return json.length
  } finally {
    reader.close()
  }
}

async function main() {
  await mkdir(FIXTURES_DIR, { recursive: true })
  let total = 0
  const results: { slug: string; bytes: number }[] = []

  for (const { slug, path } of SAFETENSORS_FILES) {
    try {
      const bytes = await genSafetensorsFixture(slug, path)
      total += bytes
      results.push({ slug, bytes })
    } catch (e) {
      console.error(`FAILED ${slug} (${path}): ${(e as Error).message}`)
    }
  }
  for (const { slug, path } of GGUF_FILES) {
    try {
      const bytes = await genGgufFixture(slug, path)
      total += bytes
      results.push({ slug, bytes })
    } catch (e) {
      console.error(`FAILED ${slug} (${path}): ${(e as Error).message}`)
    }
  }

  results.sort((a, b) => b.bytes - a.bytes)
  for (const { slug, bytes } of results) console.log(`${(bytes / 1024).toFixed(1).padStart(8)} KiB  ${slug}`)
  console.log(`\n${results.length} fixtures, ${(total / 1024 / 1024).toFixed(2)} MiB total`)
}

await main()

/**
 * Fixtures keep metadata keys and short values (base model, architecture markers) but never the
 * original creators' free text: embedded ComfyUI workflows/prompts, training tag lists and dataset
 * paths, or any local path.
 */
const SCRUB_KEYS = new Set(['workflow', 'prompt', 'ss_tag_frequency', 'ss_datasets', 'ss_dataset_dirs', 'ss_reg_dataset_dirs', 'ss_bucket_info', 'ss_training_comment', 'ss_sd_model_name', 'ss_output_name', 'modelspec.description', 'modelspec.author', 'modelspec.thumbnail'])
const LOCAL_PATH = /(\/home\/[^"\s]*|\/Users\/[^"\s]*|[A-Za-z]:\\Users\\[^"\s]*)/g

function scrubMetadata(metadata: Record<string, string>): Record<string, string> {
  return Object.fromEntries(Object.entries(metadata).map(([key, value]) =>
    SCRUB_KEYS.has(key) || value.length > 300 ? [key, `<omitted: ${value.length} chars>`] : [key, value.replace(LOCAL_PATH, '<path>')]))
}
