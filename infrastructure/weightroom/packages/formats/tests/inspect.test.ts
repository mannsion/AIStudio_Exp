import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { inspect } from '../mod.ts'
import { buildGgufBytes, buildSafetensorsBytes, loadGgufFixture, loadSafetensorsFixture, memReader } from './helpers.ts'
import { classify } from '../../core/src/classify.ts'
import { claimsFromPath } from '../../core/src/path-claims.ts'
import type { Claim } from '../../core/src/types.ts'

async function inspectSafetensorsFixture(slug: string) {
  const fixture = await loadSafetensorsFixture(slug)
  return { fixture, inspection: await inspect(memReader(buildSafetensorsBytes(fixture))) }
}

async function inspectGgufFixture(slug: string) {
  const fixture = await loadGgufFixture(slug)
  return { fixture, inspection: await inspect(memReader(buildGgufBytes(fixture))) }
}

function claimValues(claims: Claim[], attr: string): string[] {
  return claims.filter((c) => c.attr === attr).map((c) => c.value)
}

test('inspect: sdxl checkpoint (Illustrious) — kind + family signature, mixed fp16/bf16', async () => {
  const { inspection } = await inspectSafetensorsFixture('sdxl-checkpoint-illustrious')
  assertEquals(inspection.format, 'safetensors')
  assertEquals(inspection.kind, 'checkpoint')
  assert(claimValues(inspection.claims, 'family').includes('sdxl'))
  assert(inspection.precision)
  assertEquals(inspection.precision!.dominant, 'fp16')
  assertEquals(inspection.precision!.mixed, true) // 12 BF16 diffusion-schedule buffers alongside F16 weights
})

test('inspect: sdxl checkpoint (Pony) — tensor signature and modelspec.architecture agree on sdxl', async () => {
  const { inspection } = await inspectSafetensorsFixture('sdxl-checkpoint-pony')
  assertEquals(inspection.kind, 'checkpoint')
  const families = claimValues(inspection.claims, 'family')
  assert(families.includes('sdxl'))
  assert(inspection.claims.some((c) => c.from.startsWith('metadata:modelspec.architecture')))
  assertEquals(inspection.precision!.dominant, 'fp16')
  assertEquals(inspection.precision!.mixed, false)
})

test('inspect: Krea 2 — own architecture, not sdxl (real tensor evidence)', async () => {
  const { inspection } = await inspectSafetensorsFixture('krea2-checkpoint')
  assertEquals(inspection.kind, 'diffusion-model')
  assert(claimValues(inspection.claims, 'family').includes('krea2'))
  assert(!claimValues(inspection.claims, 'family').includes('sdxl'))
})

test('inspect: Flux.1 dev checkpoint — generic flux1 from tensors, flux1-dev from metadata', async () => {
  const { inspection } = await inspectSafetensorsFixture('flux1-dev-checkpoint')
  assertEquals(inspection.kind, 'diffusion-model') // tensor-only: no vae/encoder bundled despite living in checkpoints/
  const families = claimValues(inspection.claims, 'family')
  assert(families.includes('flux1')) // from the double_blocks/single_blocks signature
  assert(families.includes('flux1-dev')) // from modelspec.architecture: "flux-1-dev"
})

test('inspect: Flux.1 dev checkpoint — modelspec.resolution gives a size claim', async () => {
  const { inspection } = await inspectSafetensorsFixture('flux1-dev-checkpoint')
  const sizeClaim = inspection.claims.find((c) => c.attr === 'size')
  assertEquals(sizeClaim?.value, '1024x1024')
  assert(sizeClaim?.from.startsWith('metadata:modelspec.resolution='))
})

test('inspect: a checkpoint-layout file with only the denoiser is a diffusion model, its DiT read past the prefix', async () => {
  // Civitai's fp8 Flux/Krea 2 "Checkpoint" files: every tensor under model.diffusion_model., no VAE, no text encoder
  const bytes = buildSafetensorsBytes({ metadata: {}, tensors: [
    { name: 'model.diffusion_model.double_blocks.0.img_attn.qkv.weight', dtype: 'F8_E4M3', shape: [9216, 3072] },
    { name: 'model.diffusion_model.single_blocks.0.linear1.weight', dtype: 'F8_E4M3', shape: [21504, 3072] },
    { name: 'scaled_fp8', dtype: 'F8_E4M3', shape: [0] },
  ] })
  const inspection = await inspect(memReader(bytes))
  const result = classify([{ attr: 'kind', value: 'checkpoint', from: 'civitai.type', weight: 0.9 }, { attr: 'kind', value: 'checkpoint', from: 'source.kind', weight: 0.7 }, ...inspection.claims])
  assertEquals(result.kind, 'diffusion-model')
  assert(claimValues(inspection.claims, 'family').includes('flux1'))
})

test('inspect: a bare Krea 2 DiT (own block names, no checkpoint parts) is a diffusion model whatever its source calls it', async () => {
  // Civitai's LUSTIFY! Krea 2 "Checkpoint": fp8 blocks.* and txtfusion.* at the top level, no VAE, no text encoder
  const bytes = buildSafetensorsBytes({ metadata: {}, tensors: [
    { name: 'blocks.0.attn.qknorm.qnorm.scale', dtype: 'F8_E4M3', shape: [128] },
    { name: 'blocks.0.attn.wq.weight', dtype: 'F8_E4M3', shape: [3072, 3072] },
    { name: 'txtfusion.layerwise_blocks.0.attn.wq.weight', dtype: 'F8_E4M3', shape: [3072, 3072] },
  ] })
  const inspection = await inspect(memReader(bytes))
  const result = classify([{ attr: 'kind', value: 'checkpoint', from: 'civitai.type', weight: 0.9 }, { attr: 'kind', value: 'checkpoint', from: 'source.kind', weight: 0.7 }, ...inspection.claims])
  assertEquals(result.kind, 'diffusion-model')
  assertEquals(result.family, 'krea2')
})

test('inspect: a Krea 2 denoiser in checkpoint layout is still read past the prefix', async () => {
  const bytes = buildSafetensorsBytes({ metadata: {}, tensors: [
    { name: 'model.diffusion_model.blocks.0.attn.qknorm.qnorm.scale', dtype: 'F8_E4M3', shape: [128] },
    { name: 'model.diffusion_model.txtfusion.layerwise_blocks.0.attn.wq.weight', dtype: 'F8_E4M3', shape: [3072, 3072] },
  ] })
  const claims = (await inspect(memReader(bytes))).claims
  assert(claims.some((c) => c.from === 'signature:krea2-dit' && c.value === 'krea2') && claims.some((c) => c.from === 'signature:denoiser-only'))
})

test('inspect: Flux.1 Kontext (fp8 scaled) — ComfyUI scaled-fp8 detected, generic flux1 family only', async () => {
  const { inspection } = await inspectSafetensorsFixture('flux1-kontext-scaled-fp8')
  assertEquals(inspection.kind, 'diffusion-model')
  assert(claimValues(inspection.claims, 'family').includes('flux1'))
  // no "flux1-kontext" claim from the signature — identical tensor schema to plain Flux.1 dev
  assert(!claimValues(inspection.claims, 'family').includes('flux1-kontext'))
  assertEquals(inspection.precision!.scaled, true)
  assertEquals(inspection.precision!.mixed, true)
})

test('inspect: Chroma — distilled_guidance_layer is the distinguishing signature from plain Flux.1', async () => {
  const { inspection } = await inspectSafetensorsFixture('chroma-checkpoint')
  assertEquals(inspection.kind, 'diffusion-model')
  assert(claimValues(inspection.claims, 'family').includes('chroma'))
  assert(!claimValues(inspection.claims, 'family').includes('flux1')) // flux1-dit signature explicitly excludes this case
  assertEquals(inspection.precision!.dominant, 'bf16')
  assertEquals(inspection.precision!.mixed, false)
})

test('inspect: Chroma NF4 — bitsandbytes nf4 sidecar detected, sidecars excluded from the shares', async () => {
  const { inspection } = await inspectSafetensorsFixture('chroma-nf4')
  assert(claimValues(inspection.claims, 'family').includes('chroma'))
  assert('nf4' in inspection.precision!.shares)
  assert(!('uint8' in inspection.precision!.shares), 'raw U8 label should not leak through for nf4-paired tensors')
})

test('inspect: Qwen-Image 2.1 diffusion model — generic qwen-image family, no edit markers', async () => {
  const { inspection } = await inspectSafetensorsFixture('qwen-image-2.1-diffusion-model')
  assertEquals(inspection.kind, 'diffusion-model')
  assert(claimValues(inspection.claims, 'family').includes('qwen-image'))
  assert(!claimValues(inspection.claims, 'family').includes('qwen-image-edit'))
  assertEquals(inspection.precision!.dominant, 'bf16')
})

test('inspect: Qwen-Image Edit checkpoint (fp8 scaled) — dual-stream add_q_proj/img_mod signature', async () => {
  const { inspection } = await inspectSafetensorsFixture('qwen-image-edit-checkpoint-scaled-fp8')
  assertEquals(inspection.kind, 'diffusion-model')
  assert(claimValues(inspection.claims, 'family').includes('qwen-image-edit'))
  assertEquals(inspection.precision!.scaled, true)
  assertEquals(inspection.precision!.mixed, true)
})

test('inspect: SVD checkpoint — open_clip conditioner signature', async () => {
  const { inspection } = await inspectSafetensorsFixture('svd-checkpoint')
  assertEquals(inspection.kind, 'checkpoint')
  assert(claimValues(inspection.claims, 'family').includes('svd'))
})

test('inspect: Hunyuan3D DiT — Flux-shaped blocks nested under "model.", bundled conditioner+vae', async () => {
  const { inspection } = await inspectSafetensorsFixture('hunyuan3d-dit')
  assertEquals(inspection.kind, 'diffusion-model')
  assert(claimValues(inspection.claims, 'family').includes('hunyuan3d'))
})

test('inspect: Wan diffusion model (safetensors, fp8 scaled)', async () => {
  const { inspection } = await inspectSafetensorsFixture('wan-diffusion-model-scaled-fp8')
  assertEquals(inspection.kind, 'diffusion-model')
  assert(claimValues(inspection.claims, 'family').includes('wan'))
  assertEquals(inspection.precision!.scaled, true)
})

test('inspect: Wan GGUF — general.architecture="wan" drives both kind and family at weight 0.95', async () => {
  const { inspection } = await inspectGgufFixture('wan-gguf-q8')
  assertEquals(inspection.format, 'gguf')
  assertEquals(inspection.kind, 'diffusion-model') // wan's modality is 'video', not 'text' — not "llm"
  const familyClaim = inspection.claims.find((c) => c.attr === 'family' && c.value === 'wan')
  assert(familyClaim)
  assertEquals(familyClaim!.weight, 0.95)
  assertEquals(inspection.gguf?.architecture, 'wan')
  assertEquals(inspection.gguf?.fileType, 'Q8_0')
  assertEquals(inspection.precision?.quantization, 'Q8_0')
})

test('inspect: Krea 2 GGUF (Muse V4.0 Q2_K) — its tensors make it a krea2 diffusion model, whatever general.architecture says', async () => {
  const { inspection } = await inspectGgufFixture('krea2-gguf-q2k')
  assertEquals(inspection.gguf?.architecture, 'qwen_image') // the header's own label is wrong
  assertEquals(inspection.kind, 'diffusion-model')
  assert(inspection.claims.some((c) => c.from === 'signature:krea2-dit' && c.value === 'krea2'))
  assert(inspection.claims.some((c) => c.from === 'signature:denoiser-only'))
  // Civitai lists it as a Checkpoint; the bare denoiser still loads from diffusion_models/ (UnetLoaderGGUF)
  const civitai: Claim[] = [{ attr: 'kind', value: 'checkpoint', from: 'civitai.type', weight: 0.9 }, { attr: 'family', value: 'krea2', from: 'civitai.baseModel', weight: 0.8 }]
  const c = classify([...inspection.claims, ...civitai], { format: inspection.format })
  assertEquals(c.kind, 'diffusion-model')
  assertEquals(c.family, 'krea2')
})

// --- LoRAs ---------------------------------------------------------------------------------

test('inspect: Qwen-Image 2.1 LoRA — diffusion_model. diffusers A/B prefix, fused gate_up MLP', async () => {
  const { inspection } = await inspectSafetensorsFixture('qwen-image-2.1-lora')
  assertEquals(inspection.kind, 'lora')
  assertEquals(inspection.variant, 'lora')
  assert(claimValues(inspection.claims, 'family').includes('qwen-image'))
})

test('inspect: Qwen-Image-Edit Lightning LoRA — bare kohya up/down, no prefix, still detected', async () => {
  const { inspection } = await inspectSafetensorsFixture('qwen-image-edit-lora-lightning-bare-kohya')
  assertEquals(inspection.kind, 'lora')
  assert(claimValues(inspection.claims, 'family').includes('qwen-image-edit'))
})

test('inspect: Qwen-Image-Edit multi-angle LoRA — diffusers "transformer." prefix', async () => {
  const { inspection } = await inspectSafetensorsFixture('qwen-image-edit-lora-diffusers-prefix')
  assertEquals(inspection.kind, 'lora')
  assert(claimValues(inspection.claims, 'family').includes('qwen-image-edit'))
})

test('inspect: Flux Kontext dual-stream LoRA — single_transformer_blocks + transformer_blocks', async () => {
  const { inspection } = await inspectSafetensorsFixture('flux1-kontext-lora-dual-stream')
  assertEquals(inspection.kind, 'lora')
  assert(claimValues(inspection.claims, 'family').includes('flux1'))
  // this file's own __metadata__ says ss_base_model_version: "sd_1.5" — plainly wrong, kept at low weight
  const sdClaim = inspection.claims.find((c) => c.attr === 'family' && c.value === 'sd15')
  assert(sdClaim && sdClaim.weight === 0.5, 'the noisy sd_1.5 metadata claim is kept, but weak')
})

test('inspect: Flux kohya LoRA — flat lora_unet_double_blocks_ naming', async () => {
  const { inspection } = await inspectSafetensorsFixture('flux1-lora-kohya')
  assertEquals(inspection.kind, 'lora')
  assertEquals(inspection.variant, 'lora')
  assert(claimValues(inspection.claims, 'family').includes('flux1'))
})

test('inspect: LoRA with no path hint at all relies entirely on the tensor signature', async () => {
  const { inspection } = await inspectSafetensorsFixture('qwen-image-edit-lora-no-path-hint')
  assertEquals(inspection.kind, 'lora')
  assert(claimValues(inspection.claims, 'family').includes('qwen-image-edit'))
})

// --- VAEs: shape-based family disambiguation --------------------------------------------------

test('inspect: SDXL VAE — quant_conv present, 4 in-channels', async () => {
  const { inspection } = await inspectSafetensorsFixture('sdxl-vae')
  assertEquals(inspection.kind, 'vae')
  assert(claimValues(inspection.claims, 'family').includes('sdxl'))
})

test('inspect: Flux.1 VAE — no quant_conv, 16 in-channels', async () => {
  const { inspection } = await inspectSafetensorsFixture('flux1-vae')
  assertEquals(inspection.kind, 'vae')
  assert(claimValues(inspection.claims, 'family').includes('flux1'))
})

test('inspect: Wan VAE and Qwen-Image 2.1 VAE share one tensor schema — signature gives kind only, no family', async () => {
  const wan = await inspectSafetensorsFixture('wan-vae')
  const qwen = await inspectSafetensorsFixture('qwen-image-2.1-vae')
  assertEquals(wan.inspection.kind, 'vae')
  assertEquals(qwen.inspection.kind, 'vae')
  assertEquals(claimValues(wan.inspection.claims, 'family'), [])
  assertEquals(claimValues(qwen.inspection.claims, 'family'), [])
})

// --- ControlNet, IP-Adapter, upscaler ----------------------------------------------------------

test('inspect: SDXL ControlNet (union) — pooled add_embedding confirms sdxl', async () => {
  const { inspection } = await inspectSafetensorsFixture('sdxl-controlnet-union')
  assertEquals(inspection.kind, 'controlnet')
  assert(claimValues(inspection.claims, 'family').includes('sdxl'))
})

test('inspect: IP-Adapter', async () => {
  const { inspection } = await inspectSafetensorsFixture('ipadapter')
  assertEquals(inspection.kind, 'ipadapter')
})

test('inspect: upscaler net', async () => {
  const { inspection } = await inspectSafetensorsFixture('upscaler')
  assertEquals(inspection.kind, 'upscaler')
})

// --- Text / vision encoders --------------------------------------------------------------------

test('inspect: CLIP-L text encoder — hidden size 768', async () => {
  const { inspection } = await inspectSafetensorsFixture('clip-l-text-encoder')
  assertEquals(inspection.kind, 'text-encoder')
  assert(claimValues(inspection.claims, 'family').includes('clip-l'))
})

test('inspect: T5-XXL text encoder', async () => {
  const { inspection } = await inspectSafetensorsFixture('t5-xxl-text-encoder')
  assertEquals(inspection.kind, 'text-encoder')
  assert(claimValues(inspection.claims, 'family').includes('t5-xxl'))
})

test('inspect: Qwen2.5-VL text encoder — qkv bias, no qk-norm', async () => {
  const { inspection } = await inspectSafetensorsFixture('qwen2.5-vl-text-encoder')
  assertEquals(inspection.kind, 'text-encoder')
  assert(claimValues(inspection.claims, 'family').includes('qwen2.5-vl'))
})

test('inspect: Qwen3-VL text encoder — qk-norm present, distinguishes it from Qwen2.5-VL', async () => {
  const { inspection } = await inspectSafetensorsFixture('qwen3vl-text-encoder')
  assertEquals(inspection.kind, 'text-encoder')
  assert(claimValues(inspection.claims, 'family').includes('qwen3'))
  assert(!claimValues(inspection.claims, 'family').includes('qwen2.5-vl'))
})

test('inspect: CLIP-bigG vision tower — vision width 1664', async () => {
  const { inspection } = await inspectSafetensorsFixture('clip-vision-bigg')
  assertEquals(inspection.kind, 'clip-vision')
  assert(claimValues(inspection.claims, 'family').includes('clip-g'))
})

// --- Full pipeline: inspect() claims + claimsFromPath() merged through classify() -------------

test('classify: Krea 2 misfiled under flux1.d still resolves to krea2, not flux1', async () => {
  const { inspection } = await inspectSafetensorsFixture('krea2-checkpoint')
  const pathClaims = claimsFromPath('checkpoints/flux1.d/getphatKrea2RealityHardcoreV5.safetensors') // the user's real, misfiled path
  const c = classify([...inspection.claims, ...pathClaims], { format: inspection.format })
  assertEquals(c.family, 'krea2') // the signature (0.9) beats the misleading path hint (0.6), and they don't share a lineage anyway
})

test('classify: Flux.1 dev checkpoint — family evidence agrees; kind evidence genuinely does not', async () => {
  const { inspection } = await inspectSafetensorsFixture('flux1-dev-checkpoint')
  const pathClaims = claimsFromPath('checkpoints/flux1.d/picpongPrime_V1_full_bf16.safetensors')
  const c = classify([...inspection.claims, ...pathClaims], { format: inspection.format })
  // family: signature (flux1), metadata (flux1-dev) and nothing from path (no civitai/HF here) are
  // lineage-consistent — the most specific, flux1-dev, wins cleanly
  assertEquals(c.family, 'flux1-dev')
  // kind: the file lives under checkpoints/ (path says "checkpoint"), but its tensors are DiT-only
  // with no bundled VAE/encoder (signature says "diffusion-model") — a real, informative
  // disagreement this library is designed to surface, not paper over
  assertEquals(c.kind, 'diffusion-model') // the stronger (0.85 vs 0.6) claim wins
  assertEquals(c.conflicts.length, 1)
  assert(c.conflicts[0].includes('checkpoint') && c.conflicts[0].includes('diffusion-model'))
})

// --- MiniMax H3: synthetic headers (names and shapes only; no weights) -------------------------

async function inspectSynthetic(tensors: { name: string; dtype: string; shape: number[] }[]) {
  return await inspect(memReader(buildSafetensorsBytes({ metadata: {}, tensors })))
}

test('inspect: MiniMax H3 DiT — video and audio patch projections give diffusion-model minimax-h3, in any precision', async () => {
  const inspection = await inspectSynthetic([
    { name: 'video_patch_proj.weight', dtype: 'F8_E4M3', shape: [64, 64] },
    { name: 'audio_patch_proj.weight', dtype: 'F8_E4M3', shape: [64, 16] },
    { name: 'blocks.0.attn.q.weight', dtype: 'F8_E4M3', shape: [64, 64] },
    { name: 'blocks.0.attn.q.scale_weight', dtype: 'F32', shape: [] },
  ])
  assertEquals(inspection.kind, 'diffusion-model')
  assert(claimValues(inspection.claims, 'family').includes('minimax-h3'))
  assertEquals(classify(inspection.claims).family, 'minimax-h3')
})

test('inspect: MiniMax H3 DiT in checkpoint layout (denoiser only) is read past the prefix', async () => {
  const inspection = await inspectSynthetic([
    { name: 'model.diffusion_model.video_patch_proj.weight', dtype: 'BF16', shape: [64, 64] },
    { name: 'model.diffusion_model.audio_patch_proj.weight', dtype: 'BF16', shape: [64, 16] },
  ])
  assertEquals(inspection.kind, 'diffusion-model')
  assert(claimValues(inspection.claims, 'family').includes('minimax-h3'))
})

test('inspect: one H3 patch projection alone is not enough', async () => {
  const inspection = await inspectSynthetic([{ name: 'video_patch_proj.weight', dtype: 'BF16', shape: [64, 64] }])
  assert(!claimValues(inspection.claims, 'family').includes('minimax-h3'))
})

test('inspect: H3 video VAE and audio VAE are vae kinds in their own families', async () => {
  const video = await inspectSynthetic([
    { name: 'decoder.transformer_blocks.3.scale1', dtype: 'F32', shape: [8] },
    { name: 'decoder.register_tokens', dtype: 'F32', shape: [4, 8] },
  ])
  assertEquals(video.kind, 'vae')
  assertEquals(classify(video.claims).family, 'minimax-h3')
  const audio = await inspectSynthetic([
    { name: 'pre_block.attn.zero_k_bias', dtype: 'F32', shape: [8] },
    { name: 'dec_in_proj.weight', dtype: 'F32', shape: [8, 8] },
  ])
  assertEquals(audio.kind, 'vae')
  assertEquals(classify(audio.claims).family, 'minimax-h3-audio')
})

test('inspect: the Qwen3-VL 32B encoder (hidden 5120 + visual tower) is qwen3-vl-32b and beats a repo card that says minimax-h3', async () => {
  const inspection = await inspectSynthetic([
    { name: 'model.embed_tokens.weight', dtype: 'BF16', shape: [151936, 5120] },
    { name: 'model.layers.0.self_attn.q_proj.weight', dtype: 'U8', shape: [5120, 2560] },
    { name: 'model.layers.0.self_attn.q_norm.weight', dtype: 'BF16', shape: [128] },
    { name: 'model.layers.0.self_attn.k_norm.weight', dtype: 'BF16', shape: [128] },
    { name: 'model.visual.blocks.0.attn.qkv.weight', dtype: 'BF16', shape: [3456, 1152] },
  ])
  assertEquals(inspection.kind, 'text-encoder')
  const claims: Claim[] = [...inspection.claims, { attr: 'family', value: 'minimax-h3', from: 'hf.base_model:MiniMaxAI/MiniMax-H3', weight: 0.8 }, ...claimsFromPath('text_encoders/qwen3vl_32b_nvfp4_awq.safetensors')]
  assertEquals(classify(claims).family, 'qwen3-vl-32b')
})

test('inspect: the 8B Qwen3-VL encoder (hidden 4096) stays a plain qwen3 encoder', async () => {
  const inspection = await inspectSynthetic([
    { name: 'model.embed_tokens.weight', dtype: 'BF16', shape: [151936, 4096] },
    { name: 'model.layers.0.self_attn.q_proj.weight', dtype: 'BF16', shape: [4096, 4096] },
    { name: 'model.layers.0.self_attn.q_norm.weight', dtype: 'BF16', shape: [128] },
    { name: 'model.layers.0.self_attn.k_norm.weight', dtype: 'BF16', shape: [128] },
    { name: 'model.visual.blocks.0.attn.qkv.weight', dtype: 'BF16', shape: [3456, 1152] },
  ])
  assertEquals(classify(inspection.claims).family, 'qwen3')
})
