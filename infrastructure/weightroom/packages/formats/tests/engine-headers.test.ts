import { test } from 'bun:test'
import { assert, assertEquals, assertFalse } from '@weightroom/core/test-assert'
import { inspect } from '../mod.ts'
import { buildSafetensorsBytes, loadSafetensorsFixture, memReader } from './helpers.ts'
import { classify } from '../../core/src/classify.ts'
import { claimsFromPath } from '../../core/src/path-claims.ts'
import type { Claim } from '../../core/src/types.ts'

/**
 * The pinned files of the image engines of 2026-10 (plan Part B §4), read as install reads them: the header claims of the
 * file plus the claims of its library path. Each fixture is a real header (ranged read, 2 tensors per name pattern kept);
 * flux3-klein-dit-synthetic is the one exception (its file is gated), and says so in its own `provenance`.
 */
async function classifyPinned(slug: string, libraryPath: string) {
  const fixture = await loadSafetensorsFixture(slug)
  const inspection = await inspect(memReader(buildSafetensorsBytes(fixture)))
  const claims: Claim[] = [...inspection.claims, ...claimsFromPath(libraryPath)]
  return { inspection, classification: classify(claims, { format: 'safetensors' }), claims }
}

function fromClaim(claims: Claim[], from: string): boolean {
  return claims.some((claim) => claim.from === from)
}

test('MOSS-Image SFT and base DiTs: the signature names moss-image, and the two files share one key set', async () => {
  const sft = await classifyPinned('moss-image-dit-int8', 'diffusion_models/moss-image/moss_image_sft_int8_convrot.safetensors')
  assertEquals(sft.classification.family, 'moss-image')
  assertEquals(sft.classification.kind, 'diffusion-model')
  assert(fromClaim(sft.claims, 'signature:moss-image-dit'))
  const base = await classifyPinned('moss-image-base-dit-int8', 'diffusion_models/moss-image/moss_image_base_int8_convrot.safetensors')
  assertEquals(base.classification.family, 'moss-image')
  assertEquals(base.classification.kind, 'diffusion-model')
})

test('MOSS-Image encoder: Qwen3.5 (linear attention beside a vision tower) is its own family, under Qwen3', async () => {
  const { classification, claims } = await classifyPinned('moss-image-qwen35-text-encoder', 'text_encoders/qwen3.5_9b_w4a8_gptq.safetensors')
  assertEquals(classification.family, 'qwen3.5')
  assertEquals(classification.kind, 'text-encoder')
  assert(fromClaim(claims, 'signature:qwen3.5-text-encoder'))
  assertEquals(classification.conflicts, [])
})

test('FLUX.2 VAE (full and small): the BatchNorm and 32 latent channels name the family flux2 for both files', async () => {
  for (const [slug, path] of [['flux2-vae-small', 'vae/flux2-vae_small.safetensors'], ['flux2-vae-full', 'vae/flux2-vae.safetensors']]) {
    const { classification } = await classifyPinned(slug, path)
    assertEquals(classification.kind, 'vae')
    assertEquals(classification.family, 'flux2')
  }
})

test('Z-Image Turbo DiT: hidden 3840 (not Lumina 2) and the Turbo name pick the child z-image-turbo', async () => {
  const { classification, claims } = await classifyPinned('z-image-turbo-dit-int8', 'diffusion_models/z-image/z_image_turbo_int8_convrot.safetensors')
  assertEquals(classification.family, 'z-image-turbo')
  assertEquals(classification.kind, 'diffusion-model')
  assert(fromClaim(claims, 'signature:z-image-dit'))
  assertEquals(classification.conflicts, [])
})

test('Z-Image base DiT: the same architecture, named without a child, so the family is z-image', async () => {
  const { classification } = await classifyPinned('z-image-base-dit-int8', 'diffusion_models/z-image/z_image_int8_convrot.safetensors')
  assertEquals(classification.family, 'z-image')
  assertEquals(classification.kind, 'diffusion-model')
})

test('Z-Image encoder (Qwen3-4B) and the Fun ControlNet: the encoder reads as qwen3; the patch as a model patch of Z-Image', async () => {
  const encoder = await classifyPinned('z-image-qwen3-4b-text-encoder', 'text_encoders/qwen_3_4b.safetensors')
  assertEquals(encoder.classification.family, 'qwen3')
  assertEquals(encoder.classification.kind, 'text-encoder')
  const control = await classifyPinned('z-image-turbo-fun-controlnet', 'model_patches/z-image/Z-Image-Turbo-Fun-Controlnet-Union.safetensors')
  assertEquals(control.classification.kind, 'model-patch')
  assert(fromClaim(control.claims, 'signature:z-image-control'))
  assertEquals(control.classification.family, 'z-image-turbo') // the file name says Turbo; the family is Z-Image's either way
})

test('Anima aesthetic DiT: model.diffusion_model.-prefixed, read past the prefix, so the denoiser-only claim applies', async () => {
  const { classification, claims } = await classifyPinned('anima-aesthetic-dit', 'diffusion_models/anima/anima-aesthetic-v1.1.safetensors')
  assertEquals(classification.family, 'anima')
  assertEquals(classification.kind, 'diffusion-model')
  assert(fromClaim(claims, 'signature:denoiser-only'))
  assert(fromClaim(claims, 'signature:anima-dit'))
})

test('Anima base DiT: net.-prefixed, so the suffix test finds its keys; the file is the DiT alone, so it takes the bare-denoiser claim', async () => {
  const { classification, claims } = await classifyPinned('anima-base-dit-net-prefix', 'diffusion_models/anima/anima-base-v1.0.safetensors')
  assertEquals(classification.family, 'anima')
  assertEquals(classification.kind, 'diffusion-model')
  assert(fromClaim(claims, 'signature:anima-dit'))
  // no VAE and no text encoder beside it (no checkpoint part), so the bare-denoiser rule applies as to any such file
  assert(fromClaim(claims, 'signature:denoiser-only'))
})

test('Anima encoder (Qwen3-0.6B) and VAE (the Qwen-Image VAE): qwen3 and qwen-image, as the Anima target requires', async () => {
  const encoder = await classifyPinned('anima-qwen3-06b-text-encoder', 'text_encoders/qwen_3_06b_base.safetensors')
  assertEquals(encoder.classification.family, 'qwen3')
  assertEquals(encoder.classification.kind, 'text-encoder')
  const vae = await classifyPinned('anima-qwen-image-vae', 'vae/qwen_image_vae.safetensors')
  assertEquals(vae.classification.kind, 'vae')
  assertEquals(vae.classification.family, 'qwen-image')
})

test('Pony V7 DiT: the AuraFlow signature, and Pony V7 by its folder; the SDXL pony hint in the file name is a recorded conflict', async () => {
  const { classification, claims } = await classifyPinned('pony-v7-auraflow-dit', 'diffusion_models/ponyv7/pony-v7-base.safetensors')
  assertEquals(classification.family, 'pony-v7') // AuraFlow is the header's answer; its child wins on the folder
  assertEquals(classification.kind, 'diffusion-model')
  assert(fromClaim(claims, 'signature:auraflow-dit'))
  assert(classification.conflicts.some((text) => text.includes('pony')), 'the SDXL pony hint in the name is kept as a conflict')
})

test('Pony V7 text encoder: width 2048 reads as Pile-T5 XL (the header, not the name, decides)', async () => {
  const { classification, claims } = await classifyPinned('pony-v7-pile-t5-xl-text-encoder', 'text_encoders/model.fp16.safetensors')
  assertEquals(classification.family, 'pile-t5-xl')
  assertEquals(classification.kind, 'text-encoder')
  assert(fromClaim(claims, 'signature:t5-encoder'))
  assertEquals(classification.conflicts, [])
})

test('Pony V7 VAE: a diffusers-layout AutoencoderKL names no family from its header (its keys are not the LDM ones the SDXL signature reads); the vae/sdxl folder names it', async () => {
  const bare = await classifyPinned('pony-v7-sdxl-vae', 'vae/diffusion_pytorch_model.fp16.safetensors')
  assertEquals(bare.classification.kind, 'vae')
  assertEquals(bare.classification.family, null)
  // placed where an SDXL-architecture VAE is kept, the folder claim gives the family the Pony V7 target requires
  const placed = await classifyPinned('pony-v7-sdxl-vae', 'vae/sdxl/diffusion_pytorch_model.fp16.safetensors')
  assertEquals(placed.classification.kind, 'vae')
  assertEquals(placed.classification.family, 'sdxl')
})

test('Ideogram 4 DiT (conditional and unconditional twin) and its Qwen3-VL-8B encoder', async () => {
  const cond = await classifyPinned('ideogram4-dit-fp8', 'diffusion_models/ideogram4/ideogram4_fp8_scaled.safetensors')
  assertEquals(cond.classification.family, 'ideogram4')
  assertEquals(cond.classification.kind, 'diffusion-model')
  const uncond = await classifyPinned('ideogram4-unconditional-dit-fp8', 'diffusion_models/ideogram4/ideogram4_unconditional_fp8_scaled.safetensors')
  assertEquals(uncond.classification.family, 'ideogram4')
  const encoder = await classifyPinned('ideogram4-qwen3vl-8b-text-encoder', 'text_encoders/qwen3vl_8b_fp8_scaled.safetensors')
  assertEquals(encoder.classification.family, 'qwen3-vl')
  assertEquals(encoder.classification.kind, 'text-encoder')
})

test('HiDream-O1 checkpoint: one file with the language model, the vision tower and the HiDream patches (checkpoint, hidream-o1)', async () => {
  const { classification, claims } = await classifyPinned('hidream-o1-checkpoint-fp8', 'checkpoints/hidream-o1/hidream_o1_image_dev_fp8_scaled.safetensors')
  assertEquals(classification.family, 'hidream-o1')
  assertEquals(classification.kind, 'checkpoint')
  assert(fromClaim(claims, 'signature:hidream-o1-checkpoint'))
})

test('Chroma1-HD fp8mixed: the existing distilled-guidance signature still names chroma; the Chroma1 name adds its own claim', async () => {
  const { classification, claims } = await classifyPinned('chroma1-hd-fp8mixed', 'diffusion_models/Chroma1-HD-fp8mixed.safetensors')
  assertEquals(classification.family, 'chroma')
  assertEquals(classification.kind, 'diffusion-model')
  assert(fromClaim(claims, 'signature:chroma-dit'))
  assert(claims.some((claim) => claim.attr === 'family' && claim.value === 'chroma' && claim.from.endsWith('Chroma1-HD-fp8mixed.safetensors')))
})

test('FLUX 3 Klein DiT (synthetic: the file is gated): the FLUX.3 keys name flux3-klein and no FLUX.1 signature fires', async () => {
  const { classification, claims } = await classifyPinned('flux3-klein-dit-synthetic', 'diffusion_models/flux3-klein/flux3-image-klein-int8-convrot.safetensors')
  assertEquals(classification.family, 'flux3-klein')
  assertEquals(classification.kind, 'diffusion-model')
  assert(fromClaim(claims, 'signature:flux3-klein-dit'))
  assertFalse(fromClaim(claims, 'signature:flux1-dit'))
})

test('FIBO 2.0 DiT (bf16 and int8 ConvRot): the Perceiver and cross-attention gate keys name fibo2, no Z-Image signature fires', async () => {
  for (const [slug, path] of [['fibo2-dit', 'diffusion_models/fibo2/fibo2_dev_bf16.safetensors'], ['fibo2-dit-int8', 'diffusion_models/fibo2/fibo2_edit_turbo_int8_convrot.safetensors']]) {
    const { classification, claims } = await classifyPinned(slug, path)
    assertEquals(classification.family, 'fibo2')
    assertEquals(classification.kind, 'diffusion-model')
    assert(fromClaim(claims, 'signature:fibo2-dit'))
    assertEquals(classification.conflicts, [])
  }
})

test('NoobAI v-pred checkpoint: a header of the SDXL checkpoint layout, named noobai by its folder', async () => {
  const { classification } = await classifyPinned('noobai-vpred-checkpoint', 'checkpoints/noobai/NoobAI-XL-Vpred-v1.0.safetensors')
  assertEquals(classification.kind, 'checkpoint')
  assertEquals(classification.family, 'noobai')
})

test('prediction keys: the NoobAI v-pred header reads v with zsnr; an epsilon DiT reads eps with predictionKeys false', async () => {
  const vpred = await classifyPinned('noobai-vpred-checkpoint', 'checkpoints/noobai/NoobAI-XL-Vpred-v1.0.safetensors')
  assertEquals(vpred.inspection.prediction, { prediction: 'v', zsnr: true, predictionKeys: true })
  const eps = await classifyPinned('anima-aesthetic-dit', 'diffusion_models/anima/anima-aesthetic-v1.1.safetensors')
  assertEquals(eps.inspection.prediction, { prediction: 'eps', zsnr: false, predictionKeys: false })
})

test('MiniMax H3 Image DiT: no audio patch projection, so minimax-h3-image, never the H3 video family', async () => {
  const { classification, claims } = await classifyPinned('minimax-h3-image-dit-int8', 'diffusion_models/minimax-h3-image/minimax_h3_image_pruned_int8_convrot.safetensors')
  assertEquals(classification.family, 'minimax-h3-image')
  assertEquals(classification.kind, 'diffusion-model')
  assert(fromClaim(claims, 'signature:minimax-h3-image-dit'))
  assertFalse(fromClaim(claims, 'signature:minimax-h3-dit'))
  assertEquals(classification.conflicts, [])
})

test('MiniMax H3 Image VAE: the 2-D post_quant_conv names minimax-h3-image; the video VAE signature stays quiet', async () => {
  const { classification, claims } = await classifyPinned('minimax-h3-image-vae', 'vae/minimax-h3-image/minimax_h3_image_vae_fp16.safetensors')
  assertEquals(classification.family, 'minimax-h3-image')
  assertEquals(classification.kind, 'vae')
  assert(fromClaim(claims, 'signature:minimax-h3-image-vae'))
  assertFalse(fromClaim(claims, 'signature:minimax-h3-video-vae'))
  assertEquals(classification.conflicts, [])
})

test('MiniMax H3 video files keep their family beside the image engine: the Ref2VA DiT and the video VAE', async () => {
  const dit = await classifyPinned('minimax-h3-ref2va-dit-int8', 'diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors')
  assertEquals([dit.classification.family, dit.classification.kind], ['minimax-h3', 'diffusion-model'])
  assertFalse(fromClaim(dit.claims, 'signature:minimax-h3-image-dit'))
  const vae = await classifyPinned('minimax-h3-video-vae-int8', 'vae/minimax-h3/minimax_h3_video_vae_int8_convrot.safetensors')
  assertEquals([vae.classification.family, vae.classification.kind], ['minimax-h3', 'vae'])
  assertFalse(fromClaim(vae.claims, 'signature:minimax-h3-image-vae'))
})

test('Ideogram 4.6, Ming-Image 0.2 Design/Layer, Ling Mini 2.0, SenseNova U1.6, and Kandinsky ImageSR 2.0 signatures classify cleanly', async () => {
  const synth = async (tensors: { name: string; dtype: string; shape: number[] }[], meta: Record<string, string>, path: string) => {
    const inspection = await inspect(memReader(buildSafetensorsBytes({ tensors, metadata: meta })))
    return classify([...inspection.claims, ...claimsFromPath(path)], { format: 'safetensors' })
  }

  const id46 = await synth([
    { name: 'embed_image_indicator.weight', dtype: 'BF16', shape: [2, 4608] },
    { name: 'llm_cond_proj.weight', dtype: 'BF16', shape: [4608, 4096] },
    { name: 'ref_latent_proj.weight', dtype: 'BF16', shape: [4608, 128] },
    { name: 'final_layer.linear.weight', dtype: 'BF16', shape: [32, 4608] },
  ], {}, 'diffusion_models/ideogram_4.6_int8_convrot.safetensors')
  assertEquals(id46.family, 'ideogram4.6')
  assertEquals(id46.kind, 'diffusion-model')

  const mingDesign = await synth([
    { name: 'cap_embedder.1.weight', dtype: 'BF16', shape: [3840, 2560] },
    { name: 'noise_refiner.0.attention.k_norm.weight', dtype: 'BF16', shape: [128] },
    { name: 'layers.0.attention.qkv.weight', dtype: 'I8', shape: [11520, 3840] },
  ], { config: '{"transformer":{"image_model":"ming_image"}}' }, 'diffusion_models/ming_image_0.2_design_int8_convrot.safetensors')
  assertEquals(mingDesign.family, 'ming-image-0.2')
  assertEquals(mingDesign.conflicts, [])

  const mingLayer = await synth([
    { name: 'cap_embedder.1.weight', dtype: 'BF16', shape: [3840, 2560] },
    { name: 'noise_refiner.0.attention.k_norm.weight', dtype: 'BF16', shape: [128] },
    { name: 'cap_pad_token', dtype: 'BF16', shape: [1, 3840] },
    { name: 'x_pad_token', dtype: 'BF16', shape: [1, 3840] },
  ], { config: '{"transformer":{"image_model":"ming_image"}}' }, 'diffusion_models/ming_image_0.2_design_layer_int8_convrot.safetensors')
  assertEquals(mingLayer.family, 'ming-image-0.2-layer')
  assertEquals(mingLayer.conflicts, [])

  const lingTe = await synth([
    { name: 'connector.layers.0.mlp.down_proj.weight', dtype: 'I8', shape: [2560, 10240] },
    { name: 'connector.layers.0.self_attn.q_proj.weight', dtype: 'I8', shape: [2560, 2560] },
  ], {}, 'text_encoders/ming_image_0.2_ling_mini_2.0_w4a8.safetensors')
  assertEquals(lingTe.kind, 'text-encoder')
  assertEquals(lingTe.family, 'ling-mini-2.0')

  const sensenova = await synth([
    { name: 'language_model.model.layers.0.mlp_mot_gen.down_proj.weight', dtype: 'I8', shape: [4096, 12288] },
    { name: 'fm_modules.fm_head.conv1.weight', dtype: 'BF16', shape: [128, 128, 3, 3] },
  ], {}, 'checkpoints/sensenova_u1.6_8b_mot_int8_convrot.safetensors')
  assertEquals(sensenova.kind, 'checkpoint')
  assertEquals(sensenova.family, 'sensenova-u1.6')

  const kandinsky = await synth([
    { name: 'visual_transformer_blocks.0.xattn_bias_table', dtype: 'BF16', shape: [26, 2560] },
    { name: 'time_embed_table', dtype: 'BF16', shape: [26, 512] },
  ], { 'kandinsky-imagesr.transformer_config': '{"num_visual_blocks":50}' }, 'diffusion_models/Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors')
  assertEquals(kandinsky.kind, 'diffusion-model')
  assertEquals(kandinsky.family, 'kandinsky-imagesr')
})
