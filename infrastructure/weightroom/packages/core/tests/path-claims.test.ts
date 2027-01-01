import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { claimsFromPath } from '../src/path-claims.ts'

function claim(claims: ReturnType<typeof claimsFromPath>, attr: string) {
  return claims.filter((c) => c.attr === attr)
}

test('claimsFromPath: kind from the top ComfyUI folder, family from path segments', () => {
  const claims = claimsFromPath('checkpoints/sdxl/illustrious/x.safetensors')
  assertEquals(claim(claims, 'kind').map((c) => c.value), ['checkpoint'])
  assert(claim(claims, 'family').some((c) => c.value === 'sdxl' && c.weight === 0.6))
  assert(claim(claims, 'family').some((c) => c.value === 'illustrious' && c.weight === 0.6))
})

test('claimsFromPath: lora with family from file-name tokens only (no family subfolder)', () => {
  const claims = claimsFromPath('loras/qwen-image-2.1-consistency.safetensors')
  assertEquals(claim(claims, 'kind').map((c) => c.value), ['lora'])
  const family = claim(claims, 'family')
  assert(family.some((c) => c.value === 'qwen-image-2.1' && c.weight === 0.3))
})

test('claimsFromPath: diffusion_models → diffusion-model, unet alias → diffusion-model', () => {
  assertEquals(claim(claimsFromPath('diffusion_models/qwen_image_2.1_bf16.safetensors'), 'kind')[0].value, 'diffusion-model')
  assertEquals(claim(claimsFromPath('unet/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors'), 'kind')[0].value, 'diffusion-model')
})

test('claimsFromPath: diffusers top folder is a format claim, not a kind claim', () => {
  const claims = claimsFromPath('diffusers/stable-diffusion-xl-base-1.0/unet/diffusion_pytorch_model.fp16.safetensors')
  assertEquals(claim(claims, 'kind'), [])
  assertEquals(claim(claims, 'format'), [{ attr: 'format', value: 'diffusers', from: 'path:diffusers', weight: 0.6 }])
})

test('claimsFromPath: unknown top folders give no kind claim', () => {
  for (const path of ['mvadapter/mvadapter_i2mv_sdxl.safetensors', 'unirig/skeleton.safetensors', 'ultrashape/ultrashape.safetensors', 'skintokens/Qwen3-0.6B/config.json']) {
    assertEquals(claim(claimsFromPath(path), 'kind'), [], path)
  }
})

test('claimsFromPath: ultralytics → detector, sams → segmentation (moved off detector)', () => {
  assertEquals(claim(claimsFromPath('ultralytics/bbox/face_yolov8m.pt'), 'kind')[0].value, 'detector')
  assertEquals(claim(claimsFromPath('sams/sam_vit_b.pt'), 'kind')[0].value, 'segmentation')
})

test('claimsFromPath: background_removal now classifies (kind coverage)', () => {
  assertEquals(claim(claimsFromPath('background_removal/birefnet.safetensors'), 'kind')[0].value, 'background-removal')
})

test('claimsFromPath: the real library folder names each resolve to the right family', () => {
  const cases: [string, string][] = [
    ['checkpoints/sdxl/pony/autismmixSDXL_autismmixPony.safetensors', 'pony'],
    ['checkpoints/sdxl/krea2/gonzalomoKrea2_v30.safetensors', 'krea2'],
    ['checkpoints/flux1.d/picpongPrime_V1_full_bf16.safetensors', 'flux1-dev'],
    ['checkpoints/chroma/catCollar_v10Bf16.safetensors', 'chroma'],
    ['checkpoints/qwen-2.1/noctQAnimeUncensoredAnimeMix_v10_fp16.safetensors', 'qwen-image-2.1'],
    ['checkpoints/qwen-edit/qwnImageEdit_v16Fp8Scaled.safetensors', 'qwen-image-edit'],
    ['checkpoints/wan/DasiwaWAN22I2V14BLightspeed_snatchkissHighV11.safetensors', 'wan'],
    ['checkpoints/svd/svd_xt.safetensors', 'svd'],
  ]
  for (const [path, expected] of cases) {
    const families = claim(claimsFromPath(path), 'family').map((c) => c.value)
    assert(families.includes(expected), `${path} → expected family claim ${expected}, got ${JSON.stringify(families)}`)
  }
})

test('claimsFromPath: kind is strictly the top segment — an unrecognized wrapper folder gives none', () => {
  // "split_files/diffusion_models/x" — segment 0 ("split_files") is not a known ComfyUI folder,
  // so there is no kind claim even though "diffusion_models" appears one level down. Family
  // hints still scan every directory segment, so this only affects `kind`.
  assertEquals(claim(claimsFromPath('split_files/diffusion_models/x.safetensors'), 'kind'), [])
})

test('claimsFromPath: a family hint never matches the start of a longer name', () => {
  const families = (path: string) => claimsFromPath(path).filter((c) => c.attr === 'family').map((c) => c.value).sort()
  assertEquals(families('Comfy-Org/Qwen-Image-2.1/diffusion_models/qwen_image_2.1_bf16.safetensors'), ['qwen-image', 'qwen-image-2.1'])
  assertEquals(families('text_encoders/qwen3vl_8b_bf16.safetensors'), ['qwen3-vl'])
  assertEquals(families('vae/qwen_image_2.1_vae_bf16.safetensors'), ['qwen-image', 'qwen-image-2.1'])
})

test('claimsFromPath: an mmproj file name claims an LLM projector, wherever it sits', () => {
  const claims = claimsFromPath('qwen3.8-flash-next/mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf')
  assert(claims.some((claim) => claim.attr === 'kind' && claim.value === 'llm-projector' && claim.weight >= 0.9), JSON.stringify(claims))
  assert(!claimsFromPath('qwen3.8-flash-next/Qwen3.8-Flash-Next-IQ3_XXS-00001-of-00002.gguf').some((claim) => claim.attr === 'kind'))
})

test('claimsFromPath: MiniMax H3 files — the DiT, its audio VAE, and the Qwen3-VL 32B encoder (not an H3 file)', () => {
  const families = (path: string) => claim(claimsFromPath(path), 'family').map((c) => c.value)
  assert(families('diffusion_models/minimax-h3/minimax_h3_ref2va_pruned_int8_convrot.safetensors').includes('minimax-h3'))
  assert(families('loras/minimax-h3/anything.safetensors').includes('minimax-h3'))
  assert(families('vae/minimax_h3_audio_vae_fp32.safetensors').includes('minimax-h3-audio'))
  assert(families('model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors').includes('minimax-h3'))
  assert(families('embeddings/minimaxh3_bullet_time.safetensors').includes('minimax-h3'))
  const encoder = families('text_encoders/qwen3vl_32b_nvfp4_awq.safetensors')
  assert(encoder.includes('qwen3-vl-32b'))
  assert(!encoder.includes('minimax-h3'))
})

test('claimsFromPath: MiniMax Music 3 files — the DiT, its text encoder and the DAV, from the official and the Civitai names; never H3', () => {
  const families = (path: string) => claim(claimsFromPath(path), 'family').map((c) => c.value)
  for (const path of [
    'diffusion_models/minimax_music3_dit_int8_convrot.safetensors',
    'diffusion_models/minimax_music3_dit_fp16.safetensors',
    'checkpoints/minimaxMusic_v30_int8.safetensors',
    'checkpoints/minimaxMusic_v30_fp16.safetensors',
    'vae/minimax_music3_dav.safetensors',
    'vae/minimax-music3/minimax_music3_dav.safetensors',
  ]) {
    assert(families(path).includes('minimax-music3'), path)
    assert(!families(path).includes('minimax-h3'), path)
    assert(!families(path).includes('minimax-music3-text'), path)
  }
  for (const path of [
    'text_encoders/minimax_music3_text_encoder_pruned_int8_convrot.safetensors',
    'text_encoders/minimax_music3_text_encoder_bf16.safetensors',
  ]) {
    assert(families(path).includes('minimax-music3-text'), path) // the more specific child, which wins over the parent
    assert(!families(path).includes('minimax-h3'), path)
  }
  assertEquals(claim(claimsFromPath('text_encoders/minimax_music3_text_encoder_bf16.safetensors'), 'kind').map((c) => c.value), ['text-encoder'])
  // H3 files stay H3 and never turn into Music 3
  for (const path of [
    'diffusion_models/minimax-h3/minimax_h3_ref2va_pruned_int8_convrot.safetensors',
    'vae/minimax_h3_audio_vae_fp32.safetensors',
    'embeddings/minimaxh3_bullet_time.safetensors',
  ]) {
    assert(families(path).includes('minimax-h3'), path)
    assert(!families(path).some((id) => id.startsWith('minimax-music3')), path)
  }
})

test('claimsFromPath: MiniMax H3 Image files name minimax-h3-image, never H3 video (whose hint they begin with)', () => {
  const families = (path: string) => claim(claimsFromPath(path), 'family').map((c) => c.value)
  for (
    const path of [
      'diffusion_models/minimax-h3-image/minimax_h3_image_pruned_int8_convrot.safetensors',
      'diffusion_models/minimax_h3_image_pruned_w4a8.safetensors',
      'vae/minimax-h3-image/minimax_h3_image_vae_fp16.safetensors',
      'vae/minimax_h3_image_vae_fp16.safetensors',
    ]
  ) {
    assert(families(path).includes('minimax-h3-image'), path)
    assert(!families(path).includes('minimax-h3'), path)
  }
  // H3 video files and the audio VAE (a child, so its hint still counts for H3) keep their families
  assert(families('diffusion_models/minimax-h3/minimax_h3_ref2va_pruned_int8_convrot.safetensors').includes('minimax-h3'))
  assert(families('vae/minimax_h3_audio_vae_fp32.safetensors').includes('minimax-h3'))
  assert(!families('vae/minimax_h3_video_vae_int8_convrot.safetensors').includes('minimax-h3-image'))
})
