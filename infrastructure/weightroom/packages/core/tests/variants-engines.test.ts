import { test } from 'bun:test'
import { assert, assertEquals, assertFalse } from '@weightroom/core/test-assert'
import { quantizesTensor, variantPlan, variantRecipe } from '../src/variants.ts'

// The names are those of the shipped INT8 ConvRot headers (Comfy-Org MOSS-Image, z_image_turbo and Ideogram-4, checked 2026-10-19).
const recipe = variantRecipe('int8-convrot')!

test('int8-convrot: MOSS-Image converts the four projections of each block and nothing else', () => {
  const plan = variantPlan(recipe, 'diffusion-model', 'moss-image')
  assert(plan)
  assertEquals(plan!.family, 'moss-image')
  for (const name of ['layers.0.proj.qkv.weight', 'layers.0.proj.o.weight', 'layers.41.proj.ffn_up_gate.weight', 'layers.41.proj.ffn_down.weight']) {
    assert(quantizesTensor(recipe, plan!, name), name)
  }
  for (const name of ['layers.0.k_norm.weight', 'shared_block_modulation.weight', 'text_embedder.blocks.0.qkv.weight', 'video_embedder.weight', 'final_linear_video.weight']) {
    assertFalse(quantizesTensor(recipe, plan!, name), name)
  }
})

test('int8-convrot: Z-Image converts attention, feed-forward and adaLN of the layers and refiners; the embedders and norms stay', () => {
  const plan = variantPlan(recipe, 'diffusion-model', 'z-image-turbo') // a child falls back to the parent's entry
  assert(plan)
  assertEquals(plan!.family, 'z-image')
  for (const name of ['layers.0.attention.qkv.weight', 'layers.29.feed_forward.w2.weight', 'layers.0.adaLN_modulation.0.weight', 'noise_refiner.1.attention.out.weight', 'context_refiner.1.feed_forward.w3.weight']) {
    assert(quantizesTensor(recipe, plan!, name), name)
  }
  for (const name of ['layers.0.attention.q_norm.weight', 'x_embedder.weight', 'cap_embedder.1.weight', 't_embedder.mlp.0.weight', 'final_layer.linear.weight', 'context_refiner.0.attention_norm1.weight']) {
    assertFalse(quantizesTensor(recipe, plan!, name), name)
  }
})

test('int8-convrot: Ideogram 4 converts the adaLN, attention and feed-forward of its 34 blocks in both DiTs; the projections, norms and conditioning stay', () => {
  const plan = variantPlan(recipe, 'diffusion-model', 'ideogram4')
  assert(plan)
  assertEquals(plan!.family, 'ideogram4')
  for (const name of ['layers.0.attention.qkv.weight', 'layers.33.attention.o.weight', 'layers.12.feed_forward.w2.weight', 'layers.33.adaln_modulation.weight']) {
    assert(quantizesTensor(recipe, plan!, name), name)
  }
  for (const name of ['layers.0.attention.norm_q.weight', 'layers.0.attention_norm1.weight', 'input_proj.weight', 'final_layer.linear.weight', 't_embedding.mlp_in.weight', 'llm_cond_proj.weight']) {
    assertFalse(quantizesTensor(recipe, plan!, name), name)
  }
})

test('int8-convrot: the comfy_quant payload the headers carry, no entry for FLUX 3 Klein (its file is gated), none for HiDream-O1 (no INT8 file in its repository), no encoders', () => {
  assertEquals(recipe.comfyQuant, '{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}')
  assertEquals(variantPlan(recipe, 'diffusion-model', 'flux3-klein'), null)
  assertEquals(variantPlan(recipe, 'checkpoint', 'hidream-o1'), null)
  assertEquals(variantPlan(recipe, 'text-encoder', 'z-image'), null)
  assertEquals(variantPlan(recipe, 'text-encoder', 'ideogram4'), null)
})

test('int8-convrot: FIBO 2.0 ships its own int8 files, so no conversion plan exists for it', () => {
  assertEquals(variantPlan(recipe, 'diffusion-model', 'fibo2'), null)
})

test('int8-convrot: Ideogram 4.6, Ming-Image 0.2, SenseNova U1.6, and Kandinsky ImageSR 2.0 plans match their ConvRot layers', () => {
  const id46 = variantPlan(recipe, 'diffusion-model', 'ideogram4.6')!
  assert(id46)
  assert(quantizesTensor(recipe, id46, 'layers.0.attention.qkv.weight'))
  assertFalse(quantizesTensor(recipe, id46, 'ref_latent_proj.weight'))

  const ming = variantPlan(recipe, 'diffusion-model', 'ming-image-0.2')!
  assert(ming)
  assert(quantizesTensor(recipe, ming, 'layers.0.attention.qkv.weight'))
  assert(quantizesTensor(recipe, ming, 'noise_refiner.0.adaLN_modulation.0.weight'))
  assertFalse(quantizesTensor(recipe, ming, 'cap_embedder.1.weight'))

  const sn = variantPlan(recipe, 'checkpoint', 'sensenova-u1.6')!
  assert(sn)
  assert(quantizesTensor(recipe, sn, 'language_model.lm_head.weight'))
  assert(quantizesTensor(recipe, sn, 'language_model.model.layers.0.mlp_mot_gen.down_proj.weight'))
  assertFalse(quantizesTensor(recipe, sn, 'fm_modules.fm_head.conv1.weight'))

  const sr = variantPlan(recipe, 'diffusion-model', 'kandinsky-imagesr')!
  assert(sr)
  assert(quantizesTensor(recipe, sr, 'visual_transformer_blocks.0.self_attention.to_query.weight'))
  assertFalse(quantizesTensor(recipe, sr, 'out_layer.modulation.out_layer.weight'))
})
