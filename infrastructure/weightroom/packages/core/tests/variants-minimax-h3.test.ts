import { test } from 'bun:test'
import { assert, assertEquals, assertFalse } from '@weightroom/core/test-assert'
import { quantizesTensor, variantPlan, variantRecipe } from '../src/variants.ts'

test('int8-convrot: MiniMax H3 converts the attention and MLP projections of its DiT blocks, for a checkpoint or a diffusion model', () => {
  const recipe = variantRecipe('int8-convrot')
  assert(recipe)
  const expected = ['^blocks\\.\\d+\\.attn\\.(qkv_proj|out_proj)$', '^blocks\\.\\d+\\.mlp\\.(fc1|fc2)$']
  for (const kind of ['checkpoint', 'diffusion-model'] as const) {
    const plan = variantPlan(recipe, kind, 'minimax-h3')
    assertEquals(plan?.family, 'minimax-h3')
    assertEquals(plan?.layers, expected)
  }
  assertEquals(variantPlan(recipe, 'lora', 'minimax-h3'), null)
  assertEquals(variantPlan(recipe, 'vae', 'minimax-h3-audio'), null)
})

test('int8-convrot: MiniMax H3 quantizes the block projections (with or without a loader prefix) and leaves the rest alone', () => {
  const recipe = variantRecipe('int8-convrot')
  assert(recipe)
  const plan = variantPlan(recipe, 'diffusion-model', 'minimax-h3')
  assert(plan)
  for (const name of [
    'blocks.0.attn.qkv_proj.weight',
    'model.diffusion_model.blocks.49.mlp.fc2.weight',
    'diffusion_model.blocks.3.attn.out_proj.weight',
  ]) assert(quantizesTensor(recipe, plan, name), name)
  for (const name of [
    'token_refiner.blocks.0.attn.qkv_proj.weight',
    'blocks.0.adaln_proj.linear.weight',
    'video_patch_proj.weight',
    'final_layer.video_out.weight',
    'blocks.0.attn.qkv_proj.weight_scale',
  ]) assertFalse(quantizesTensor(recipe, plan, name), name)
})
