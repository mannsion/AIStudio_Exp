import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { fitFor, fitsFor, planFor, TARGETS } from '../src/targets.ts'

function target(id: string) {
  const t = TARGETS.find((t) => t.id === id)
  if (!t) throw new Error(`no such target: ${id}`)
  return t
}

test('fitFor: native matches', () => {
  const t = target('comfyui/sdxl-illustrious')
  const fit = fitFor({ kind: 'checkpoint', family: 'illustrious', format: 'safetensors' }, t)
  assertEquals(fit.level, 'native')

  const noobaiFit = fitFor({ kind: 'checkpoint', family: 'noobai', format: 'safetensors' }, t)
  assertEquals(noobaiFit.level, 'native') // within illustrious
})

test('fitFor: compatible with a note (sibling family)', () => {
  const t = target('comfyui/sdxl-illustrious')
  const fit = fitFor({ kind: 'lora', family: 'pony', format: 'safetensors' }, t)
  assertEquals(fit.level, 'compatible')
  assert(fit.reason.toLowerCase().includes('pony'))
})

test('fitFor: incompatible with a readable reason', () => {
  const t = target('comfyui/flux1-dev')
  const fit = fitFor({ kind: 'checkpoint', family: 'illustrious', format: 'safetensors' }, t)
  assertEquals(fit.level, 'incompatible')
  assert(fit.reason.length > 0)
})

test('fitFor: kind the target does not use at all', () => {
  const t = target('strata/qwen3.8-flash-next')
  const fit = fitFor({ kind: 'vae', family: 'sdxl', format: 'safetensors' }, t)
  assertEquals(fit.level, 'incompatible')
})

test('fitsFor: one Fit per target, including incompatible ones (the caller filters)', () => {
  const fits = fitsFor({ kind: 'checkpoint', family: 'illustrious', format: 'safetensors' })
  assertEquals(fits.length, TARGETS.length)
  assert(fits.some((f) => f.level === 'native'))
  assert(fits.some((f) => f.level === 'incompatible'))
})

test('fitFor: qwen-image-2.1 lora is native anywhere within qwen-image lineage', () => {
  const t = target('comfyui/qwen-image-2.1')
  assertEquals(fitFor({ kind: 'lora', family: 'qwen-image-2.1', format: 'safetensors' }, t).level, 'native')
  assertEquals(fitFor({ kind: 'lora', family: 'qwen-image-edit-2511', format: 'safetensors' }, t).level, 'native')
})

test('comfyui/qwen-image-2.1: a .gguf DiT of its family is native (UnetLoaderGGUF), and a format the target does not load is refused by format', () => {
  const t = target('comfyui/qwen-image-2.1')
  assertEquals(fitFor({ kind: 'diffusion-model', family: 'qwen-image-2.1', format: 'gguf' }, t).level, 'native')
  const pickled = fitFor({ kind: 'diffusion-model', family: 'qwen-image-2.1', format: 'pickle' }, t)
  assertEquals(pickled.level, 'incompatible')
  assert(pickled.reason.includes('as pickle') && pickled.reason.includes('safetensors or gguf'), pickled.reason)
})

test('fitFor: qwen-image-edit prefers its own lora rule over the compatible base-qwen one', () => {
  const t = target('comfyui/qwen-image-edit')
  const editLora = fitFor({ kind: 'lora', family: 'qwen-image-edit-2511', format: 'safetensors' }, t)
  assertEquals(editLora.level, 'native')
  const baseLora = fitFor({ kind: 'lora', family: 'qwen-image-2.1', format: 'safetensors' }, t)
  assertEquals(baseLora.level, 'compatible')
})

test('fitFor: strata llm precision/format gating', () => {
  const t = target('strata/qwen3.8-flash-next')
  assertEquals(fitFor({ kind: 'llm', family: 'qwen3.8-flash-next', format: 'gguf' }, t).level, 'native')
  assertEquals(fitFor({ kind: 'llm', family: 'qwen3.8-flash-next', format: 'safetensors' }, t).level, 'incompatible')
  assertEquals(fitFor({ kind: 'llm', family: 'qwen3', format: 'gguf' }, t).level, 'compatible')
})

test('planFor: ready only when every required role has an installed match', () => {
  const t = target('comfyui/qwen-image-2.1')
  const empty = planFor(t, [])
  assertEquals(empty.ready, false)
  assertEquals(empty.roles.map((r) => r.role), ['model', 'text-encoder', 'vae'])

  const full = planFor(t, [
    { id: '1', name: 'qwen_image_2.1_bf16.safetensors', kind: 'diffusion-model', family: 'qwen-image-2.1', format: 'safetensors' },
    { id: '2', name: 'qwen3vl_8b_bf16.safetensors', kind: 'text-encoder', family: 'qwen3-vl', format: 'safetensors' },
    { id: '3', name: 'qwen_image_2.1_vae_bf16.safetensors', kind: 'vae', family: 'qwen-image-2.1', format: 'safetensors' },
  ])
  assertEquals(full.ready, true)
  for (const role of full.roles) assertEquals(role.installed.length, 1)
})

test('planFor: a target with no requires is trivially ready', () => {
  const noReqTarget = { id: 'x', label: 'x', view: 'comfyui' as const, accepts: [] }
  assertEquals(planFor(noReqTarget, []).ready, true)
})

test('planFor: recommended roles are listed but never block ready', () => {
  const t = target('comfyui/sdxl-illustrious')
  const checkpointOnly = planFor(t, [{ id: '1', name: 'Nova Anime XL', kind: 'checkpoint', family: 'illustrious', format: 'safetensors' }])
  assertEquals(checkpointOnly.ready, true)
  assertEquals(checkpointOnly.roles.map((r) => [r.role, r.required, r.installed.length]), [['checkpoint', true, 1], ['vae', false, 0]])
  const withVae = planFor(t, [
    { id: '1', name: 'Nova Anime XL', kind: 'checkpoint', family: 'illustrious', format: 'safetensors' },
    { id: '2', name: 'sdxl-vae', kind: 'vae', family: 'sdxl', format: 'safetensors' },
  ])
  assertEquals(withVae.roles.find((r) => r.role === 'vae')?.installed.map((i) => i.name), ['sdxl-vae'])
})

test('comfyui/minimax-h3: model, lora, encoder, video VAE and audio VAE roles; everything but the LoRA is required', () => {
  const t = target('comfyui/minimax-h3')
  assertEquals((t.requires ?? []).map((r) => r.role), ['model', 'text-encoder', 'vae', 'audio-vae'])
  const level = (kind: 'diffusion-model' | 'checkpoint' | 'lora' | 'text-encoder' | 'vae', family: string) => fitFor({ kind, family, format: 'safetensors' }, t).level
  assertEquals(level('diffusion-model', 'minimax-h3'), 'native')
  assertEquals(level('checkpoint', 'minimax-h3'), 'native')
  assertEquals(level('lora', 'minimax-h3'), 'native')
  assertEquals(level('text-encoder', 'qwen3-vl-32b'), 'native')
  assertEquals(level('vae', 'minimax-h3'), 'native')
  assertEquals(level('vae', 'minimax-h3-audio'), 'native')
  assertEquals(level('text-encoder', 'qwen3-vl'), 'incompatible') // the 8B Qwen-Image encoder is not H3's
  assertEquals(level('diffusion-model', 'wan2.2'), 'incompatible')
  const plan = planFor(t, [
    { id: 'a', name: 'dit', kind: 'diffusion-model', family: 'minimax-h3', format: 'safetensors' },
    { id: 'b', name: 'enc', kind: 'text-encoder', family: 'qwen3-vl-32b', format: 'safetensors' },
    { id: 'c', name: 'vae', kind: 'vae', family: 'minimax-h3', format: 'safetensors' },
  ])
  assertEquals(plan.ready, false) // the audio VAE is missing
  assertEquals(plan.roles.filter((r) => r.installed.length === 0).map((r) => r.role), ['audio-vae'])
})

test('comfyui/minimax-h3: the Fun ControlNet patch and the style embeddings are accepted but never required', () => {
  const t = target('comfyui/minimax-h3')
  const level = (kind: 'model-patch' | 'embedding', family: string) => fitFor({ kind, family, format: 'safetensors' }, t).level
  assertEquals(level('model-patch', 'minimax-h3'), 'native')
  assertEquals(level('embedding', 'minimax-h3'), 'native')
  assertEquals(level('model-patch', 'qwen-image-2.1'), 'incompatible')
  assertEquals(level('embedding', 'sdxl'), 'incompatible')
  assertEquals((t.requires ?? []).some((r) => r.role === 'control-patch' || r.role === 'embedding'), false)
})

test('comfyui/minimax-music3: model, lora, its own encoder and the DAV VAE; everything but the LoRA is required', () => {
  const t = target('comfyui/minimax-music3')
  assertEquals((t.requires ?? []).map((r) => r.role), ['model', 'text-encoder', 'vae'])
  const level = (kind: 'diffusion-model' | 'checkpoint' | 'lora' | 'text-encoder' | 'vae', family: string) => fitFor({ kind, family, format: 'safetensors' }, t).level
  assertEquals(level('diffusion-model', 'minimax-music3'), 'native')
  assertEquals(level('checkpoint', 'minimax-music3'), 'native')
  assertEquals(level('lora', 'minimax-music3'), 'native')
  assertEquals(level('text-encoder', 'minimax-music3-text'), 'native')
  assertEquals(level('vae', 'minimax-music3'), 'native')
  assertEquals(level('text-encoder', 'qwen3-vl-32b'), 'incompatible') // H3's encoder is not Music 3's
  assertEquals(level('diffusion-model', 'minimax-h3'), 'incompatible')
  assertEquals(level('vae', 'minimax-h3-audio'), 'incompatible')
  const h3 = target('comfyui/minimax-h3')
  assertEquals(fitFor({ kind: 'diffusion-model', family: 'minimax-music3', format: 'safetensors' }, h3).level, 'incompatible')
  const plan = planFor(t, [
    { id: 'a', name: 'dit', kind: 'diffusion-model', family: 'minimax-music3', format: 'safetensors' },
    { id: 'b', name: 'enc', kind: 'text-encoder', family: 'minimax-music3-text', format: 'safetensors' },
    { id: 'c', name: 'dav', kind: 'vae', family: 'minimax-music3', format: 'safetensors' },
  ])
  assertEquals(plan.ready, true)
})

// --- Image engines of 2026-10 (plan Part B §4): accepts, requires and the plan of each -----------------------------

test('comfyui/flux3-klein: model and LoRA within flux3-klein, Qwen3-VL as the encoder, the FLUX.2 VAE; model, encoder and VAE required', () => {
  const t = target('comfyui/flux3-klein')
  assertEquals((t.requires ?? []).map((r) => r.role), ['model', 'text-encoder', 'vae'])
  const level = (kind: 'diffusion-model' | 'lora' | 'text-encoder' | 'vae', family: string) => fitFor({ kind, family, format: 'safetensors' }, t).level
  assertEquals(level('diffusion-model', 'flux3-klein'), 'native')
  assertEquals(level('lora', 'flux3-klein'), 'native')
  assertEquals(level('text-encoder', 'qwen3-vl'), 'native')
  assertEquals(level('vae', 'flux2'), 'native')
  assertEquals(level('diffusion-model', 'flux1-dev'), 'incompatible')
  assertEquals(level('text-encoder', 'qwen3'), 'incompatible') // Qwen3 is not Qwen3-VL
})

test('comfyui/moss-image: its Qwen3.5 encoder (not plain Qwen3), the FLUX.2 VAE; the four roles it needs', () => {
  const t = target('comfyui/moss-image')
  assertEquals((t.requires ?? []).map((r) => r.role), ['model', 'text-encoder', 'vae'])
  const level = (kind: 'diffusion-model' | 'text-encoder' | 'vae', family: string) => fitFor({ kind, family, format: 'safetensors' }, t).level
  assertEquals(level('diffusion-model', 'moss-image'), 'native')
  assertEquals(level('text-encoder', 'qwen3.5'), 'native')
  assertEquals(level('text-encoder', 'qwen3'), 'incompatible')
  assertEquals(level('vae', 'flux2'), 'native')
})

test('comfyui/fibo2: its Qwen3-VL encoder (not plain Qwen3), the FLUX.2 VAE; the three roles it needs', () => {
  const t = target('comfyui/fibo2')
  assertEquals((t.requires ?? []).map((r) => r.role), ['model', 'text-encoder', 'vae'])
  const level = (kind: 'diffusion-model' | 'lora' | 'text-encoder' | 'vae', family: string) => fitFor({ kind, family, format: 'safetensors' }, t).level
  assertEquals(level('diffusion-model', 'fibo2'), 'native')
  assertEquals(level('lora', 'fibo2'), 'native')
  assertEquals(level('text-encoder', 'qwen3-vl'), 'native')
  assertEquals(level('text-encoder', 'qwen3'), 'incompatible')
  assertEquals(level('vae', 'flux2'), 'native')
  assertEquals(level('diffusion-model', 'flux3-klein'), 'incompatible')
})

test('comfyui/anima: Qwen3 as the encoder and the Qwen-Image VAE; FLUX.2 is not its VAE', () => {
  const t = target('comfyui/anima')
  assertEquals((t.requires ?? []).map((r) => r.role), ['model', 'text-encoder', 'vae'])
  const level = (kind: 'diffusion-model' | 'lora' | 'text-encoder' | 'vae', family: string) => fitFor({ kind, family, format: 'safetensors' }, t).level
  assertEquals(level('diffusion-model', 'anima'), 'native')
  assertEquals(level('lora', 'anima'), 'native')
  assertEquals(level('text-encoder', 'qwen3'), 'native')
  assertEquals(level('vae', 'qwen-image'), 'native')
  assertEquals(level('vae', 'flux2'), 'incompatible')
})

test('comfyui/z-image: Turbo and base share it; Qwen3 and the FLUX.1 VAE; the Fun ControlNet is an optional patch', () => {
  const t = target('comfyui/z-image')
  assertEquals((t.requires ?? []).map((r) => r.role), ['model', 'text-encoder', 'vae'])
  const level = (kind: 'diffusion-model' | 'lora' | 'text-encoder' | 'vae' | 'model-patch', family: string) => fitFor({ kind, family, format: 'safetensors' }, t).level
  assertEquals(level('diffusion-model', 'z-image-turbo'), 'native')
  assertEquals(level('diffusion-model', 'z-image-base'), 'native')
  assertEquals(level('lora', 'z-image-base'), 'native')
  assertEquals(level('text-encoder', 'qwen3'), 'native')
  assertEquals(level('vae', 'flux1'), 'native')
  assertEquals(level('vae', 'flux1-dev'), 'incompatible')
  assertEquals(level('model-patch', 'z-image-turbo'), 'native')
  assertEquals((t.requires ?? []).some((r) => r.role === 'control-patch'), false)
})

test('comfyui/hidream-o1: a checkpoint of its own, nothing else required', () => {
  const t = target('comfyui/hidream-o1')
  assertEquals((t.requires ?? []).map((r) => r.role), ['checkpoint'])
  assertEquals(fitFor({ kind: 'checkpoint', family: 'hidream-o1', format: 'safetensors' }, t).level, 'native')
  assertEquals(fitFor({ kind: 'diffusion-model', family: 'hidream-o1', format: 'safetensors' }, t).level, 'incompatible')
})

test('comfyui/ideogram4: the DiT, Qwen3-VL as the encoder and the FLUX.2 VAE; all three required', () => {
  const t = target('comfyui/ideogram4')
  assertEquals((t.requires ?? []).map((r) => r.role), ['model', 'text-encoder', 'vae'])
  assertEquals(fitFor({ kind: 'diffusion-model', family: 'ideogram4', format: 'safetensors' }, t).level, 'native')
  assertEquals(fitFor({ kind: 'text-encoder', family: 'qwen3-vl', format: 'safetensors' }, t).level, 'native')
  assertEquals(fitFor({ kind: 'vae', family: 'flux2', format: 'safetensors' }, t).level, 'native')
})

test('comfyui/ponyv7: Pony V7 and its LoRAs native, AuraFlow LoRAs compatible; Pile-T5 XL; the SDXL VAE compatible only', () => {
  const t = target('comfyui/ponyv7')
  assertEquals((t.requires ?? []).map((r) => r.role), ['model', 'text-encoder', 'vae'])
  const level = (kind: 'diffusion-model' | 'lora' | 'text-encoder' | 'vae', family: string) => fitFor({ kind, family, format: 'safetensors' }, t).level
  assertEquals(level('diffusion-model', 'pony-v7'), 'native')
  assertEquals(level('lora', 'pony-v7'), 'native')
  assertEquals(level('lora', 'auraflow'), 'compatible')
  assertEquals(level('lora', 'pony'), 'incompatible') // SDXL Pony LoRAs are not Pony V7's
  assertEquals(level('text-encoder', 'pile-t5-xl'), 'native')
  assertEquals(level('text-encoder', 't5-xxl'), 'incompatible') // Flux's encoder is a different width
  assertEquals(level('vae', 'sdxl'), 'compatible')
  const plan = planFor(t, [
    { id: 'a', name: 'dit', kind: 'diffusion-model', family: 'pony-v7', format: 'safetensors' },
    { id: 'b', name: 'enc', kind: 'text-encoder', family: 'pile-t5-xl', format: 'safetensors' },
  ])
  assertEquals(plan.ready, false) // no VAE yet
  assertEquals(plan.roles.filter((r) => r.installed.length === 0).map((r) => r.role), ['vae'])
})

test('comfyui/chroma: Chroma and its LoRAs, T5-XXL, the FLUX.1 VAE; the width-2048 Pile-T5 is not Chroma\'s encoder', () => {
  const t = target('comfyui/chroma')
  assertEquals((t.requires ?? []).map((r) => r.role), ['model', 'text-encoder', 'vae'])
  const level = (kind: 'diffusion-model' | 'lora' | 'text-encoder' | 'vae', family: string) => fitFor({ kind, family, format: 'safetensors' }, t).level
  assertEquals(level('diffusion-model', 'chroma'), 'native')
  assertEquals(level('lora', 'chroma'), 'native')
  assertEquals(level('text-encoder', 't5-xxl'), 'native')
  assertEquals(level('text-encoder', 'pile-t5-xl'), 'incompatible')
  assertEquals(level('vae', 'flux1'), 'native')
  assertEquals(level('lora', 'flux1-dev'), 'incompatible') // Flux LoRAs are not offered on Chroma (their fit is unverified)
})

test('comfyui/minimax-h3-image: H3 Image DiT and VAE with the H3 encoder; H3 video LoRAs are compatible, H3 video DiTs and VAEs do not fit, nor do image files the video target', () => {
  const t = target('comfyui/minimax-h3-image')
  assertEquals((t.requires ?? []).map((r) => r.role), ['model', 'text-encoder', 'vae'])
  const level = (kind: 'diffusion-model' | 'lora' | 'text-encoder' | 'vae', family: string) => fitFor({ kind, family, format: 'safetensors' }, t).level
  assertEquals(level('diffusion-model', 'minimax-h3-image'), 'native')
  assertEquals(level('vae', 'minimax-h3-image'), 'native')
  assertEquals(level('text-encoder', 'qwen3-vl-32b'), 'native')
  assertEquals(level('lora', 'minimax-h3-image'), 'native')
  const videoLora = fitFor({ kind: 'lora', family: 'minimax-h3', format: 'safetensors' }, t)
  assertEquals([videoLora.level, videoLora.rule], ['compatible', 'lora-h3'])
  assert(videoLora.reason.includes('MiniMax H3 video'), videoLora.reason)
  assertEquals(level('lora', 'minimax-music3'), 'incompatible')
  assertEquals(level('diffusion-model', 'minimax-h3'), 'incompatible')
  assertEquals(level('vae', 'minimax-h3'), 'incompatible')
  const video = target('comfyui/minimax-h3')
  assertEquals(fitFor({ kind: 'diffusion-model', family: 'minimax-h3-image', format: 'safetensors' }, video).level, 'incompatible')
  assertEquals(fitFor({ kind: 'vae', family: 'minimax-h3-image', format: 'safetensors' }, video).level, 'incompatible')
})

test('comfyui/ideogram4.6, ming-image-0.2, ming-image-0.2-layer, sensenova-u1.6, kandinsky-imagesr: accept their roles natively', () => {
  const id46 = target('comfyui/ideogram4.6')
  assertEquals((id46.requires ?? []).map((r) => r.role), ['model', 'text-encoder', 'vae'])
  assertEquals(fitFor({ kind: 'diffusion-model', family: 'ideogram4.6', format: 'safetensors' }, id46).level, 'native')
  assertEquals(fitFor({ kind: 'diffusion-model', family: 'ideogram4', format: 'safetensors' }, id46).level, 'incompatible')
  assertEquals(fitFor({ kind: 'text-encoder', family: 'qwen3-vl', format: 'safetensors' }, id46).level, 'native')
  assertEquals(fitFor({ kind: 'vae', family: 'flux2', format: 'safetensors' }, id46).level, 'native')

  const ming = target('comfyui/ming-image-0.2')
  assertEquals(fitFor({ kind: 'diffusion-model', family: 'ming-image-0.2', format: 'safetensors' }, ming).level, 'native')
  assertEquals(fitFor({ kind: 'diffusion-model', family: 'ming-image-0.2-layer', format: 'safetensors' }, ming).level, 'incompatible')
  assertEquals(fitFor({ kind: 'text-encoder', family: 'ling-mini-2.0', format: 'safetensors' }, ming).level, 'native')

  const mingLayer = target('comfyui/ming-image-0.2-layer')
  assertEquals(fitFor({ kind: 'diffusion-model', family: 'ming-image-0.2-layer', format: 'safetensors' }, mingLayer).level, 'native')
  assertEquals(fitFor({ kind: 'text-encoder', family: 'ling-mini-2.0', format: 'safetensors' }, mingLayer).level, 'native')

  const sn = target('comfyui/sensenova-u1.6')
  assertEquals(fitFor({ kind: 'checkpoint', family: 'sensenova-u1.6', format: 'safetensors' }, sn).level, 'native')
  assertEquals(fitFor({ kind: 'lora', family: 'sensenova-u1.6', format: 'safetensors' }, sn).level, 'native')

  const sr = target('comfyui/kandinsky-imagesr')
  assertEquals(fitFor({ kind: 'diffusion-model', family: 'kandinsky-imagesr', format: 'safetensors' }, sr).level, 'native')
})
