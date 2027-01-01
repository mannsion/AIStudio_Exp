import { test } from 'bun:test'
import { assert, assertEquals, assertFalse } from '@weightroom/core/test-assert'
import {
  familyFromCivitaiBaseModel,
  familyFromHf,
  familyLineage,
  familyOverrideClaim,
  getFamily,
  isWithin,
  MODEL_FAMILY_OVERRIDES,
} from '../src/families.ts'

test('familyLineage: self first, then ancestors to the root', () => {
  assertEquals(familyLineage('noobai'), ['noobai', 'illustrious', 'sdxl'])
  assertEquals(familyLineage('illustrious'), ['illustrious', 'sdxl'])
  assertEquals(familyLineage('sdxl'), ['sdxl'])
  assertEquals(familyLineage('does-not-exist'), [])
})

test('isWithin: lineage both ways and non-lineage', () => {
  assert(isWithin('noobai', 'sdxl'))
  assert(isWithin('illustrious', 'sdxl'))
  assert(isWithin('sdxl', 'sdxl')) // a family is within itself
  assertFalse(isWithin('sdxl', 'illustrious')) // the ancestor is not within the descendant
  assertFalse(isWithin('pony', 'illustrious')) // siblings
  assertFalse(isWithin(null, 'sdxl'))
})

test('krea2 is not nested under sdxl (real tensor/metadata evidence contradicts it)', () => {
  const krea2 = getFamily('krea2')
  assertEquals(krea2?.parent, undefined)
  assertFalse(isWithin('krea2', 'sdxl'))
})

test('chroma is Flux-derived (parent flux1), confirmed by real double_blocks/single_blocks tensors', () => {
  assert(isWithin('chroma', 'flux1'))
})

test('familyFromCivitaiBaseModel: exact live Civitai baseModel strings', () => {
  assertEquals(familyFromCivitaiBaseModel('Illustrious'), 'illustrious')
  assertEquals(familyFromCivitaiBaseModel('NoobAI'), 'noobai')
  assertEquals(familyFromCivitaiBaseModel('Pony'), 'pony')
  assertEquals(familyFromCivitaiBaseModel('SDXL 1.0'), 'sdxl')
  assertEquals(familyFromCivitaiBaseModel('Flux.1 D'), 'flux1-dev')
  assertEquals(familyFromCivitaiBaseModel('Flux.1 Kontext'), 'flux1-kontext')
  assertEquals(familyFromCivitaiBaseModel('Flux.1 Krea'), 'flux1-krea')
  assertEquals(familyFromCivitaiBaseModel('Chroma'), 'chroma')
  assertEquals(familyFromCivitaiBaseModel('Krea 2'), 'krea2')
  assertEquals(familyFromCivitaiBaseModel('Qwen 2.1'), 'qwen-image-2.1')
  assertEquals(familyFromCivitaiBaseModel('SVD XT'), 'svd')
  assertEquals(familyFromCivitaiBaseModel('  illustrious  '), 'illustrious') // trimmed, case-insensitive
  assertEquals(familyFromCivitaiBaseModel('Not A Real Base Model'), null)
})

test('familyFromCivitaiBaseModel: new lineages confirmed live against GET /api/v1/enums 2026-10-05', () => {
  assertEquals(familyFromCivitaiBaseModel('LTXV'), 'ltxv')
  assertEquals(familyFromCivitaiBaseModel('LTXV2'), 'ltxv')
  assertEquals(familyFromCivitaiBaseModel('LTXV 2.3'), 'ltxv')
  assertEquals(familyFromCivitaiBaseModel('LTXV 2.5'), 'ltxv')
  assertEquals(familyFromCivitaiBaseModel('Hunyuan Video'), 'hunyuan-video')
  assertEquals(familyFromCivitaiBaseModel('Flux.2 D'), 'flux2')
  assertEquals(familyFromCivitaiBaseModel('Flux.2 Klein 9B'), 'flux2')
  assertEquals(familyFromCivitaiBaseModel('Qwen 2'), 'qwen-image-2')
  assertEquals(familyFromCivitaiBaseModel('Qwen 3'), 'qwen3')
  assertEquals(familyFromCivitaiBaseModel('Hunyuan3D'), 'hunyuan3d')
  assertEquals(familyFromCivitaiBaseModel('Trellis.2'), 'trellis')
})

test('ltxv/hunyuan-video/flux2/trellis are their own top-level lineages (no unfounded parenting)', () => {
  assertEquals(getFamily('ltxv')?.parent, undefined)
  assertEquals(getFamily('hunyuan-video')?.parent, undefined)
  assertEquals(getFamily('flux2')?.parent, undefined)
  assertEquals(getFamily('trellis')?.parent, undefined)
  assertEquals(getFamily('qwen-image-2')?.parent, 'qwen-image')
})

test('familyFromHf: base_model wins over tags, both produce claims', () => {
  const r = familyFromHf({
    baseModel: 'black-forest-labs/FLUX.1-dev',
    tags: ['flux', 'diffusers'],
  })
  assertEquals(r.family, 'flux1-dev')
  assert(r.claims.some((c) => c.from.startsWith('hf.base_model')))

  const tagsOnly = familyFromHf({ tags: ['chroma'] })
  assertEquals(tagsOnly.family, 'chroma')
  assertEquals(tagsOnly.claims[0].weight, 0.4)

  const none = familyFromHf({ tags: ['text-to-image'] })
  assertEquals(none.family, null)
  assertEquals(none.claims.length, 0)
})

test('MiniMax H3: its own video family, an audio child, and a Qwen3-VL 32B encoder that is not an H3 model', () => {
  const h3 = getFamily('minimax-h3')
  assertEquals([h3?.modality, h3?.parent], ['video', undefined])
  assertEquals([getFamily('minimax-h3-audio')?.parent, getFamily('minimax-h3-audio')?.modality], ['minimax-h3', 'audio'])
  assert(isWithin('minimax-h3-audio', 'minimax-h3'))
  assertEquals(familyLineage('qwen3-vl-32b'), ['qwen3-vl-32b', 'qwen3-vl', 'qwen3'])
  assertFalse(isWithin('qwen3-vl-32b', 'minimax-h3'))
  assertFalse(isWithin('minimax-h3', 'wan'))
  assertEquals(familyFromCivitaiBaseModel('MiniMax H3'), 'minimax-h3')
  assertEquals(familyFromHf({ baseModel: 'MiniMaxAI/MiniMax-H3' }).family, 'minimax-h3')
  assertEquals(familyFromHf({ tags: ['minimax-h3', 'text-to-video'] }).family, 'minimax-h3')
})

test('MiniMax Music 3: its own audio family with a text-encoder child, separate from H3', () => {
  const music = getFamily('minimax-music3')
  assertEquals([music?.modality, music?.parent], ['audio', undefined])
  assertEquals([getFamily('minimax-music3-text')?.parent, getFamily('minimax-music3-text')?.modality], ['minimax-music3', 'text'])
  assertEquals(familyLineage('minimax-music3-text'), ['minimax-music3-text', 'minimax-music3'])
  assertFalse(isWithin('minimax-music3', 'minimax-h3'))
  assertFalse(isWithin('minimax-h3', 'minimax-music3'))
  assertEquals(familyFromCivitaiBaseModel('MiniMax Music 3'), 'minimax-music3')
  assertEquals(familyFromCivitaiBaseModel('MiniMax H3'), 'minimax-h3')
})

test('image engines of 2026-10: exact Civitai baseModel strings (checked 2026-10-19)', () => {
  assertEquals(familyFromCivitaiBaseModel('Flux.3 Klein'), 'flux3-klein')
  assertEquals(familyFromCivitaiBaseModel('Flux.3 Klein-base'), 'flux3-klein')
  assertEquals(familyFromCivitaiBaseModel('Flux.3'), 'flux3-klein') // what its LoRAs carry
  assertEquals(familyFromCivitaiBaseModel('MOSS Image'), 'moss-image')
  assertEquals(familyFromCivitaiBaseModel('MOSS Image Base'), 'moss-image')
  assertEquals(familyFromCivitaiBaseModel('Anima'), 'anima')
  assertEquals(familyFromCivitaiBaseModel('ZImageTurbo'), 'z-image-turbo')
  assertEquals(familyFromCivitaiBaseModel('ZImageBase'), 'z-image-base')
  assertEquals(familyFromCivitaiBaseModel('HiDream-O1'), 'hidream-o1')
  assertEquals(familyFromCivitaiBaseModel('AuraFlow'), 'auraflow')
  assertEquals(familyFromCivitaiBaseModel('Pony V7'), 'pony-v7')
  // newly mapped Civitai base models for supported engines:
  assertEquals(familyFromCivitaiBaseModel('Krea 2 Turbo'), 'krea2')
  assertEquals(familyFromCivitaiBaseModel('Ideogram 4.0'), 'ideogram4')
  assertEquals(familyFromCivitaiBaseModel('Ideogram 4.6'), 'ideogram4.6')
  assertEquals(familyFromCivitaiBaseModel('Fibo 2.0'), 'fibo2')
  assertEquals(familyFromCivitaiBaseModel('Fibo 2.0 Turbo'), 'fibo2')
  assertEquals(familyFromCivitaiBaseModel('Ming Image Design 0.1'), 'ming-image-0.2')
  assertEquals(familyFromCivitaiBaseModel('Ming Image Design Layer 0.1'), 'ming-image-0.2-layer')
  assertEquals(familyFromCivitaiBaseModel('SDXL Turbo'), 'sdxl')
  assertEquals(familyFromCivitaiBaseModel('SDXL Distilled'), 'sdxl')
  // still unmapped: HiDream I1 is its own family, Flux 3 Video has no open weights
  assertEquals(familyFromCivitaiBaseModel('HiDream'), null)
  assertEquals(familyFromCivitaiBaseModel('Flux 3 Video'), null)
  assertEquals(familyFromCivitaiBaseModel('Krea 3'), null)
})

test('image engines of 2026-10: Hugging Face base_model repos (the Hub repos the cards name)', () => {
  const hf = (repo: string) => familyFromHf({ baseModel: repo }).family
  assertEquals(hf('black-forest-labs/flux-3-image-klein'), 'flux3-klein')
  assertEquals(hf('black-forest-labs/flux-3-image-klein-base'), 'flux3-klein')
  assertEquals(hf('OpenMOSS-Team/MOSS-Image-SFT'), 'moss-image')
  assertEquals(hf('OpenMOSS-Team/MOSS-Image-Base'), 'moss-image')
  assertEquals(hf('briaai/Fibo-2.0-dev'), 'fibo2')
  assertEquals(hf('briaai/Fibo-2.0-edit-turbo'), 'fibo2')
  assertEquals(hf('circlestone-labs/Anima'), 'anima')
  assertEquals(hf('Tongyi-MAI/Z-Image-Turbo'), 'z-image-turbo')
  assertEquals(hf('Tongyi-MAI/Z-Image'), 'z-image-base')
  assertEquals(hf('HiDream-ai/HiDream-O1-Image'), 'hidream-o1')
  assertEquals(hf('HiDream-ai/HiDream-O1-Image-Dev'), 'hidream-o1')
  assertEquals(hf('ideogram-ai/ideogram-4-fp8'), 'ideogram4')
  assertEquals(hf('ideogram-ai/Ideogram-4.6-dev'), 'ideogram4.6')
  assertEquals(hf('inclusionAI/Ming-Image-0.2-Design'), 'ming-image-0.2')
  assertEquals(hf('inclusionAI/Ming-Image-0.2-Design-Layer'), 'ming-image-0.2-layer')
  assertEquals(hf('sensenova/SenseNova-U1.6-8B-MoT'), 'sensenova-u1.6')
  assertEquals(hf('kandinskylab/Kandinsky-ImageSR-2.0'), 'kandinsky-imagesr')
  assertEquals(hf('Qwen/Qwen-Image-2.1-Turbo'), 'qwen-image-2.1')
  assertEquals(hf('Comfy-Org/Krea-2'), 'krea2')
  assertEquals(hf('purplesmartai/pony-v7-base'), 'pony-v7')
  // the prompt upsampler of FLUX 3 is a Qwen3.5-9B fine-tune: its card names Qwen3.5, never the Klein image family
  assertEquals(hf('black-forest-labs/flux-3-image-klein-pup'), null)
})

test('image engines of 2026-10: lineage (Z-Image children, Pony V7 under AuraFlow, bigASP under SDXL, Qwen3.5 under Qwen3)', () => {
  assertEquals(familyLineage('z-image-turbo'), ['z-image-turbo', 'z-image'])
  assertEquals(familyLineage('z-image-base'), ['z-image-base', 'z-image'])
  assertEquals(familyLineage('pony-v7'), ['pony-v7', 'auraflow'])
  assertEquals(familyLineage('bigasp'), ['bigasp', 'sdxl'])
  assertEquals(familyLineage('qwen3.5'), ['qwen3.5', 'qwen3'])
  assertEquals(familyLineage('flux3-klein'), ['flux3-klein'])
  assertEquals(familyLineage('moss-image'), ['moss-image'])
  assertEquals(familyLineage('fibo2'), ['fibo2'])
  assertEquals(familyLineage('anima'), ['anima'])
  assertEquals(familyLineage('hidream-o1'), ['hidream-o1'])
  assertEquals(familyLineage('ideogram4'), ['ideogram4'])
  assertEquals(familyLineage('pile-t5-xl'), ['pile-t5-xl'])
  assertEquals(familyLineage('t5-xxl'), ['t5-xxl']) // Flux's and Chroma's encoder: a different width, a different family
  assertFalse(isWithin('pony-v7', 'sdxl')) // Pony V7 is an AuraFlow model, not SDXL
  assertFalse(isWithin('pony', 'auraflow'))
  assertFalse(isWithin('z-image', 'flux1'))
})

test('MODEL_FAMILY_OVERRIDES: keyed by civitai:<modelId>, every value a real family', () => {
  for (const [key, family] of Object.entries(MODEL_FAMILY_OVERRIDES)) {
    assert(/^civitai:\d+$/.test(key), `${key} is not a Civitai model key`)
    assert(getFamily(family), `${key} names no family "${family}"`)
  }
  assertEquals(MODEL_FAMILY_OVERRIDES['civitai:502468'], 'bigasp') // bigASP (v2.0 is version 991916; v1.0 shares the page)
  assertEquals(MODEL_FAMILY_OVERRIDES['civitai:1789765'], 'bigasp') // bigASP v2.5 (version 2025412, base model Other)
  assertEquals(familyOverrideClaim('civitai:502468'), {
    attr: 'family',
    value: 'bigasp',
    from: 'override:civitai:502468',
    weight: 0.9,
  })
  assertEquals(familyOverrideClaim('civitai:1'), null)
  assertEquals(familyOverrideClaim('hf:fancyfeast/bigaspv2-5'), null)
})

test('MiniMax H3 Image: its own image family, not within the H3 video family the video target accepts', () => {
  assertEquals(familyFromHf({ baseModel: 'MiniMaxAI/MiniMax-H3-Image' }).family, 'minimax-h3-image')
  assertEquals(familyFromCivitaiBaseModel('MiniMax H3 Image'), 'minimax-h3-image')
  assertEquals(familyFromCivitaiBaseModel('MiniMax H3'), 'minimax-h3')
  assertEquals(familyFromHf({ baseModel: 'MiniMaxAI/MiniMax-H3' }).family, 'minimax-h3')
  assertEquals(familyLineage('minimax-h3-image'), ['minimax-h3-image'])
  assertEquals(getFamily('minimax-h3-image')?.modality, 'image')
  assertFalse(isWithin('minimax-h3-image', 'minimax-h3'))
  assertFalse(isWithin('minimax-h3', 'minimax-h3-image'))
})
