import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { TARGETS } from '../../core/mod.ts'
import { civitaiBaseModelsForFamily, civitaiTypesToFind } from '../../core/src/search.ts'
import type { FileVariant } from '../../core/mod.ts'
import { browseRoute } from '../src/lib/browse-route.ts'
import { decideRoute } from '../src/lib/navigation.ts'
import { readPersistentState, writePersistentState } from '../src/lib/persistent-state.ts'
import { variantFits } from '../src/lib/variant-fit.ts'

const route = browseRoute(['civitai', 'hf'])

test('browse route: the source and its open model, an HF repo\'s slash kept readable', () => {
  for (const [path, location] of [
    ['civitai', { source: 'civitai' }],
    ['civitai/376130', { source: 'civitai', id: '376130' }],
    ['hf/Comfy-Org/Qwen-Image-2.1', { source: 'hf', id: 'Comfy-Org/Qwen-Image-2.1' }],
    ['', {}],
  ] as const) {
    assertEquals(route.parse(path), location, path)
    assertEquals(route.format(route.parse(path)), path, 'format(parse(r)) is stable')
  }
  assertEquals(route.parse('github/a/b'), {}, 'an unknown source is the last source\'s results')
})

test('browse route: a host\'s find link names a target and role once; unknown targets and roles are dropped', () => {
  assertEquals(route.parse('civitai?target=comfyui/krea2&role=lora'), { source: 'civitai', find: { target: 'comfyui/krea2', role: 'lora' } })
  assertEquals(route.format(route.parse('civitai?target=comfyui/krea2&role=lora')), 'civitai?target=comfyui/krea2&role=lora')
  assertEquals(route.parse('civitai?target=comfyui/krea2&role=spaceship'), { source: 'civitai', find: { target: 'comfyui/krea2' } })
  assertEquals(route.parse('civitai?target=nowhere'), { source: 'civitai' })
  assertEquals(route.parse('civitai/376130?target=comfyui/krea2'), { source: 'civitai', id: '376130' }, 'an open model ignores a find')
  const searched = 'civitai?target=comfyui/krea2&role=lora&q=mecha+armor&sort=Most+Downloaded'
  assertEquals(route.parse(searched), { source: 'civitai', find: { target: 'comfyui/krea2', role: 'lora', q: 'mecha armor', sort: 'Most Downloaded' } }, 'an agent\'s search words and sort come along')
  assertEquals(route.parse(route.format(route.parse(searched))), route.parse(searched), 'and survive a round trip')
  assertEquals(route.parse('civitai?target=comfyui/krea2&sort=Loudest'), { source: 'civitai', find: { target: 'comfyui/krea2' } }, 'an unknown sort is dropped')
  // families and kinds in Weightroom's own vocabulary; unknown ids are dropped
  assertEquals(route.parse('civitai?family=krea2&kind=lora&kind=spaceship&q=neon'), { source: 'civitai', find: { families: ['krea2'], kinds: ['lora'], q: 'neon' } })
  assertEquals(route.format(route.parse('civitai?family=illustrious&family=sdxl&kind=checkpoint')), 'civitai?family=illustrious&family=sdxl&kind=checkpoint')
  assertEquals(civitaiTypesToFind('diffusion-model'), ['Checkpoint', 'UNet'], 'Civitai lists bare denoisers as Checkpoint')
  assertEquals(civitaiBaseModelsForFamily('krea2', { lineage: true }), ['Krea 2', 'Krea 2 Turbo'])
})

test('browse route: Back from a model shows that source\'s results; a bare #/browse shows Browse as it was left', () => {
  const opened = decideRoute({ route: 'hf/Qwen/Qwen3.8-Flash-Next', canonical: true }, { source: 'civitai' }, route)
  assertEquals(opened, { value: { source: 'hf', id: 'Qwen/Qwen3.8-Flash-Next' }, remember: true })
  const back = decideRoute({ route: 'hf', canonical: true }, opened.value, route)
  assertEquals(back.value, { source: 'hf' })
  assertEquals(decideRoute({ route: '', canonical: false }, opened.value, route), { value: opened.value, remember: false, canonicalize: 'hf/Qwen/Qwen3.8-Flash-Next' })
})

test('each source keeps its own filters: changing one never touches the other', () => {
  const store = new Map<string, string>()
  const prev = (globalThis as { localStorage?: Storage }).localStorage
  ;(globalThis as { localStorage?: Partial<Storage> }).localStorage = {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => { store.set(k, v) },
    removeItem: (k: string) => { store.delete(k) },
  }
  const keys = ['browse.civitai.filters', 'browse.hf.filters']
  try {
    writePersistentState('browse.civitai.filters', { q: 'ink', types: ['LORA'], baseModels: ['Illustrious'], username: '', tag: '' })
    writePersistentState('browse.hf.filters', { q: '', author: '', baseModel: 'Qwen/Qwen3.8-Flash-Next', relation: 'quantized' })
    writePersistentState('browse.hf.filters', { q: 'gguf', author: '', baseModel: 'Qwen/Qwen3.8-Flash-Next', relation: 'quantized' })
    assertEquals(readPersistentState<{ types: string[] }>('browse.civitai.filters', { types: [] }).types, ['LORA'])
  } finally {
    for (const key of keys) writePersistentState(key, undefined)
    if (prev === undefined) delete (globalThis as { localStorage?: Storage }).localStorage
    else (globalThis as { localStorage?: Storage }).localStorage = prev
  }
})

function variant(partial: Partial<FileVariant> & Pick<FileVariant, 'files' | 'format'>): FileVariant {
  return { id: partial.files[0], label: partial.files[0], group: 'g', role: 'weights', layout: 'single', size: 1, ...partial }
}

test('variantFits: a component repo\'s files fit by their own folder and name, not the repo\'s base model', () => {
  // Comfy-Org/Qwen-Image-2.1 layout: the card says Qwen-Image 2.1 for the whole repo
  const base = { kind: null, family: 'qwen-image-2.1' }
  const fit = (files: string[], target: string) => variantFits(variant({ files, format: 'safetensors' }), base, TARGETS).find((item) => item.target === target)?.level
  assertEquals(fit(['diffusion_models/qwen_image_2.1_bf16.safetensors'], 'comfyui/qwen-image-2.1'), 'native')
  assertEquals(fit(['split_files/vae/qwen_image_2.1_vae_bf16.safetensors'], 'comfyui/qwen-image-2.1'), 'native', 'a ComfyUI folder below another folder still counts')
  assertEquals(fit(['text_encoders/qwen3vl_8b_bf16.safetensors'], 'comfyui/qwen-image-2.1'), 'native', 'the encoder is Qwen3-VL by its name')
})

test('variantFits: GGUF quants of a model, and its projector', () => {
  const base = { kind: 'llm' as const, family: 'qwen3.8-flash-next' }
  const quant = variant({ files: ['UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf'], format: 'gguf', quantization: 'UD-IQ3_XXS', layout: 'split' })
  assertEquals(variantFits(quant, base, TARGETS).find((item) => item.target === 'strata/qwen3.8-flash-next')?.level, 'native')
  const projector = variant({ files: ['mmproj-F16.gguf'], format: 'gguf', role: 'projector' })
  assertEquals(variantFits(projector, base, TARGETS).find((item) => item.target === 'strata/qwen3.8-flash-next')?.level, 'compatible')
  assertEquals(variantFits(variant({ files: ['x.safetensors'], format: 'safetensors' }), { kind: null, family: null }, TARGETS), [], 'nothing known: no claims')
})
