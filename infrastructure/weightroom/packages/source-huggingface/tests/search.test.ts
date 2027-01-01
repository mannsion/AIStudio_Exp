import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { createHuggingFaceSource } from '../mod.ts'
import type { HfSearchHit } from '../../core/mod.ts'
import { startFakeHuggingFace } from './fake-server.ts'

async function searchWith(fixture: string, query: Parameters<ReturnType<typeof createHuggingFaceSource>['search']>[0], onRequest?: (req: Request) => void) {
  const server = startFakeHuggingFace({ search: fixture, onRequest })
  try {
    const page = await createHuggingFaceSource({ baseUrl: server.baseUrl }).search(query)
    return { page, origin: server.origin }
  } finally {
    await server.close()
  }
}

const byId = (hits: unknown[], id: string) => (hits as HfSearchHit[]).find((hit) => hit.id === id)!

test('search(): quantizations of a model — the Hub\'s facts on every hit', async () => {
  let seen: URLSearchParams | null = null
  const { page } = await searchWith(
    'search-quantized.json',
    { source: 'hf', baseModel: 'Qwen/Qwen3.8-Flash-Next', relation: 'quantized', sort: 'downloads' },
    (req) => { if (new URL(req.url).pathname === '/api/models') seen = new URL(req.url).searchParams },
  )
  assertEquals((seen as URLSearchParams | null)?.getAll('filter'), ['base_model:quantized:Qwen/Qwen3.8-Flash-Next'])
  const unsloth = byId(page.hits, 'unsloth/Qwen3.8-Flash-Next-GGUF')
  assertEquals(unsloth.kind, 'llm', 'GGUF of an image-text-to-text model: a language model')
  assertEquals(unsloth.family, 'qwen3.8-flash-next', 'from base_model: the family knows its HF repo')
  assertEquals(unsloth.hf.task, 'image-text-to-text')
  assertEquals(unsloth.hf.parameters, 176943899520)
  assertEquals(unsloth.hf.architecture, 'qwen4exp')
  assertEquals(unsloth.hf.baseModels, [{ repo: 'Qwen/Qwen3.8-Flash-Next', relation: 'quantized' }])
  assertEquals(unsloth.hf.quantizations[0], 'UD-IQ1_M')
  assert(unsloth.hf.quantizations.includes('UD-Q4_K_XL') && unsloth.hf.quantizations.includes('BF16'))
  assertEquals(unsloth.thumbnail, undefined, 'no card image: a text card')
  const fp8 = byId(page.hits, 'Qwen/Qwen3.8-Flash-Next-FP8')
  assertEquals(fp8.hf.dtypes, ['fp8-e4m3fn', 'bf16'], 'safetensors dtypes holding the weights, most first; tiny buffers left out')
  assertEquals(fp8.hf.quantizations, [])
  assertEquals(fp8.hf.library, 'transformers')
})

test('search(): text-to-image — widget thumbnails, gated repos, GGUF diffusion models, NSFW left out by default', async () => {
  const { page, origin } = await searchWith('search-text-to-image.json', { source: 'hf', task: 'text-to-image' })
  const ids = page.hits.map((hit) => hit.id)
  assertEquals(ids.includes('lopi999/Wan2.2-I2V_General-NSFW-LoRA'), false, 'not-for-all-audiences is left out unless NSFW is on')
  const gguf = byId(page.hits, 'unsloth/Qwen-Image-2.1-GGUF')
  assertEquals(gguf.kind, 'diffusion-model', 'GGUF of a text-to-image model is a diffusion model, not an LLM')
  assertEquals(gguf.family, 'qwen-image-2.1')
  assertEquals(gguf.thumbnail?.url, 'https://huggingface.co/unsloth/Qwen-Image-2.1-GGUF/resolve/main/assets/cafe.png')
  assertEquals(byId(page.hits, 'black-forest-labs/FLUX.1-dev').hf.gated, true)
  assertEquals(byId(page.hits, 'Qwen/Qwen-Image-2.1').kind, 'checkpoint', 'a diffusers pipeline')
  assertEquals(byId(page.hits, 'WarmBloodAban/Qwen-Image-2.1-LoRAs').hf.baseModels, [{ repo: 'Qwen/Qwen-Image-2.1', relation: 'adapter' }])
  assertEquals(byId(page.hits, 'Comfy-Org/Qwen-Image-2.1').hf.library, 'diffusion-single-file')
  assert(origin)

  const withNsfw = await searchWith('search-text-to-image.json', { source: 'hf', task: 'text-to-image', nsfw: true })
  const nsfw = byId(withNsfw.page.hits, 'lopi999/Wan2.2-I2V_General-NSFW-LoRA')
  assertEquals(nsfw.nsfw, true)
})

test('search(): the next page is the same query plus the Hub\'s cursor', async () => {
  const requests: URLSearchParams[] = []
  const server = startFakeHuggingFace({
    search: 'search-quantized.json',
    searchPageSize: 2,
    onRequest: (req) => { if (new URL(req.url).pathname === '/api/models') requests.push(new URL(req.url).searchParams) },
  })
  try {
    const source = createHuggingFaceSource({ baseUrl: server.baseUrl })
    const first = await source.search({ source: 'hf', library: 'gguf' })
    assertEquals(first.next, '2')
    const second = await source.search({ source: 'hf', library: 'gguf', cursor: first.next! })
    assertEquals(second.hits.length, 2)
    assert(second.hits[0].id !== first.hits[0].id)
    assertEquals(requests[1].get('cursor'), '2')
    assertEquals(requests[1].getAll('filter'), ['gguf'], 'the query is rebuilt, not a URL taken from the client')
  } finally {
    await server.close()
  }
})

test('vocabulary(): the Hub\'s own tasks (grouped), libraries and licenses', async () => {
  const server = startFakeHuggingFace({ tagsByType: 'models-tags-by-type.json' })
  try {
    const vocabulary = await createHuggingFaceSource({ baseUrl: server.baseUrl }).vocabulary()
    assert(vocabulary.source === 'hf')
    assertEquals(vocabulary.tasks.find((task) => task.id === 'text-to-image'), { id: 'text-to-image', label: 'Text-to-Image', group: 'cv' })
    assertEquals(vocabulary.tasks.find((task) => task.id === 'image-text-to-text')?.group, 'multimodal')
    assert(vocabulary.libraries.some((library) => library.id === 'diffusers'))
    assertEquals(vocabulary.licenses[0], { id: 'apache-2.0', label: 'apache-2.0' })
  } finally {
    await server.close()
  }
})

test('vocabulary(): the core lists when the Hub cannot be read', async () => {
  const server = startFakeHuggingFace({})
  try {
    const vocabulary = await createHuggingFaceSource({ baseUrl: server.baseUrl }).vocabulary()
    assert(vocabulary.source === 'hf' && vocabulary.tasks.some((task) => task.id === 'text-generation'))
  } finally {
    await server.close()
  }
})

test('detail(): the Hub\'s facts and the variants a person picks from', async () => {
  const server = startFakeHuggingFace({ repos: { 'unsloth/Qwen3.8-Flash-Next-GGUF': { model: 'model-gguf-split.json', tree: 'tree-gguf.json' } } })
  try {
    const detail = await createHuggingFaceSource({ baseUrl: server.baseUrl }).detail('unsloth/Qwen3.8-Flash-Next-GGUF')
    assertEquals(detail.hf?.baseModels, [{ repo: 'Qwen/Qwen3.8-Flash-Next', relation: 'quantized' }])
    const variants = detail.versions[0].variants ?? []
    assertEquals(variants.find((variant) => variant.recommended && variant.role === 'weights')?.label, 'UD-Q4_K_XL')
    assertEquals(detail.versions[0].files.find((file) => file.path === 'mmproj-F16.gguf')?.size, 904004000)
  } finally {
    await server.close()
  }
})
