import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { civitaiBaseModelsForFamily, civitaiTypesForKind } from '../mod.ts'
import { buildCivitaiSearchParams, missingWords } from '../src/query.ts'
import type { CivitaiSearchQuery } from '../../core/mod.ts'

test('civitaiTypesForKind: lora maps to every Civitai LoRA-ish type', () => {
  const types = civitaiTypesForKind('lora')
  assertEquals(types.includes('LORA'), true)
  assertEquals(types.includes('LoCon'), true)
  assertEquals(types.includes('DoRA'), true)
})

test('civitaiTypesForKind: the newer Civitai types map to their kinds', () => {
  assertEquals(civitaiTypesForKind('text-encoder').includes('TextEncoder'), true)
  assertEquals(civitaiTypesForKind('diffusion-model'), ['UNet'])
  assertEquals(civitaiTypesForKind('llm').includes('LLM'), true)
  assertEquals(civitaiTypesForKind('ipadapter'), [])
})

test('civitaiBaseModelsForFamily: known family round-trips to its Civitai label(s), the lineage includes descendants', () => {
  assertEquals(civitaiBaseModelsForFamily('illustrious'), ['Illustrious'])
  const lineage = civitaiBaseModelsForFamily('sdxl', { lineage: true })
  for (const label of ['SDXL 1.0', 'Illustrious', 'NoobAI', 'Pony']) assertEquals(lineage.includes(label), true, label)
})

test('buildCivitaiSearchParams: never emits `page`, even with cursor + query together', () => {
  const params = buildCivitaiSearchParams({ source: 'civitai', q: 'ink', cursor: 'abc', limit: 10 })
  assertEquals(params.has('page'), false)
  assertEquals(params.get('query'), 'ink')
  assertEquals(params.get('cursor'), 'abc')
  assertEquals(params.get('limit'), '10')
})

test('buildCivitaiSearchParams: types, base models, sort, period, checkpoint type, creator and tag go as Civitai names them', () => {
  const params = buildCivitaiSearchParams({
    source: 'civitai', types: ['LORA', 'LoCon', 'LORA'], baseModels: ['Pony', 'Illustrious'], sort: 'Most Downloaded', period: 'Month',
    checkpointType: 'Trained', username: ' w4r10ck ', tag: 'style', nsfw: true,
  })
  assertEquals(params.getAll('types'), ['LORA', 'LoCon'])
  assertEquals(params.getAll('baseModels'), ['Pony', 'Illustrious'])
  assertEquals(params.get('sort'), 'Most Downloaded')
  assertEquals(params.get('period'), 'Month')
  assertEquals(params.get('checkpointType'), 'Trained')
  assertEquals(params.get('username'), 'w4r10ck')
  assertEquals(params.get('tag'), 'style')
  assertEquals(params.get('nsfw'), 'true')
})

test('buildCivitaiSearchParams: values Civitai would refuse with a 400 are dropped; NSFW is off unless asked', () => {
  const params = buildCivitaiSearchParams({ source: 'civitai', sort: 'Most Buzz', period: 'Decade', checkpointType: 'Fused' } as unknown as CivitaiSearchQuery)
  assertEquals(params.has('sort'), false)
  assertEquals(params.has('period'), false)
  assertEquals(params.has('checkpointType'), false)
  assertEquals(params.get('nsfw'), 'false')
})

test('buildCivitaiSearchParams: no sort lets Civitai apply its own order (relevance for a text query)', () => {
  const params = buildCivitaiSearchParams({ source: 'civitai', q: 'x' })
  assertEquals(params.has('sort'), false)
})

test('with NSFW off, results are capped by Civitai\'s own rating, not just the creator flag', async () => {
  const { withinRating } = await import('../src/client.ts')
  const models = [{ nsfwLevel: 1 }, { nsfwLevel: 3 }, { nsfwLevel: 7 }, { nsfwLevel: 31 }, {}]
  const keep = (query: Parameters<typeof withinRating>[0]) => models.filter(withinRating(query)).map((model) => model.nsfwLevel ?? 0).join()
  if (keep({ source: 'civitai' }) !== '1,3,0') throw new Error(keep({ source: 'civitai' }))
  if (keep({ source: 'civitai', safeRating: 'pg' }) !== '1,0') throw new Error('pg')
  if (keep({ source: 'civitai', safeRating: 'r' }) !== '1,3,7,0') throw new Error('r')
  if (keep({ source: 'civitai', safeRating: 'creator' }) !== '1,3,7,31,0') throw new Error('creator')
  if (keep({ source: 'civitai', nsfw: true }) !== '1,3,7,31,0') throw new Error('nsfw on shows everything')
})

test('with NSFW on, the rating keeps all, adult only, or one rating exactly by the highest level', async () => {
  const { withinRating } = await import('../src/client.ts')
  const models = [{ nsfwLevel: 1 }, { nsfwLevel: 3 }, { nsfwLevel: 7 }, { nsfwLevel: 15 }, { nsfwLevel: 31 }, { nsfwLevel: 1, nsfw: true }, {}]
  const keep = (rating: Parameters<typeof withinRating>[0]['rating']) =>
    models.filter(withinRating({ source: 'civitai', nsfw: true, rating })).map((model) => `${model.nsfwLevel ?? 0}${model.nsfw ? 'f' : ''}`).join()
  assertEquals(keep(undefined), '1,3,7,15,31,1f,0')
  assertEquals(keep('all'), '1,3,7,15,31,1f,0')
  assertEquals(keep('nsfw'), '7,15,31,1f', 'adult: rated R or above, or flagged by the creator')
  assertEquals(keep('r'), '7')
  assertEquals(keep('x'), '15')
  assertEquals(keep('xxx'), '31')
  // a rating sent with NSFW off is ignored: the safe rating decides
  assertEquals(models.filter(withinRating({ source: 'civitai', rating: 'xxx' })).map((model) => model.nsfwLevel ?? 0).join(), '1,3,1,0')
})

test('with NSFW off, hidden words in a name or tags leave the model out', async () => {
  const { withinRating } = await import('../src/client.ts')
  const models = [{ nsfwLevel: 1, name: 'PornMaster Age Slider', tags: ['age'] }, { nsfwLevel: 1, name: 'Ink', tags: ['NSFW'] }, { nsfwLevel: 1, name: 'Fox', tags: [] }]
  const names = (query: Parameters<typeof withinRating>[0]) => models.filter(withinRating(query)).map((model) => model.name).join()
  if (names({ source: 'civitai', hiddenWords: ['porn', 'nsfw'] }) !== 'Fox') throw new Error('hidden')
  if (names({ source: 'civitai', nsfw: true, hiddenWords: ['porn'] }) !== 'PornMaster Age Slider,Ink,Fox') throw new Error('nsfw on')
})

test('missingWords: a word is mentioned where a word of the model\'s text starts with it, in its name, tags, versions or description', () => {
  const model = (name: string, extra: Record<string, unknown> = {}) => ({ id: 1, name, type: 'LORA', nsfw: false, tags: [], modelVersions: [{ id: 2, name: 'v1.0', trainedWords: [] }], ...extra }) as never
  assertEquals(missingWords(model('Pink lights'), ['ink']), ['ink'])
  assertEquals(missingWords(model('Inkling v2'), ['ink']), [])
  assertEquals(missingWords(model('Brushes', { description: '<p>soft <b>watercolor</b> washes</p>' }), ['brush', 'watercolor', 'gouache']), ['gouache'])
  assertEquals(missingWords(model('Qwen 2.1 style', { tags: ['细节调整'] }), ['2.1', '调整']), [])
})
