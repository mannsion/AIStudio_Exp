import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { buildHfSearchParams, hfCursorFromLink } from '../mod.ts'
import type { HfSearchQuery } from '../../core/mod.ts'

test('buildHfSearchParams: every filter in the Hub\'s words — task, author, library and relation tags, license, size bucket', () => {
  const params = buildHfSearchParams({
    source: 'hf', q: ' flash ', author: 'unsloth', task: 'image-text-to-text', library: 'gguf', baseModel: 'Qwen/Qwen3.8-Flash-Next',
    relation: 'quantized', license: 'apache-2.0', tags: ['moe'], parameters: 'gt120b', sort: 'downloads', limit: 24,
  })
  assertEquals(params.get('search'), 'flash')
  assertEquals(params.get('author'), 'unsloth')
  assertEquals(params.get('pipeline_tag'), 'image-text-to-text')
  assertEquals(params.getAll('filter'), ['gguf', 'base_model:quantized:Qwen/Qwen3.8-Flash-Next', 'license:apache-2.0', 'moe'])
  assertEquals(params.get('num_parameters'), 'min:120B')
  assertEquals([params.get('sort'), params.get('direction'), params.get('limit')], ['downloads', '-1', '24'])
  // the facts the cards show come with the listing
  for (const field of ['siblings', 'gguf', 'safetensors', 'trendingScore', 'cardData']) assertEquals(params.getAll('expand[]').includes(field), true, field)
})

test('buildHfSearchParams: any relation is the plain base_model tag; a bounded bucket sends both ends', () => {
  const params = buildHfSearchParams({ source: 'hf', baseModel: 'Qwen/Qwen-Image-2.1', parameters: '1-3b' })
  assertEquals(params.getAll('filter'), ['base_model:Qwen/Qwen-Image-2.1'])
  assertEquals(params.get('num_parameters'), 'min:1B,max:3B')
})

test('buildHfSearchParams: trending is the default order; unknown sorts, relations and buckets are dropped', () => {
  const params = buildHfSearchParams({ source: 'hf', sort: 'stars', relation: 'fork', baseModel: 'a/b', parameters: 'huge' } as unknown as HfSearchQuery)
  assertEquals(params.get('sort'), 'trendingScore')
  assertEquals(params.getAll('filter'), ['base_model:a/b'])
  assertEquals(params.has('num_parameters'), false)
})

test('hfCursorFromLink: the opaque cursor value, never the URL', () => {
  const link = '<https://huggingface.co/api/models?search=qwen3&limit=2&sort=trendingScore&cursor=eyJ0IjoxfQ%3D%3D>; rel="next"'
  assertEquals(hfCursorFromLink(link), 'eyJ0IjoxfQ==')
  assertEquals(hfCursorFromLink(null), null)
  assertEquals(hfCursorFromLink('<https://huggingface.co/api/models?limit=2>; rel="next"'), null)
})
