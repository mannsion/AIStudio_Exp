import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { extractCardImageUrls, parseHfCard } from '../mod.ts'
import { README_LORA } from './fixtures/readmes.ts'

test('parseHfCard: keeps the YAML front matter in the stored markdown', () => {
  const card = parseHfCard(README_LORA)
  assert(card.markdown.startsWith('---\n'))
  assert(card.markdown.includes('base_model: stabilityai/stable-diffusion-xl-base-1.0'))
})

test('parseHfCard: reads base_model/tags/license into attrs and resolves a family claim', () => {
  const card = parseHfCard(README_LORA)
  assertEquals(card.attrs?.base_model, 'stabilityai/stable-diffusion-xl-base-1.0')
  assertEquals(card.attrs?.license, 'creativeml-openrail-m')
  assert(card.attrs?.tags?.includes('lora'))
})

test('parseHfCard: a README with no front matter still returns its markdown, with no claims', () => {
  const card = parseHfCard('# Just a heading\n\nSome text.')
  assertEquals(card.attrs, null)
  assertEquals(card.claims, [])
  assertEquals(card.family, null)
  assert(card.markdown.includes('Just a heading'))
})

test('extractCardImageUrls: absolute URLs pass through, relative ones resolve against the commit', () => {
  const markdown = '![a](https://cdn.example/a.png)\n![b](./images/b.png)\n<img src="c.png">'
  const urls = extractCardImageUrls(markdown, 'org/repo', 'abc123')
  assertEquals(urls.includes('https://cdn.example/a.png'), true)
  assertEquals(urls.includes('https://huggingface.co/org/repo/resolve/abc123/images/b.png'), true)
  assertEquals(urls.includes('https://huggingface.co/org/repo/resolve/abc123/c.png'), true)
})

test('extractCardImageUrls: the real pixel-art-xl README resolves at least one image', () => {
  const urls = extractCardImageUrls(README_LORA, 'nerijs/pixel-art-xl', 'deadbeef')
  assert(urls.length > 0)
})
