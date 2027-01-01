import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { exampleLoras, modelDigest, plainText, promptTerms, promptThemes } from '../src/digest.ts'
import type { ModelDetail, RemoteImage } from '../src/types.ts'

/** A model page at a glance: plain text, the terms of example prompts, the LoRAs they use, and the digest itself. */

test('plainText: markup, images, links and URLs go, their words and paragraphs stay', () => {
  const text = plainText([
    '## Painterly XL', '', '> Made for **oil paint** looks.', '', '![cover](https://img/x.png) See [the guide](https://civitai.com/a) or https://example.com/x.',
    '<p>Use&nbsp;at 0.7 &amp; up</p><br>Thanks<!-- hidden -->',
  ].join('\n'))
  assertEquals(text, 'Painterly XL\nMade for oil paint looks.\nSee the guide or\nUse at 0.7 & up\nThanks')
})

test('promptTerms: tags and short phrases as they are, content words of prose, weights and LoRA calls taken off', () => {
  assertEquals(promptTerms('1girl, (silver armor:1.3), [night sky], <lora:Inked:0.8> red cloak'), ['1girl', 'silver armor', 'night sky', 'red cloak'])
  assertEquals(promptTerms('A knight standing in the ruined cathedral at dawn with banners'), ['knight', 'standing', 'ruined', 'cathedral', 'dawn', 'banners'])
})

test('promptThemes: counted once per prompt, most used first, boilerplate and excluded terms left out', () => {
  const prompts = ['masterpiece, best quality, knight, armor, armor', 'knight, castle, score_9', 'castle, knight, my_style']
  assertEquals(promptThemes(prompts, 10, ['MY_STYLE']), [{ term: 'knight', count: 3 }, { term: 'castle', count: 2 }, { term: 'armor', count: 1 }])
  assertEquals(promptThemes(prompts, 1), [{ term: 'knight', count: 3 }])
})

test('exampleLoras: listed LoRA resources and <lora:…> calls in the prompt, once each', () => {
  assertEquals(exampleLoras({
    resources: [{ type: 'lora', name: 'Inked' }, { type: 'model', name: 'Base' }],
    civitaiResources: [{ type: 'LORA', modelName: 'Watercolor' }],
    prompt: 'a cat <lora:Inked:0.8> <lora:Glow>',
  }), ['Inked', 'Watercolor', 'Glow'])
  assertEquals(exampleLoras({ prompt: 'no adapters' }), [])
})

const image = (nsfwLevel: number, meta?: Record<string, unknown>): RemoteImage => ({ url: `https://img/${Math.random()}`, nsfwLevel, kind: 'image', ...(meta ? { meta } : {}) })

test('modelDigest: reception, versions, the newest version, a cut description and what the examples show', () => {
  const detail: ModelDetail = {
    source: 'civitai', id: '7', name: 'Painterly XL', kind: 'lora', family: 'illustrious', tags: ['style', 'painterly'], nsfw: false,
    url: 'https://civitai.com/models/7', creator: { name: 'ana' }, stats: { downloads: 1200, likes: 300, rating: 4.8, ratingCount: 90, at: '2026-10-01T00:00:00Z' },
    card: `# Painterly XL\n\n${'Oil paint strokes. '.repeat(20)}`,
    versions: [
      {
        id: '72', name: 'v2', baseModel: 'Illustrious', family: 'illustrious', kind: 'lora', publishedAt: '2026-09-20T00:00:00Z', triggerWords: ['painterly'], earlyAccess: true,
        files: [
          { path: 'a', name: 'a.safetensors', size: 120, sha256: null, format: 'safetensors', url: 'https://x/a' },
          { path: 'b', name: 'b.safetensors', size: 300, sha256: null, format: 'safetensors', url: 'https://x/b' },
        ],
        images: [
          image(1, { prompt: 'painterly, knight, castle', steps: 28, cfgScale: 5, sampler: 'Euler a', resources: [{ type: 'lora', name: 'Glow' }] }),
          image(8, { prompt: 'painterly, knight', steps: 28, cfgScale: 5, sampler: 'Euler a' }),
        ],
      },
      { id: '71', name: 'v1', baseModel: 'SDXL 1.0', family: 'sdxl', kind: 'lora', triggerWords: [], files: [], images: [image(1)] },
    ],
    gallery: [image(16, { prompt: 'painterly, knight, <lora:Glow:0.5>' }), image(1)],
    cache: { at: '2026-10-10T00:00:00Z' },
  }
  const digest = modelDigest(detail, { terms: 2, descriptionChars: 40, exclude: ['painterly'] })
  assertEquals([digest.creator, digest.downloads, digest.rating, digest.ratingCount, digest.likes], ['ana', 1200, 4.8, 90, 300])
  assertEquals([digest.versions, digest.baseModels], [2, ['Illustrious', 'SDXL 1.0']])
  assertEquals(digest.newest, {
    id: '72', name: 'v2', publishedAt: '2026-09-20T00:00:00Z', baseModel: 'Illustrious', family: 'illustrious', triggerWords: ['painterly'], earlyAccess: true, sizeBytes: 300,
  })
  assertEquals(digest.description.length, 40)
  assert(digest.description.startsWith('Painterly XL\nOil paint') && digest.description.endsWith('…'))
  assertEquals([digest.examples.images, digest.examples.adult, digest.examples.prompts], [4, 2, 3], 'the newest version\'s images and the gallery; R and above are adult')
  assertEquals(digest.examples.themes, [{ term: 'knight', count: 3 }, { term: 'castle', count: 1 }], 'the excluded trigger word is not a theme')
  assertEquals(digest.examples.loras, [{ name: 'Glow', count: 2 }])
  assertEquals([digest.examples.recipe?.steps, digest.examples.recipe?.sampler], [28, 'euler_ancestral'])
  assertEquals(digest.cache, detail.cache)
})
