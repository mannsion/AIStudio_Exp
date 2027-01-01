import { readFileSync } from 'node:fs'
import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import { fileURLToPath as fromFileUrl } from 'node:url'
import { civitaiHtmlToMarkdown, civitaiImageWidth, toGalleryImage, toModelDetail, toResolution, toSearchHit } from '../mod.ts'
import type { CivitaiModel, CivitaiModelsPage, CivitaiModelVersionDetail } from '../mod.ts'

const FIXTURES = fromFileUrl(new URL('./fixtures/', import.meta.url))
function load<T>(name: string): T {
  return JSON.parse(readFileSync(join(FIXTURES, name), 'utf8')) as T
}

test('civitaiHtmlToMarkdown: converts Civitai description HTML to markdown', () => {
  const md = civitaiHtmlToMarkdown('<p>Adds <b>fine detail</b> to SDXL generations.</p>')
  assert(md.includes('**fine detail**'))
})

test('toModelDetail: maps a LORA model to core ModelDetail', () => {
  const model = load<CivitaiModel>('model-detail.json')
  const detail = toModelDetail(model)
  assertEquals(detail.source, 'civitai')
  assertEquals(detail.id, '122359')
  assertEquals(detail.kind, 'lora')
  assertEquals(detail.family, 'sdxl') // baseModel 'SDXL 1.0'
  assertEquals(detail.versions.length, model.modelVersions.length)
  assert(detail.card?.includes('fine detail'))
  assertEquals(detail.license?.derivatives, true)
  assertEquals(detail.license?.credit, true) // allowNoCredit: false → credit required
  assertEquals(detail.creator?.name, 'w4r10ck')
  assertEquals(detail.url, 'https://civitai.com/models/122359')
})

test('toModelDetail: the card is the whole page — model description, every version\'s notes (latest first), then the details', () => {
  const model: CivitaiModel = {
    ...load<CivitaiModel>('model-detail.json'),
    description: '<p>Prompt with <b>ink wash</b> at 0.8.</p>',
    modelVersions: [
      { ...load<CivitaiModel>('model-detail.json').modelVersions[0], id: 2, name: 'v2', baseModel: 'Illustrious', description: '<p>Lower CFG.</p>', trainedWords: ['ink wash'], clipSkip: 2 },
      { ...load<CivitaiModel>('model-detail.json').modelVersions[0], id: 1, name: 'v1', baseModel: 'SDXL 1.0', description: '<p>First release.</p>', trainedWords: ['inkstyle'] },
    ],
  }
  const card = toModelDetail(model).card ?? ''
  const order = ['ink wash** at 0.8', '## v2 (latest)', 'Lower CFG.', '## v1', 'First release.', '## Details', '- Base model: Illustrious, SDXL 1.0', '- v2: trigger words: ink wash; clip skip: 2', '- v1: trigger words: inkstyle']
  const positions = order.map((text) => card.indexOf(text))
  assert(positions.every((at) => at >= 0), card)
  assertEquals(positions, [...positions].sort((a, b) => a - b), 'in page order')
})

test('toModelDetail: a version carries triggerWords/description only when the endpoint gave them', () => {
  const model = load<CivitaiModel>('model-detail.json') // GET /models/{id} shape: no per-version trainedWords
  const detail = toModelDetail(model)
  assertEquals(detail.versions[0].triggerWords, [])
})

test('toSearchHit: maps a search result item, including trigger words from the richer search shape', () => {
  const page = load<CivitaiModelsPage>('models-search.json')
  const hit = toSearchHit(page.items[0])
  assertEquals(hit.source, 'civitai')
  assertEquals(typeof hit.id, 'string')
  assert(hit.latest)
  assertEquals(typeof hit.nsfw, 'boolean')
})

test('toResolution: maps a version-versionId resolve (checkpoint, Pony family) with the API-provided air', () => {
  const version = load<CivitaiModelVersionDetail>('model-version-detail.json')
  const model = load<CivitaiModel>('model-detail-372465.json')
  const resolution = toResolution(version, model)
  assertEquals(resolution.kind, 'checkpoint')
  assertEquals(resolution.family, 'pony')
  assertEquals(resolution.source.type, 'civitai')
  if (resolution.source.type === 'civitai') {
    assertEquals(resolution.source.modelId, 372465)
    assertEquals(resolution.source.versionId, 914390)
    assertEquals(resolution.source.air, 'urn:air:sdxl:checkpoint:civitai:372465@914390') // passed through, not synthesized
  }
  assertEquals(resolution.selected.length, 1)
  assertEquals(resolution.selected[0], version.files[0].name)
  assert(resolution.meta.images.length > 0)
})

test('toResolution: an explicit fileId overrides the default selection', () => {
  const version = load<CivitaiModelVersionDetail>('model-version-by-hash.json')
  const model = load<CivitaiModel>('model-detail.json')
  const requestedId = version.files[0].id
  const resolution = toResolution(version, model, requestedId)
  assertEquals(resolution.selected, [version.files[0].name])
})

test('toResolution: an unmatched requested fileId selects nothing (caller error, not silently ignored)', () => {
  const version = load<CivitaiModelVersionDetail>('model-version-by-hash.json')
  const model = load<CivitaiModel>('model-detail.json')
  const resolution = toResolution(version, model, -1)
  assertEquals(resolution.selected, [])
})

test('toResolution: license/creator/tags are backfilled from the model, not the version', () => {
  const version = load<CivitaiModelVersionDetail>('model-version-by-hash.json')
  const model = load<CivitaiModel>('model-detail.json')
  const resolution = toResolution(version, model)
  assertEquals(resolution.meta.license?.derivatives, model.allowDerivatives)
  assertEquals(resolution.meta.creator?.name, model.creator?.username)
  assertEquals(resolution.meta.tags, model.tags)
})

test('civitaiImageWidth asks Civitai for a resized rendition, a video as a still frame, other hosts untouched', () => {
  assertEquals(
    civitaiImageWidth('https://image.civitai.com/key/0000-uuid/original=true/123.jpeg', 450),
    'https://image.civitai.com/key/0000-uuid/width=450/123.jpeg',
  )
  assertEquals(civitaiImageWidth('https://image.civitai.com/key/0000-uuid/original=true/123.mp4', 450), 'https://image.civitai.com/key/0000-uuid/anim=false,transcode=true,width=450/123.mp4')
  assertEquals(civitaiImageWidth('https://huggingface.co/a/b/c/d.png', 450), 'https://huggingface.co/a/b/c/d.png')
})

test('toGalleryImage: the images endpoint names its level in words; the numeric browsingLevel is kept, and the generation data', () => {
  const image = toGalleryImage({ url: 'https://image.civitai.com/a.jpeg', nsfwLevel: 'X', browsingLevel: 8, type: 'image', meta: { prompt: 'a heron', negativePrompt: 'blurry', steps: 30 } })
  assertEquals([image.nsfwLevel, image.meta?.prompt, image.meta?.negativePrompt], [8, 'a heron', 'blurry'])
})

test('toResolution: Civitai baseModel "MiniMax H3" resolves to the minimax-h3 family (a LoRA is an adapter, not a checkpoint)', () => {
  const version = { ...load<CivitaiModelVersionDetail>('model-version-detail.json'), baseModel: 'MiniMax H3' }
  const model = { ...load<CivitaiModel>('model-detail-372465.json'), type: 'LORA' }
  const resolution = toResolution(version, model)
  assertEquals([resolution.kind, resolution.family], ['lora', 'minimax-h3'])
  assert(resolution.claims.some((c) => c.attr === 'family' && c.value === 'minimax-h3' && c.from === 'civitai.baseModel'))
})
