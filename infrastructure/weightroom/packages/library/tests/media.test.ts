import { tmpdir } from 'node:os'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { assertEquals, assertRejects } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import type { MediaFetcher, RemoteImage, Resolution, Source, Sources } from '../../core/mod.ts'
import { fetchMedia } from '../src/install.ts'
import { openLibrary } from '../mod.ts'
import { makeRecord, seedRecord } from './fixtures.ts'

const image = (url: string): RemoteImage => ({ url, nsfwLevel: 0, kind: 'image' })

/** Serves `png:` URLs as PNGs, `svg:` as SVG, and refuses everything else (a host not on the allowlist). */
const media: MediaFetcher = (url) => {
  if (url.startsWith('https://png/')) return Promise.resolve({ bytes: new Uint8Array([0x89, 0x50, 0x4e, 0x47]), contentType: 'image/png' })
  if (url.startsWith('https://svg/')) return Promise.resolve({ bytes: new TextEncoder().encode('<svg/>'), contentType: 'image/svg+xml' })
  return Promise.reject(new Error(`media host '${new URL(url).hostname}' is not allowlisted`))
}

test('fetchMedia: the first image that arrives is the preview; refused hosts and SVG badges are skipped', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  try {
    const items = await fetchMedia(home, 'r1', [image('https://elsewhere/logo.png'), image('https://svg/badge'), image('https://png/a'), image('https://png/b')], media, new AbortController().signal)
    assertEquals(items.map((item) => [item.path, item.role]), [['media/r1/2.png', 'preview'], ['media/r1/3.png', 'gallery']])
    assertEquals((new Uint8Array(await readFile(join(home, 'media/r1/2.png')))).length, 4)
  } finally {
    await rm(home, { recursive: true, force: true })
  }
})

const civitaiRecord = makeRecord({
  id: 'r1',
  source: { type: 'civitai', modelId: 7, versionId: 8 },
  triggerWords: ['old word'],
  overrides: { family: 'sdxl' },
  notes: 'my notes',
})

function resolution(images: RemoteImage[]): Resolution {
  return {
    source: { type: 'civitai', modelId: 7, versionId: 8 }, name: 'Ink', version: 'v2', kind: 'lora', family: 'illustrious',
    files: [], selected: [], claims: [],
    meta: { card: '# Ink\n\nUse at 0.8.', triggerWords: ['ink wash'], tags: ['style'], baseModel: 'Illustrious', nsfw: false, images, url: 'https://civitai.com/models/7' },
  }
}

function sources(options: { images: RemoteImage[]; gallery: RemoteImage[]; pageFails?: boolean }): Sources {
  return {
    civitai: {
      id: 'civitai',
      search: () => Promise.reject(new Error('unused')),
      detail: () => Promise.reject(new Error('unused')),
      resolve: () => Promise.resolve(resolution(options.images)),
      page: () => options.pageFails
        ? Promise.reject(new Error('page unavailable'))
        : Promise.resolve({ schema: 1, source: 'civitai', fetchedAt: '2026-01-01T00:00:00.000Z', url: 'https://civitai.com/models/7', raw: { id: 7 }, gallery: options.gallery }),
      bytes: () => { throw new Error('unused') },
    } satisfies Source,
  }
}

test('resync: rebuilds page, card, facts and images from the source; keeps overrides and notes', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  try {
    await seedRecord(home, civitaiRecord)
    const library = await openLibrary(home, { create: true })
    const signal = new AbortController().signal
    const gallery = [image('https://png/a'), { ...image('https://png/b'), meta: { prompt: 'ink wash, a heron' } }]
    const updated = await library.resync('r1', { sources: sources({ images: [image('https://png/a')], gallery }), media, signal })

    assertEquals([updated.triggerWords, updated.tags, updated.baseModel], [['ink wash'], ['style'], 'Illustrious'])
    assertEquals([updated.overrides, updated.notes], [{ family: 'sdxl' }, 'my notes'], 'the user\'s edits stay')
    assertEquals(updated.page, 'pages/r1.json')
    assertEquals(JSON.parse(await readFile(join(home, 'pages/r1.json'), 'utf8')).raw, { id: 7 })
    assertEquals(await readFile(join(home, 'cards/r1.md'), 'utf8'), '# Ink\n\nUse at 0.8.')
    assertEquals(updated.media.map((item) => item.path), ['media/r1/0.png', 'media/r1/1.png'], 'gallery and version images, deduped')
    assertEquals((await library.list({})).items[0].preview, 'media/r1/0.png', 'the index shows the new preview')
  } finally {
    await rm(home, { recursive: true, force: true })
  }
})

test('resync: a page that cannot be fetched fails and changes nothing; images that do not arrive keep the old ones', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  try {
    await seedRecord(home, civitaiRecord)
    const library = await openLibrary(home, { create: true })
    const signal = new AbortController().signal
    await assertRejects(() => library.resync('r1', { sources: sources({ images: [image('https://png/a')], gallery: [], pageFails: true }), media, signal }), Error, 'page unavailable')
    assertEquals(await library.get('r1'), civitaiRecord, 'the record is untouched')

    const first = await library.resync('r1', { sources: sources({ images: [image('https://png/a')], gallery: [] }), media, signal })
    assertEquals(first.media.length, 1)
    const kept = await library.resync('r1', { sources: sources({ images: [image('https://elsewhere/x.png')], gallery: [] }), media, signal })
    assertEquals(kept.media.length, 1, 'a resync whose images all fail never deletes images')
    assertEquals((new Uint8Array(await readFile(join(home, 'media/r1/0.png')))).length, 4)

    await seedRecord(home, makeRecord({ id: 'u1' }))
    await assertRejects(() => library.resync('u1', { sources: sources({ images: [], gallery: [] }), media, signal }), Error, 'no remote source')
  } finally {
    await rm(home, { recursive: true, force: true })
  }
})
