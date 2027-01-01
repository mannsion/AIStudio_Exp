import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals, assertRejects } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import type { Source } from '../../core/src/ports.ts'
import type { CivitaiSearchHit, ModelDetail, SearchPage, SearchQuery } from '../../core/src/types.ts'
import { openSourceCache, type CatalogScopeItem } from '../src/source-cache.ts'
import { withServer, fakeHuggingFace } from './helpers.ts'
import type { CatalogPage } from '../src/contract.ts'

/**
 * The source cache with a counting fake source in a temp directory and a hand-moved clock: what is answered from disk,
 * when the source is asked again, what a failing source serves, one call per request, and the local catalog.
 */

const HOUR = 3_600_000

function hit(id: string, extra: Partial<CivitaiSearchHit> = {}): CivitaiSearchHit {
  return {
    source: 'civitai', id, name: `Model ${id}`, kind: 'checkpoint', family: 'illustrious', tags: [], nsfw: false,
    stats: { downloads: 10, at: '2026-10-01T00:00:00Z' }, civitai: { type: 'Checkpoint', baseModels: ['Illustrious'] }, ...extra,
  }
}

function detail(id: string, card: string): ModelDetail {
  return {
    source: 'civitai', id, name: `Model ${id}`, kind: 'checkpoint', family: 'illustrious', tags: ['anime', 'painterly'], nsfw: false, url: `https://civitai.com/models/${id}`,
    card, versions: [{ id: `${id}0`, name: 'v1', family: 'illustrious', kind: 'checkpoint', triggerWords: [], files: [], images: [], publishedAt: '2026-09-01T00:00:00Z' }],
  }
}

/** A Civitai source that counts its calls; `answer` decides each search's page. */
function countingSource(answer: (query: SearchQuery) => SearchPage | Promise<SearchPage> = () => ({ hits: [hit('1')], next: null })) {
  const calls = { search: 0, detail: 0, vocabulary: 0, resolve: 0, signals: [] as AbortSignal[] }
  let failing: Error | null = null
  const source: Source = {
    id: 'civitai',
    search: async (query, signal) => { calls.search++; if (signal) calls.signals.push(signal); if (failing) throw failing; return await answer(query) },
    detail: async (id) => { calls.detail++; if (failing) throw failing; return detail(id, `The page of ${id}: a **watercolour** fantasy model.`) },
    vocabulary: async () => { calls.vocabulary++; return { source: 'civitai', types: ['Checkpoint'], baseModels: ['Illustrious'] } },
    resolve: async () => { calls.resolve++; throw new Error('not used') },
    bytes: () => { throw new Error('not used') },
  }
  return { source, calls, fail: (error: Error | null) => { failing = error } }
}

async function withCache(run: (ctx: { path: string; clock: { now: number } }) => Promise<void>) {
  const dir = await mkdtemp(join(tmpdir(), 'weightroom-source-cache-'))
  try {
    await run({ path: join(dir, 'cache', 'sources.sqlite'), clock: { now: Date.parse('2026-10-10T12:00:00Z') } })
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
}

const query: SearchQuery = { source: 'civitai', types: ['Checkpoint'], baseModels: ['Illustrious'], sort: 'Highest Rated', limit: 24 }
const everything = () => true

test('a fresh answer comes from disk, also after a restart; one older than the freshness window is asked for again', async () => {
  await withCache(async ({ path, clock }) => {
    const { source, calls } = countingSource()
    const open = () => openSourceCache({ path, ttlMs: 12 * HOUR, retainMs: 30 * 24 * HOUR, now: () => clock.now })
    let cache = open()
    const first = await cache.wrap({ civitai: source }).civitai!.search(query)
    assertEquals(calls.search, 1)
    assertEquals(first.cache?.at, new Date(clock.now).toISOString())
    clock.now += HOUR
    // the same request in another order of its lists is the same request
    const again = await cache.wrap({ civitai: source }).civitai!.search({ ...query, baseModels: ['Illustrious'], types: ['Checkpoint'] })
    assertEquals(calls.search, 1, 'answered from disk')
    assertEquals(again.cache?.at, first.cache?.at, 'with the time the source gave it')
    cache.close()

    cache = open()
    await cache.wrap({ civitai: source }).civitai!.search(query)
    assertEquals(calls.search, 1, 'a restart keeps the answers')
    clock.now += 11 * HOUR + 1
    const later = await cache.wrap({ civitai: source }).civitai!.search(query)
    assertEquals(calls.search, 2, 'older than 12 hours: asked again')
    assertEquals(later.cache?.at, new Date(clock.now).toISOString())
    cache.close()
  })
})

test('refresh asks again; keyed and keyless answers, other cursors and other content settings are other answers', async () => {
  await withCache(async ({ path, clock }) => {
    const { source, calls } = countingSource()
    const keyless = openSourceCache({ path, ttlMs: 12 * HOUR, retainMs: 30 * 24 * HOUR, now: () => clock.now })
    const civitai = keyless.wrap({ civitai: source }).civitai!
    await civitai.search(query)
    await civitai.search(query, undefined, { refresh: true })
    assertEquals(calls.search, 2, 'refresh asks the source however fresh the answer is')
    await civitai.search({ ...query, cursor: 'next-page' })
    await civitai.search({ ...query, nsfw: true })
    assertEquals(calls.search, 4, 'another page and another content setting are other requests')
    keyless.close()
    const keyed = openSourceCache({ path, ttlMs: 12 * HOUR, retainMs: 30 * 24 * HOUR, keyed: { civitai: true }, now: () => clock.now })
    await keyed.wrap({ civitai: source }).civitai!.search(query)
    assertEquals(calls.search, 5, 'an answer given without the user\'s key never stands in for one with it')
    keyed.close()
  })
})

test('a failing source serves the last stored answer marked stale; with nothing stored the error stands', async () => {
  await withCache(async ({ path, clock }) => {
    const { source, fail } = countingSource()
    const cache = openSourceCache({ path, ttlMs: 12 * HOUR, retainMs: 30 * 24 * HOUR, now: () => clock.now, log: () => {} })
    const civitai = cache.wrap({ civitai: source }).civitai!
    const fresh = await civitai.search(query)
    clock.now += 13 * HOUR
    fail(new Error('Civitai answered 503'))
    const stale = await civitai.search(query)
    assertEquals(stale.cache?.stale, true)
    assertEquals(stale.cache?.error, 'Civitai answered 503')
    assertEquals(stale.cache?.at, fresh.cache?.at)
    assertEquals(stale.hits.map((item) => item.id), ['1'])
    await assertRejects(() => civitai.search({ ...query, cursor: 'never-seen' }), Error, 'Civitai answered 503')
    cache.close()
  })
})

test('one request asks the source once however many wait, and stops only when every caller stopped waiting', async () => {
  await withCache(async ({ path, clock }) => {
    let release!: () => void
    const held = new Promise<void>((resolve) => { release = resolve })
    const { source, calls } = countingSource(async () => { await held; return { hits: [hit('1')], next: null } })
    const cache = openSourceCache({ path, ttlMs: 12 * HOUR, retainMs: 30 * 24 * HOUR, now: () => clock.now })
    const civitai = cache.wrap({ civitai: source }).civitai!
    const first = new AbortController()
    const second = new AbortController()
    const waiting = [civitai.search(query, first.signal), civitai.search(query, second.signal)]
    await new Promise((resolve) => setTimeout(resolve, 0))
    assertEquals(calls.search, 1, 'both wait for the one call')
    first.abort(new Error('the first caller left'))
    await assertRejects(() => waiting[0], Error, 'the first caller left')
    assertEquals(calls.signals[0].aborted, false, 'the other caller still waits, so the call goes on')
    second.abort(new Error('the second caller left'))
    await assertRejects(() => waiting[1], Error, 'the second caller left')
    assertEquals(calls.signals[0].aborted, true, 'nobody waits any more: the call is stopped')
    release()
    await new Promise((resolve) => setTimeout(resolve, 0))
    cache.close()
  })
})

test('pages and vocabularies are cached too; resolving and file bytes always ask the source', async () => {
  await withCache(async ({ path, clock }) => {
    const { source, calls } = countingSource()
    const cache = openSourceCache({ path, ttlMs: 12 * HOUR, retainMs: 30 * 24 * HOUR, now: () => clock.now })
    const civitai = cache.wrap({ civitai: source }).civitai!
    const page = await civitai.detail('7')
    await civitai.detail('7')
    assertEquals(calls.detail, 1)
    assert(page.cache?.at, 'a page says when the source gave it')
    await civitai.vocabulary!()
    await civitai.vocabulary!()
    assertEquals(calls.vocabulary, 1)
    await assertRejects(() => civitai.resolve({ source: 'civitai', model: '7', raw: 'civitai:7' } as never))
    await assertRejects(() => civitai.resolve({ source: 'civitai', model: '7', raw: 'civitai:7' } as never))
    assertEquals(calls.resolve, 2, 'resolve is the source\'s own')
    cache.close()
  })
})

test('the catalog holds every model seen in searches and pages, searched locally within the scope', async () => {
  await withCache(async ({ path, clock }) => {
    const { source } = countingSource(() => ({
      hits: [
        hit('1', { tags: ['anime', 'painterly'], stats: { downloads: 100, rating: 4.5, at: 'x' } }),
        hit('2', { name: 'Night Pony', family: 'pony', kind: 'lora', tags: ['nsfw'], nsfw: true, stats: { downloads: 900, at: 'x' }, civitai: { type: 'LORA', baseModels: ['Pony'] } }),
        hit('3', { name: 'Base Photo', family: 'sdxl', tags: ['photo'], stats: { downloads: 500, at: 'x' }, civitai: { type: 'Checkpoint', baseModels: ['SDXL 1.0'] } }),
      ],
      next: null,
    }))
    const cache = openSourceCache({ path, ttlMs: 12 * HOUR, retainMs: 30 * 24 * HOUR, now: () => clock.now })
    const civitai = cache.wrap({ civitai: source }).civitai!
    await civitai.search(query)
    await civitai.detail('1')
    const ids = (page: CatalogPage) => page.items.map((item) => item.hit.id)

    assertEquals(ids(cache.catalog({}, everything)), ['2', '3', '1'], 'most downloaded first by default')
    assertEquals(ids(cache.catalog({ q: 'watercolour' }, everything)), ['1'], 'the page\'s description is searchable once it was read')
    assertEquals(ids(cache.catalog({ q: 'paint' }, everything)), ['1'], 'words match as prefixes, tags included')
    assertEquals(ids(cache.catalog({ family: ['sdxl'], kind: ['checkpoint'] }, everything)), ['3', '1'], 'a family includes its descendants (Illustrious is SDXL)')
    assertEquals(ids(cache.catalog({ family: ['sdxl'], lineage: false }, everything)), ['3'], 'lineage false: that family only')
    assertEquals(ids(cache.catalog({ content: 'nsfw' }, everything)), ['2'])
    assertEquals(ids(cache.catalog({ content: 'sfw', sort: 'rating' }, everything)), ['1', '3'])
    assertEquals(ids(cache.catalog({ tags: ['PAINTERLY'] }, everything)), ['1'], 'tags match regardless of case')
    const read = cache.catalog({ q: 'watercolour' }, everything).items[0]
    assert(read.detailAt && read.description?.includes('a watercolour fantasy model'), `the description is plain text: ${JSON.stringify(read)}`)
    assertEquals(read.hit.source === 'civitai' ? read.hit.civitai.type : null, 'Checkpoint', 'a page keeps the search hit\'s own facts and refreshes the ones both have')

    const safe = (item: CatalogScopeItem) => !item.nsfw
    const scoped = cache.catalog({ limit: 1 }, safe)
    assertEquals([ids(scoped), scoped.total, scoped.next], [['3'], 2, 1], 'the scope is applied before paging: totals and pages are what the caller may see')
    assertEquals(ids(cache.catalog({ limit: 1, offset: 1 }, safe)), ['1'])
    clock.now += 2 * HOUR
    assertEquals(cache.catalog({ seenWithinHours: 1 }, everything).total, 0, 'seen too long ago')
    cache.close()
  })
})

test('answers and models older than the retention are deleted', async () => {
  await withCache(async ({ path, clock }) => {
    const { source, calls } = countingSource()
    const cache = openSourceCache({ path, ttlMs: 12 * HOUR, retainMs: 24 * HOUR, now: () => clock.now })
    const civitai = cache.wrap({ civitai: source }).civitai!
    await civitai.search(query)
    clock.now += 25 * HOUR
    assert(cache.prune() >= 2, 'the answer and its model went')
    assertEquals(cache.catalog({}, everything).total, 0)
    await civitai.search(query)
    assertEquals(calls.search, 2)
    cache.close()
  })
})

test('the API answers searches and pages through the cache, refresh=1 asks again, and /api/catalog searches what was seen', async () => {
  const hf = await fakeHuggingFace()
  let searches = 0
  const found: SearchPage = {
    hits: [{ source: 'hf', id: 'org/painter', name: 'org/painter', kind: 'diffusion-model', family: null, tags: ['text-to-image'], nsfw: false, hf: { quantizations: [], dtypes: [], gated: false, baseModels: [] } }],
    next: null,
  }
  const counting = { ...hf, search: () => (searches++, Promise.resolve(structuredClone(found))) }
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}` }
    const get = async <T>(path: string) => {
      const response = await fetch(`${url}${path}`, { headers })
      assertEquals(response.status, 200, path)
      return await response.json() as T
    }
    const first = await get<SearchPage>('/api/search?source=hf&task=text-to-image')
    await get<SearchPage>('/api/search?source=hf&task=text-to-image')
    assertEquals(searches, 1, 'the second search was answered from the cache')
    assert(first.cache?.at, 'a search says when the source gave it')
    await get<SearchPage>('/api/search?source=hf&task=text-to-image&refresh=1')
    assertEquals(searches, 2)
    const catalog = await get<CatalogPage>('/api/catalog?source=hf')
    assertEquals([catalog.total, catalog.items[0]?.hit.id], [1, 'org/painter'], 'what the search returned is in the local catalog')
    const refused = await fetch(`${url}/api/catalog?sort=random`, { headers })
    assertEquals(refused.status, 400)
    await refused.body?.cancel()
  }, { sources: { hf: counting } })
})
