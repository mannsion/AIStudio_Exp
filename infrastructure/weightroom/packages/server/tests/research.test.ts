import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals, assertThrows } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import type { Source } from '../../core/src/ports.ts'
import type { CivitaiSearchHit, ModelDetail, ResearchNoteInput } from '../../core/src/types.ts'
import { ResearchInputError } from '../../core/src/research.ts'
import { openResearch, type NotedModel } from '../src/research.ts'
import type { CatalogPage, ModelResearch, NotesPage, ResearchNote, ResearchResults, SearchPage } from '../src/contract.ts'
import { withServer } from './helpers.ts'

/**
 * Research notes: the store (one note per model, author and topic; searchable by words, family and kind; kept across
 * restarts) and the API (digests through the source cache, notes checked against the model's page and the scope,
 * summaries on search and catalog hits).
 */

async function withStore(run: (ctx: { path: string; clock: { now: number } }) => Promise<void> | void) {
  const dir = await mkdtemp(join(tmpdir(), 'weightroom-research-'))
  try {
    await run({ path: join(dir, 'state', 'research.sqlite'), clock: { now: Date.parse('2026-10-10T12:00:00Z') } })
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
}

const painterly: NotedModel = { id: '7', name: 'Painterly', kind: 'lora', family: 'illustrious', nsfw: false }
const photo: NotedModel = { id: '9', name: 'Photo Base', kind: 'checkpoint', family: 'flux1', nsfw: false }
const note = (topic: string, extra: Partial<ResearchNoteInput> = {}): ResearchNoteInput => ({
  source: 'civitai', modelId: 'ignored', author: 'scout', topic, verdict: 'promising', text: `Notes on ${topic}.`, ...extra,
})

test('one note per model, author and topic: writing the topic again replaces it, keeping its id and first date', async () => {
  await withStore(({ path, clock }) => {
    const store = openResearch(path, () => clock.now)
    const first = store.save(note('painterly knights', { strength: 0.7 }), painterly)
    assertEquals([first.modelId, first.modelName, first.kind, first.family, first.nsfw, first.strength], ['7', 'Painterly', 'lora', 'illustrious', false, 0.7], 'the model\'s id and facts come from its page')
    clock.now += 60_000
    const again = store.save(note('painterly knights', { verdict: 'recommended', text: 'Best brush work so far.', prompting: 'painterly, oil' }), { ...painterly, name: 'Painterly v2' })
    assertEquals([again.id, again.createdAt, again.verdict, again.modelName, again.strength], [first.id, first.createdAt, 'recommended', 'Painterly v2', null])
    assert(again.updatedAt > first.updatedAt)
    clock.now += 60_000
    store.save({ ...note('painterly knights'), author: 'Ana' }, painterly)
    store.save(note('faces'), painterly)
    assertEquals(store.forModel('civitai', '7').map((item) => [item.author, item.topic]), [['scout', 'faces'], ['Ana', 'painterly knights'], ['scout', 'painterly knights']], 'newest first')
    assertThrows(() => store.save({ ...note('x'), verdict: 'great' } as unknown as ResearchNoteInput, painterly), ResearchInputError)
    store.close()
  })
})

test('notes are found by words (as prefixes, best match first), verdict, author, family with its descendants, and kind', async () => {
  await withStore(({ path, clock }) => {
    const store = openResearch(path, () => clock.now)
    store.save(note('watercolour landscapes', { text: 'Soft washes, good skies.' }), painterly)
    clock.now += 1000
    store.save(note('portraits', { verdict: 'rejected', text: 'Faces melt; watercolour bleeds into skin.' }), photo)
    clock.now += 1000
    store.save({ ...note('portraits'), author: 'Ana', verdict: 'recommended', prompting: 'soft light, 85mm' }, photo)
    const topics = (filter: Parameters<typeof store.find>[0]) => store.find(filter).map((item) => `${item.modelId}:${item.topic}:${item.author}`)
    assertEquals(topics({ q: 'watercol' }), ['7:watercolour landscapes:scout', '9:portraits:scout'], 'a match in the topic outranks one in the text')
    assertEquals(topics({ q: '85mm' }), ['9:portraits:Ana'], 'prompting is searched too')
    assertEquals(topics({ verdict: ['rejected', 'recommended'] }), ['9:portraits:Ana', '9:portraits:scout'])
    assertEquals(topics({ author: 'Ana' }), ['9:portraits:Ana'])
    assertEquals(topics({ family: ['sdxl'] }), ['7:watercolour landscapes:scout'], 'Illustrious descends from SDXL')
    assertEquals(topics({ family: ['sdxl'], lineage: false }), [], 'lineage false: SDXL itself only')
    assertEquals(topics({ kind: ['checkpoint'], source: 'civitai', model: '9' }), ['9:portraits:Ana', '9:portraits:scout'])
    assertEquals(topics({ q: 'nothing-like-this' }), [])
    store.close()
  })
})

test('summaries count notes by verdict per model; notes survive a restart; removing one removes it from search too', async () => {
  await withStore(({ path, clock }) => {
    const store = openResearch(path, () => clock.now)
    const kept = store.save(note('a', { verdict: 'recommended' }), painterly)
    store.save(note('b', { verdict: 'rejected' }), painterly)
    store.close()
    const reopened = openResearch(path, () => clock.now)
    const summaries = reopened.summaries([{ source: 'civitai', id: '7' }, { source: 'civitai', id: '9' }, { source: 'civitai', id: '7' }])
    assertEquals([...summaries.keys()], ['civitai:7'], 'models without notes are left out')
    assertEquals(summaries.get('civitai:7'), { notes: 2, recommended: 1, promising: 0, rejected: 1, updatedAt: new Date(clock.now).toISOString() })
    assert(reopened.remove(kept.id))
    assertEquals(reopened.remove(kept.id), false)
    assertEquals(reopened.find({ q: 'notes' }).map((item) => item.topic), ['b'])
    reopened.close()
  })
})

// --- The API -----------------------------------------------------------------------------------------

const hit = (id: string, name: string, extra: Partial<CivitaiSearchHit> = {}): CivitaiSearchHit => ({
  source: 'civitai', id, name, kind: 'lora', family: 'illustrious', tags: ['style'], nsfw: false, stats: { downloads: 10, at: '2026-10-01T00:00:00Z' },
  civitai: { type: 'LORA', baseModels: ['Illustrious'] }, ...extra,
})

function page(id: string, name: string, nsfw = false): ModelDetail {
  return {
    source: 'civitai', id, name, kind: 'lora', family: 'illustrious', tags: ['style'], nsfw, url: `https://civitai.com/models/${id}`,
    card: `# ${name}\n\nA painterly style for knights and castles.`,
    versions: [{
      id: `${id}0`, name: 'v1', baseModel: 'Illustrious', family: 'illustrious', kind: 'lora', triggerWords: ['painterly'], files: [],
      images: [
        { url: 'https://img/1', nsfwLevel: 1, kind: 'image', meta: { prompt: 'painterly, knight, castle', steps: 24, cfgScale: 5, sampler: 'Euler a' } },
        { url: 'https://img/2', nsfwLevel: 1, kind: 'image', meta: { prompt: 'painterly, knight', steps: 24, cfgScale: 5, sampler: 'Euler a' } },
      ],
    }],
  }
}

/** A Civitai source with three models (8 is NSFW, 404 does not exist) that counts its page reads. */
function fakeCivitai() {
  const calls = { detail: 0 }
  const source: Source = {
    id: 'civitai',
    search: () => Promise.resolve({ hits: [hit('7', 'Painterly'), hit('8', 'Night', { nsfw: true }), hit('5', 'Plain')], next: null }),
    detail: (id) => {
      calls.detail++
      if (id === '7') return Promise.resolve(page('7', 'Painterly'))
      if (id === '8') return Promise.resolve(page('8', 'Night', true))
      return Promise.reject(Object.assign(new Error(`Civitai has no model ${id}.`), { status: 404 }))
    },
    resolve: () => Promise.reject(new Error('not used')),
    bytes: () => { throw new Error('not used') },
  }
  return { source, calls }
}

test('the API keeps notes after reading the model\'s page, adds summaries to hits, and digests pages through the cache', async () => {
  const { source, calls } = fakeCivitai()
  await withServer(async ({ url, token }) => {
    const call = async <T>(path: string, init: RequestInit = {}, status = 200) => {
      const response = await fetch(`${url}${path}`, { ...init, headers: { authorization: `Bearer ${token}`, 'content-type': 'application/json' } })
      const body = await response.json()
      assertEquals(response.status, status, `${path}: ${JSON.stringify(body)}`)
      return body as T
    }
    const put = (body: unknown, status = 200) => call<ResearchNote>('/api/research/notes', { method: 'PUT', body: JSON.stringify(body) }, status)

    const saved = await put({ source: 'civitai', modelId: '7', versionId: '70', author: 'scout', topic: 'painterly knights', verdict: 'recommended', text: 'Clean strokes.', strength: 0.8 })
    assertEquals([saved.modelName, saved.kind, saved.family, saved.versionId], ['Painterly', 'lora', 'illustrious', '70'])
    await put({ source: 'civitai', modelId: '7', versionId: '99', author: 'scout', topic: 'x', verdict: 'promising', text: 'y' }, 400)
    await put({ source: 'civitai', modelId: '7', author: 'scout', topic: 'x', verdict: 'maybe', text: 'y' }, 400)
    await put({ source: 'civitai', modelId: '404', author: 'scout', topic: 'x', verdict: 'promising', text: 'y' }, 502)

    const search = await call<SearchPage>('/api/search?source=civitai')
    assertEquals(search.hits.map((item) => [item.id, item.notes?.recommended ?? null]), [['7', 1], ['8', null], ['5', null]], 'hits carry their notes\' summary')
    const catalog = await call<CatalogPage>('/api/catalog?source=civitai&q=painterly')
    assertEquals(catalog.items.map((item) => [item.hit.id, item.hit.notes?.notes ?? null]), [['7', 1]])

    const before = calls.detail
    const research = await call<ModelResearch>('/api/research/models/civitai/7?terms=2&exclude=painterly')
    assertEquals(calls.detail, before, 'the page read for the note is answered from the source cache')
    assertEquals(research.digest.examples.themes, [{ term: 'knight', count: 2 }, { term: 'castle', count: 1 }])
    assertEquals([research.digest.examples.recipe?.steps, research.notes.map((item) => item.topic)], [24, ['painterly knights']])
    await call('/api/research/models/civitai/7?terms=500', {}, 400)

    const batch = await call<ResearchResults>('/api/research/digests', { method: 'POST', body: JSON.stringify({ models: [{ source: 'civitai', id: '7' }, { source: 'civitai', id: '404' }], terms: 1 }) })
    assertEquals(batch.items.map((item) => [item.id, 'research' in item ? item.research.digest.examples.themes.length : item.error]), [['7', 1], ['404', 'Civitai has no model 404.']])

    const notes = await call<NotesPage>('/api/research/notes?q=clean&family=sdxl&kind=lora')
    assertEquals([notes.total, notes.items[0]?.id, notes.items[0]?.model?.hit.name], [1, saved.id, 'Painterly'], 'each note with the catalog\'s item of its model')
    assertEquals((await call<{ ok: true }>(`/api/research/notes/${saved.id}`, { method: 'DELETE' })).ok, true)
    await call(`/api/research/notes/${saved.id}`, { method: 'DELETE' }, 404)
    assertEquals((await call<NotesPage>('/api/research/notes')).total, 0)
  }, { sources: { civitai: source } })
})

test('the configured scope applies: no notes or digests of hidden models, their notes are hidden, all=true shows them', async () => {
  const { source } = fakeCivitai()
  await withServer(async ({ url, token }) => {
    const call = async <T>(path: string, init: RequestInit = {}, status = 200) => {
      const response = await fetch(`${url}${path}`, { ...init, headers: { authorization: `Bearer ${token}`, 'content-type': 'application/json' } })
      const body = await response.json()
      assertEquals(response.status, status, `${path}: ${JSON.stringify(body)}`)
      return body as T
    }
    const night = { source: 'civitai', modelId: '8', author: 'scout', topic: 'night scenes', verdict: 'promising', text: 'Moody.' }
    await call('/api/research/notes', { method: 'PUT', body: JSON.stringify(night) })
    await call('/api/configure', { method: 'PUT', body: JSON.stringify({ nsfw: { allowed: false } }) })
    await call('/api/research/notes', { method: 'PUT', body: JSON.stringify({ ...night, topic: 'again' }) }, 409)
    await call('/api/research/models/civitai/8', {}, 409)
    const batch = await call<ResearchResults>('/api/research/digests', { method: 'POST', body: JSON.stringify({ models: [{ source: 'civitai', id: '8' }] }) })
    assert('error' in batch.items[0] && batch.items[0].error.includes('outside the configured scope'))
    assertEquals((await call<NotesPage>('/api/research/notes')).total, 0, 'the NSFW model\'s note is hidden')
    assertEquals((await call<NotesPage>('/api/research/notes?all=true')).total, 1)
  }, { sources: { civitai: source } })
})
