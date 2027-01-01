import { readFileSync } from 'node:fs'
import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { civitaiApiUrl, createCivitaiSource } from '../mod.ts'
import { startFakeCivitai } from './fake-server.ts'

const MODELS = {
  '122359': 'model-detail.json',
  '372465': 'model-detail-372465.json',
  _search: 'models-search.json',
  _cursor: 'models-query-cursor.json',
}

test('search(): maps hits and carries the cursor forward as `next`', async () => {
  const server = startFakeCivitai({ models: MODELS })
  try {
    const source = createCivitaiSource({ baseUrl: server.baseUrl })
    const page = await source.search({ source: 'civitai', types: ['LORA'], sort: 'Highest Rated' })
    assert(page.hits.length > 0)
    assertEquals(page.hits[0].source, 'civitai')
    assert(page.next) // models-search.json's metadata.nextCursor
  } finally {
    await server.close()
  }
})

test('search(): every Civitai filter reaches GET /models in its own words', async () => {
  let seen: URLSearchParams | null = null
  const server = startFakeCivitai({
    models: { ...MODELS, _search: 'models-filtered.json' },
    onRequest: (req) => {
      const url = new URL(req.url)
      if (url.pathname === '/models') seen = url.searchParams
    },
  })
  try {
    const source = createCivitaiSource({ baseUrl: server.baseUrl })
    const page = await source.search({
      source: 'civitai', types: ['Checkpoint', 'LORA'], baseModels: ['Illustrious', 'NoobAI'], sort: 'Most Downloaded', period: 'Week',
      checkpointType: 'Merge', username: 'someone', tag: 'style', limit: 24, safeRating: 'creator',
    })
    const params = seen as URLSearchParams | null
    assert(params)
    assertEquals(params.getAll('types'), ['Checkpoint', 'LORA'])
    assertEquals(params.getAll('baseModels'), ['Illustrious', 'NoobAI'])
    assertEquals([params.get('sort'), params.get('period'), params.get('checkpointType')], ['Most Downloaded', 'Week', 'Merge'])
    assertEquals([params.get('username'), params.get('tag'), params.get('nsfw')], ['someone', 'style', 'false'])
    // the recorded page: an Early Access LoRA, a paid-only checkpoint, then two open models
    const [early, paid, open] = page.hits
    assertEquals(early.source === 'civitai' && early.civitai.access?.kind, 'early')
    assert(early.source === 'civitai' && early.civitai.access?.endsAt)
    assertEquals(paid.source === 'civitai' && paid.civitai.access, { kind: 'paid' })
    assertEquals(open.source === 'civitai' && open.civitai.access, undefined)
    assertEquals(open.source === 'civitai' && open.civitai.type, 'Checkpoint')
  } finally {
    await server.close()
  }
})

test('search(): a word search narrowed by type or base model reads those models: the ones that mention every word, then the closest', async () => {
  const recorded = JSON.parse(readFileSync(new URL('./fixtures/models-search.json', import.meta.url), 'utf8')) as { items: Record<string, unknown>[] }
  const [first, second, third] = recorded.items
  const model = (base: Record<string, unknown>, name: string, extra: Record<string, unknown> = {}) => ({ ...base, name, tags: [], description: null, ...extra })
  // Civitai's own word search filters its word matches afterwards and finds next to nothing, so the words never go to it
  const pages: Record<string, { items: unknown[]; metadata: { nextCursor: string | null } }> = {
    '': { items: [model(first, 'Cyberpunk city'), model(second, 'Watercolor portraits')], metadata: { nextCursor: '1|2|3' } },
    '1|2|3': { items: [model(third, 'Neon alleys', { tags: ['cyberpunk'] }), model(second, 'Rain', { description: '<p>moody <b>Cyberpunk</b> streets</p>' })], metadata: { nextCursor: '4|5|6' } },
    '4|5|6': { items: [], metadata: { nextCursor: null } },
  }
  const asked: URLSearchParams[] = []
  const http = {
    request: () => Promise.reject(new Error('not used')),
    json: <T>(url: string) => {
      const params = new URL(url).searchParams
      asked.push(params)
      return Promise.resolve(pages[params.get('cursor') ?? ''] as T)
    },
  }
  const source = createCivitaiSource({ baseUrl: 'http://civitai.test/api/v1', http })
  // "krea", "2" and "lora" only repeat the filters
  const page = await source.search({ source: 'civitai', q: 'cyberpunk Krea 2 LoRA', types: ['LORA'], baseModels: ['Krea 2'], limit: 3, nsfw: true })
  assertEquals(page.hits.map((hit) => hit.name), ['Cyberpunk city', 'Neon alleys', 'Rain'])
  assertEquals(page.next, '4|5|6')
  assertEquals(page.total, undefined)
  assertEquals(asked.map((params) => [params.get('query'), params.get('cursor'), params.get('limit'), params.getAll('baseModels').join()]), [[null, null, '100', 'Krea 2'], [null, '1|2|3', '100', 'Krea 2']])
  assert(page.hits.every((hit) => !hit.missing), 'every hit mentions every word')
  // too few mention every word: the ones read that mention the most of them follow, each saying which words it lacks
  const some = await source.search({ source: 'civitai', q: 'cyberpunk rain', types: ['LORA'], baseModels: ['Krea 2'], limit: 5, nsfw: true })
  assertEquals(some.hits.map((hit) => [hit.name, hit.missing ?? []]), [['Rain', []], ['Cyberpunk city', ['rain']], ['Neon alleys', ['rain']]])
  assertEquals(some.next, null)
  // without words one page is the answer, empty or not
  asked.length = 0
  const browse = await source.search({ source: 'civitai', types: ['LORA'], baseModels: ['Krea 2'], limit: 2, nsfw: true })
  assertEquals([browse.hits.length, browse.next, asked.length], [2, '1|2|3', 1])
  // words with no filter still go to Civitai's own search
  asked.length = 0
  await source.search({ source: 'civitai', q: 'cyberpunk', limit: 2, nsfw: true })
  assertEquals(asked[0].get('query'), 'cyberpunk')
})

test('search(): a query for another source is refused', async () => {
  const source = createCivitaiSource({ baseUrl: 'http://127.0.0.1:9' })
  let message = ''
  try {
    await source.search({ source: 'hf', q: 'x' })
  } catch (error) {
    message = (error as Error).message
  }
  assert(message.includes("'hf'"))
})

test("vocabulary(): Civitai's own types and base models from GET /enums", async () => {
  const server = startFakeCivitai({ enums: 'enums.json' })
  try {
    const vocabulary = await createCivitaiSource({ baseUrl: server.baseUrl }).vocabulary()
    assert(vocabulary.source === 'civitai')
    assert(vocabulary.types.includes('LoCon') && vocabulary.types.includes('TextEncoder'))
    assert(vocabulary.baseModels.includes('Illustrious') && vocabulary.baseModels.includes('Flux.1 D'))
  } finally {
    await server.close()
  }
})

test('vocabulary(): falls back to the core lists when Civitai cannot be read', async () => {
  const server = startFakeCivitai({})
  try {
    const vocabulary = await createCivitaiSource({ baseUrl: server.baseUrl }).vocabulary()
    assert(vocabulary.source === 'civitai')
    assert(vocabulary.types.includes('Checkpoint'))
    assert(vocabulary.baseModels.includes('Illustrious'))
  } finally {
    await server.close()
  }
})

test('search(): a cursor request is routed and mapped the same way', async () => {
  const server = startFakeCivitai({ models: MODELS })
  try {
    const source = createCivitaiSource({ baseUrl: server.baseUrl })
    const page = await source.search({ source: 'civitai', q: 'ink', cursor: 'abc' })
    assert(page.hits.length > 0)
  } finally {
    await server.close()
  }
})

test('detail(): fetches and maps GET /models/{id}', async () => {
  const server = startFakeCivitai({ models: MODELS })
  try {
    const source = createCivitaiSource({ baseUrl: server.baseUrl })
    const detail = await source.detail('122359')
    assertEquals(detail.id, '122359')
    assertEquals(detail.kind, 'lora')
  } finally {
    await server.close()
  }
})

test('resolve(): civitai ref with a versionId resolves that version and backfills model data', async () => {
  const server = startFakeCivitai({
    models: MODELS,
    versions: { '914390': 'model-version-detail.json' },
  })
  try {
    const source = createCivitaiSource({ baseUrl: server.baseUrl })
    const resolution = await source.resolve({ source: 'civitai', versionId: 914390 })
    assertEquals(resolution.kind, 'checkpoint')
    assertEquals(resolution.family, 'pony')
    assertEquals(resolution.selected.length, 1)
    if (resolution.source.type === 'civitai') assertEquals(resolution.source.modelId, 372465)
  } finally {
    await server.close()
  }
})

test('resolve(): civitai ref with only a modelId resolves the latest version', async () => {
  const server = startFakeCivitai({
    models: MODELS,
    versions: { '135867': 'model-version-by-hash.json' }, // same version/shape as the by-hash fixture
  })
  try {
    const source = createCivitaiSource({ baseUrl: server.baseUrl })
    const resolution = await source.resolve({ source: 'civitai', modelId: 122359 })
    assertEquals(resolution.kind, 'lora')
    if (resolution.source.type === 'civitai') {
      assertEquals(resolution.source.modelId, 122359)
      assertEquals(resolution.source.versionId, 135867)
    }
  } finally {
    await server.close()
  }
})

test('resolve(): a versionId that does not belong to the given modelId is rejected', async () => {
  const server = startFakeCivitai({
    models: MODELS,
    versions: { '914390': 'model-version-detail.json' }, // belongs to model 372465, not 122359
  })
  try {
    const source = createCivitaiSource({ baseUrl: server.baseUrl })
    let threw = false
    try {
      await source.resolve({ source: 'civitai', modelId: 122359, versionId: 914390 })
    } catch {
      threw = true
    }
    assertEquals(threw, true)
  } finally {
    await server.close()
  }
})

test('resolve(): civitai-hash resolves by SHA-256', async () => {
  const sha = '0D9BD1B873A7863E128B4672E3E245838858F71469A3CEC58123C16C06F83BD7'.toLowerCase()
  const server = startFakeCivitai({
    models: MODELS,
    byHash: { [sha]: 'model-version-by-hash.json' },
  })
  try {
    const source = createCivitaiSource({ baseUrl: server.baseUrl })
    const resolution = await source.resolve({ source: 'civitai-hash', sha256: sha })
    assertEquals(resolution.kind, 'lora')
  } finally {
    await server.close()
  }
})

test('API key: sent to the Civitai API origin, dropped on the redirect to storage', async () => {
  let storageSawAuth = false
  let apiSawAuth = false
  const server = startFakeCivitai({
    requireApiKey: 'secret-key',
    models: MODELS,
    versions: { '914390': 'model-version-detail.json' },
    onRequest(req) {
      const url = new URL(req.url)
      if (url.hostname === '127.0.0.1' && req.headers.has('authorization')) {
        if (url.pathname.startsWith('/signed-')) storageSawAuth = true
        else apiSawAuth = true
      }
    },
  })
  try {
    const source = createCivitaiSource({ baseUrl: server.baseUrl, apiKey: 'secret-key' })
    const resolution = await source.resolve({ source: 'civitai', versionId: 914390 })
    const file = resolution.files.find((f) => resolution.selected.includes(f.path))!
    const response = await source.bytes(file).get(null, new AbortController().signal)
    assertEquals(await response.text(), 'file-bytes')
    assertEquals(apiSawAuth, true)
    assertEquals(storageSawAuth, false)
  } finally {
    await server.close()
  }
})

test('Early Access: a 403 straight from the Civitai API (no redirect) gets a clear message', async () => {
  const fixtureFileId = String(
    (JSON.parse(readFileSync(new URL('./fixtures/model-version-detail.json', import.meta.url), 'utf8')).files[0]).id,
  )
  const server = startFakeCivitai({
    models: MODELS,
    versions: { '914390': 'model-version-detail.json' },
    downloadStatus: { [fixtureFileId]: 403 },
  })
  try {
    const source = createCivitaiSource({ baseUrl: server.baseUrl })
    const resolution = await source.resolve({ source: 'civitai', versionId: 914390 })
    const file = resolution.files[0]
    let message = ''
    try {
      await source.bytes(file).get(null, new AbortController().signal)
    } catch (error) {
      message = String((error as Error).message)
    }
    assert(message.toLowerCase().includes('early access'))
  } finally {
    await server.close()
  }
})

test('signed-URL refresh: an expired storage link is re-resolved once via the download redirect', async () => {
  let storageHits = 0
  const server = startFakeCivitai({
    models: MODELS,
    versions: { '914390': 'model-version-detail.json' },
    flakySignedLinks: true,
    onRequest(req) {
      if (new URL(req.url).pathname.startsWith('/signed-')) storageHits++
    },
  })
  try {
    const source = createCivitaiSource({ baseUrl: server.baseUrl })
    const resolution = await source.resolve({ source: 'civitai', versionId: 914390 })
    const file = resolution.files[0]
    // bytes(file)'s url() always re-resolves to the stable Civitai download endpoint, which
    // re-mints the storage redirect on every hit — so the first storage hit (403, "expired") is
    // followed by exactly one retry (200, "fresh"), per design.md §2's signed-URL rule.
    const response = await source.bytes(file).get(null, new AbortController().signal)
    assertEquals(response.status, 200)
    assertEquals(await response.text(), 'file-bytes')
    assertEquals(storageHits, 2)
  } finally {
    await server.close()
  }
})

test('the key goes to civitai.com and civitai.red (one API, two front ends) and nowhere else', async () => {
  const seen: { host: string; auth: boolean }[] = []
  const original = globalThis.fetch
  globalThis.fetch = ((input: RequestInfo | URL, init?: RequestInit) => {
    const request = new Request(input, init)
    seen.push({ host: new URL(request.url).host, auth: request.headers.has('authorization') })
    return Promise.resolve(new Response(new Uint8Array(1), { status: 206, headers: { 'content-length': '1', 'content-range': 'bytes 0-0/1' } }))
  }) as typeof fetch
  try {
    const source = createCivitaiSource({ apiKey: 'test-key' })
    for (const url of ['https://civitai.com/api/download/models/1', 'https://civitai.red/api/download/models/1', 'https://storage.example/file']) {
      const response = await source.bytes({ path: 'm.safetensors', name: 'm.safetensors', size: 1, sha256: null, format: 'safetensors', url }).get({ start: 0, end: 0 }, new AbortController().signal)
      await response.body?.cancel()
    }
  } finally {
    globalThis.fetch = original
  }
  assertEquals(seen, [{ host: 'civitai.com', auth: true }, { host: 'civitai.red', auth: true }, { host: 'storage.example', auth: false }])
})

test('civitaiApiUrl accepts either Civitai front end and refuses anything else', () => {
  assertEquals(civitaiApiUrl(undefined), undefined)
  assertEquals(civitaiApiUrl(' '), undefined)
  assertEquals(civitaiApiUrl('civitai.red'), 'https://civitai.red/api/v1')
  assertEquals(civitaiApiUrl('https://civitai.com/api/v1/'), 'https://civitai.com/api/v1')
  let refused = false
  try {
    civitaiApiUrl('https://civitai.example')
  } catch {
    refused = true
  }
  assert(refused, 'a non-Civitai API host would receive the key')
})
