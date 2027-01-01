import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import type { ByteSource, Source } from '../../core/src/ports.ts'
import type { CivitaiSearchHit, CivitaiSearchQuery, HfSearchHit, HfSearchQuery, Job, SearchPage, SearchQuery, SourceVocabulary } from '../../core/src/types.ts'
import type { WeightroomConfiguration } from '../../core/src/configuration.ts'
import type { ApiError, ModelPage, ModelView } from '../src/contract.ts'
import { fakeHuggingFace, until, withServer } from './helpers.ts'

/**
 * `PUT/GET /api/configure` and the scope it puts on search, vocabulary, taxonomy, targets, the
 * library and downloads — docs/design.md's "Host configuration".
 */

function civitaiHit(id: string, type: string, baseModel: string): CivitaiSearchHit {
  return {
    source: 'civitai', id, name: `model ${id}`, kind: null, family: null, tags: [], nsfw: false,
    civitai: { type, baseModels: [baseModel] },
  }
}

function hfHit(id: string, kind: HfSearchHit['kind'], family: string | null, nsfw = false): HfSearchHit {
  return {
    source: 'hf', id, name: id, kind, family, tags: [], nsfw,
    hf: { quantizations: [], dtypes: [], gated: false, baseModels: [] },
  }
}

/** A fake source that records the last query it was asked and answers with fixed hits (classified like a real source would). */
function fakeSource(id: 'civitai' | 'hf', hits: (CivitaiSearchHit | HfSearchHit)[], onSearch?: (query: SearchQuery) => void): Source {
  return {
    id,
    search: (query) => {
      onSearch?.(query)
      return Promise.resolve({ hits, next: null })
    },
    vocabulary: () =>
      Promise.resolve(
        id === 'civitai'
          ? ({ source: 'civitai', types: ['Checkpoint', 'LORA', 'VAE'], baseModels: ['Illustrious', 'NoobAI', 'SDXL 1.0', 'Flux.1 D'] } as SourceVocabulary)
          : ({ source: 'hf', tasks: [], libraries: [], licenses: [] } as SourceVocabulary),
      ),
    detail: () => Promise.reject(new Error('not used')),
    resolve: () => Promise.reject(new Error('not used')),
    bytes: (): ByteSource => {
      throw new Error('not used')
    },
  }
}

test('PUT /api/configure validates, persists, and scopes GET /api/configure', async () => {
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }

    const empty = await (await fetch(`${url}/api/configure`, { headers })).json() as WeightroomConfiguration
    assertEquals(empty, {})

    const bad = await fetch(`${url}/api/configure`, { method: 'PUT', headers, body: JSON.stringify({ rules: [{ kinds: ['not-a-kind'], families: [{ within: 'not-a-family' }] }] }) })
    assertEquals(bad.status, 400)
    const error = await bad.json() as ApiError
    assert(error.error.message.includes('not-a-family'))
    assert(error.error.message.includes('not-a-kind'))

    const configuration: WeightroomConfiguration = { rules: [{ kinds: ['checkpoint', 'lora'], families: [{ within: 'illustrious' }] }], by: 'AIStudio' }
    const put = await fetch(`${url}/api/configure`, { method: 'PUT', headers, body: JSON.stringify(configuration) })
    assertEquals(put.status, 200)
    assertEquals(await put.json(), configuration)

    const got = await (await fetch(`${url}/api/configure`, { headers })).json() as WeightroomConfiguration
    assertEquals(got, configuration)
  })
})

test('a configuration survives a restart (persisted in weightroom.json)', async () => {
  const home = await mkdtemp(join(tmpdir(), 'weightroom-configure-'))
  try {
    await withServer(async ({ url, token }) => {
      const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }
      await fetch(`${url}/api/configure`, { method: 'PUT', headers, body: JSON.stringify({ rules: [{ kinds: ['checkpoint'], families: [{ within: 'sdxl' }] }] }) })
    }, { home })
    await withServer(async ({ url, token }) => {
      const headers = { authorization: `Bearer ${token}` }
      const configuration = await (await fetch(`${url}/api/configure`, { headers })).json() as WeightroomConfiguration
      assertEquals(configuration, { rules: [{ kinds: ['checkpoint'], families: [{ within: 'sdxl' }] }] })
    }, { home })
  } finally {
    await rm(home, { recursive: true, force: true })
  }
})

test('/api/search: scope and family/kind terms narrow the outgoing query and filter the returned hits', async () => {
  let sentCivitai: CivitaiSearchQuery | undefined
  const civitaiHits = [
    { ...civitaiHit('1', 'LORA', 'Illustrious'), kind: 'lora', family: 'illustrious' } as CivitaiSearchHit,
    { ...civitaiHit('2', 'Checkpoint', 'SDXL 1.0'), kind: 'checkpoint', family: 'sdxl' } as CivitaiSearchHit,
  ]
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}` }
    const putHeaders = { ...headers, 'content-type': 'application/json' }
    await fetch(`${url}/api/configure`, { method: 'PUT', headers: putHeaders, body: JSON.stringify({ rules: [{ kinds: ['lora'], families: [{ within: 'illustrious' }] }] }) })

    const page = await (await fetch(`${url}/api/search?source=civitai`, { headers })).json() as { hits: CivitaiSearchHit[] }
    // the checkpoint/sdxl hit is outside the scope (kind: lora only, family: illustrious only) and is dropped
    assertEquals(page.hits.map((hit) => hit.id), ['1'])
    assert(sentCivitai?.types?.includes('LORA'), JSON.stringify(sentCivitai))
    assert(!sentCivitai?.types?.includes('Checkpoint'), JSON.stringify(sentCivitai))
    assert(sentCivitai?.baseModels?.includes('Illustrious'), JSON.stringify(sentCivitai))
    assert(!sentCivitai?.baseModels?.includes('SDXL 1.0'), JSON.stringify(sentCivitai))

    // all=true bypasses the scope entirely
    const unscoped = await (await fetch(`${url}/api/search?source=civitai&all=true`, { headers })).json() as { hits: CivitaiSearchHit[] }
    assertEquals(unscoped.hits.map((hit) => hit.id).sort(), ['1', '2'])

    // weightroom's own family=/kind= terms map into Civitai's vocabulary too, intersected with the request's own filters
    sentCivitai = undefined
    await fetch(`${url}/api/search?source=civitai&all=true&kind=checkpoint`, { headers })
    const sentKinds = (sentCivitai as CivitaiSearchQuery | undefined)?.types
    assert(sentKinds?.includes('Checkpoint'))
    assert(!sentKinds?.includes('LORA'))
  }, { sources: { civitai: fakeSource('civitai', civitaiHits, (q) => { sentCivitai = q as CivitaiSearchQuery }), hf: await fakeHuggingFace() } })
})

test('/api/search: a host that disallows NSFW forces nsfw=false and applies safeRating/hiddenWords on Civitai, and nsfw=false on the Hub', async () => {
  let sentCivitai: CivitaiSearchQuery | undefined
  let sentHf: HfSearchQuery | undefined
  const civitaiHits = [{ ...civitaiHit('1', 'LORA', 'Illustrious'), kind: 'lora', family: 'illustrious', nsfw: true } as CivitaiSearchHit]
  const hfHits = [hfHit('a/b', 'lora', 'illustrious', true)]
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}` }
    await fetch(`${url}/api/configure`, {
      method: 'PUT', headers: { ...headers, 'content-type': 'application/json' },
      body: JSON.stringify({ nsfw: { allowed: false, safeRating: 'pg', hiddenWords: ['nsfw'] } }),
    })

    const civitaiPage = await (await fetch(`${url}/api/search?source=civitai&nsfw=true`, { headers })).json() as { hits: CivitaiSearchHit[] }
    assertEquals(sentCivitai?.nsfw, false, 'the request asked for nsfw but the scope forces it off')
    assertEquals(sentCivitai?.safeRating, 'pg')
    assertEquals(sentCivitai?.hiddenWords, ['nsfw'])
    assertEquals(civitaiPage.hits.length, 0, 'an nsfw hit is filtered even if the fake source ignored nsfw:false')

    const hfPage = await (await fetch(`${url}/api/search?source=hf&nsfw=true`, { headers })).json() as { hits: HfSearchHit[] }
    assertEquals(sentHf?.nsfw, false)
    assertEquals(hfPage.hits.length, 0)
  }, { sources: { civitai: fakeSource('civitai', civitaiHits, (q) => { sentCivitai = q as CivitaiSearchQuery }), hf: fakeSource('hf', hfHits, (q) => { sentHf = q as HfSearchQuery }) } })
})

test('/api/sources/:source/vocabulary is narrowed to the scope', async () => {
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}` }
    await fetch(`${url}/api/configure`, { method: 'PUT', headers: { ...headers, 'content-type': 'application/json' }, body: JSON.stringify({ rules: [{ kinds: ['lora'], families: [{ within: 'illustrious' }] }] }) })
    const vocabulary = await (await fetch(`${url}/api/sources/civitai/vocabulary`, { headers })).json() as Extract<SourceVocabulary, { source: 'civitai' }>
    assertEquals(vocabulary.types, ['LORA'])
    assertEquals(vocabulary.baseModels, ['Illustrious', 'NoobAI'])

    const unscoped = await (await fetch(`${url}/api/sources/civitai/vocabulary?all=true`, { headers })).json() as Extract<SourceVocabulary, { source: 'civitai' }>
    assertEquals(unscoped.types, ['Checkpoint', 'LORA', 'VAE'])
  }, { sources: { civitai: fakeSource('civitai', []), hf: await fakeHuggingFace() } })
})

test('/api/search: a family wanted for one kind never opens others, and a rule for one source stays off the other', async () => {
  let sentCivitai: CivitaiSearchQuery | undefined
  const civitaiHits = [
    { ...civitaiHit('1', 'LORA', 'Krea 2'), kind: 'lora', family: 'krea2' } as CivitaiSearchHit,
    { ...civitaiHit('2', 'Checkpoint', 'Qwen 2.1'), kind: 'checkpoint', family: 'qwen-image-2.1' } as CivitaiSearchHit,
    { ...civitaiHit('3', 'LORA', 'Qwen 3'), kind: 'lora', family: 'qwen3' } as CivitaiSearchHit,
  ]
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}` }
    await fetch(`${url}/api/configure`, { method: 'PUT', headers: { ...headers, 'content-type': 'application/json' }, body: JSON.stringify({ rules: [
      { kinds: ['lora'], families: [{ within: 'krea2' }] },
      // a VAE family: only its VAEs, not its checkpoints
      { kinds: ['vae'], families: [{ is: 'qwen-image' }] },
      // an LLM family, from the Hub only
      { kinds: ['llm'], families: [{ is: 'qwen3.8-flash-next' }], formats: ['gguf'], sources: ['hf'] },
    ] }) })
    const page = await (await fetch(`${url}/api/search?source=civitai`, { headers })).json() as { hits: CivitaiSearchHit[] }
    assertEquals(page.hits.map((hit) => hit.id), ['1'])
    assert(!sentCivitai?.types?.includes('LLM'), `the Hub-only LLM rule adds nothing to Civitai: ${JSON.stringify(sentCivitai)}`)
    assert(!sentCivitai?.baseModels?.includes('Qwen 3'), JSON.stringify(sentCivitai))
    const vocabulary = await (await fetch(`${url}/api/sources/civitai/vocabulary`, { headers })).json() as { baseModels: string[]; types: string[] }
    // the VAE family opens no checkpoints, and none of the fixture's base models (SDXL, Illustrious, Flux) is wanted
    assertEquals([vocabulary.types, vocabulary.baseModels], [['LORA', 'VAE'], []])
  }, { sources: { civitai: fakeSource('civitai', civitaiHits, (q) => { sentCivitai = q as CivitaiSearchQuery }), hf: await fakeHuggingFace() } })
})

test('/api/taxonomy and /api/targets are narrowed to the scope (families include their descendants; targets need a touching rule)', async () => {
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}` }
    await fetch(`${url}/api/configure`, { method: 'PUT', headers: { ...headers, 'content-type': 'application/json' }, body: JSON.stringify({ rules: [{ kinds: ['checkpoint', 'lora', 'vae'], families: [{ within: 'illustrious' }] }] }) })

    const taxonomy = await (await fetch(`${url}/api/taxonomy`, { headers })).json() as { families: { id: string }[] }
    const ids = taxonomy.families.map((f) => f.id)
    assert(ids.includes('illustrious'))
    assert(ids.includes('noobai'), 'a descendant of a configured family is in scope')
    assert(!ids.includes('sdxl'), 'the parent of a configured family is not automatically in scope')
    assert(!ids.includes('flux1-dev'))

    const targets = await (await fetch(`${url}/api/targets`, { headers })).json() as { id: string }[]
    assert(targets.some((t) => t.id === 'comfyui/sdxl-illustrious'), 'a target with an accept rule touching the configured family stays')
    assert(!targets.some((t) => t.id === 'comfyui/flux1-dev'), 'a target with no rule touching the configured family is dropped')

    const allTargets = await (await fetch(`${url}/api/targets?all=true`, { headers })).json() as { id: string }[]
    assert(allTargets.some((t) => t.id === 'comfyui/flux1-dev'))
  }, { sources: { civitai: fakeSource('civitai', []), hf: await fakeHuggingFace() } })
})

test('/api/models hides records outside the scope (and shows them again with all=true)', async () => {
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }
    const job = await (await fetch(`${url}/api/downloads`, { method: 'POST', headers, body: JSON.stringify({ ref: 'hf:stabilityai/sdxl-vae' }) })).json() as Job
    await until(async () => {
      const current = await (await fetch(`${url}/api/jobs/${job.id}`, { headers })).json() as Job
      return current.state === 'done' ? current : null
    })
    const id = job.modelIds?.[0]

    await fetch(`${url}/api/configure`, { method: 'PUT', headers, body: JSON.stringify({ rules: [{ kinds: ['checkpoint', 'lora', 'vae'], families: [{ within: 'illustrious' }] }] }) })

    const scoped = await (await fetch(`${url}/api/models`, { headers })).json() as ModelPage
    assertEquals(scoped.total, 0, 'the sdxl-family VAE is outside the illustrious-only scope')

    const unscoped = await (await fetch(`${url}/api/models?all=true`, { headers })).json() as ModelPage
    assertEquals(unscoped.total, 1)

    if (id) {
      const detail = await fetch(`${url}/api/models/${id}`, { headers })
      assertEquals(detail.status, 404)
      await detail.body?.cancel()
      const detailAll = await fetch(`${url}/api/models/${id}?all=true`, { headers })
      assertEquals(detailAll.status, 200)
      const view = await detailAll.json() as ModelView
      assertEquals(view.record.id, id)
    }
  })
})

test('POST /api/downloads refuses (409) a version whose family is known and outside the scope', async () => {
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }
    await fetch(`${url}/api/configure`, { method: 'PUT', headers, body: JSON.stringify({ rules: [{ kinds: ['checkpoint', 'lora', 'vae'], families: [{ within: 'illustrious' }] }] }) })

    const refused = await fetch(`${url}/api/downloads`, { method: 'POST', headers, body: JSON.stringify({ ref: 'hf:stabilityai/sdxl-vae' }) })
    assertEquals(refused.status, 409)
    await refused.body?.cancel()

    // `all=true` on the query string bypasses the refusal
    const viaQuery = await fetch(`${url}/api/downloads?all=true`, { method: 'POST', headers, body: JSON.stringify({ ref: 'hf:stabilityai/sdxl-vae' }) })
    assertEquals(viaQuery.status, 201)
    const started = await viaQuery.json() as Job
    // let the download finish before the server (and its job store) closes
    await until(async () => {
      const current = await (await fetch(`${url}/api/jobs/${started.id}`, { headers })).json() as Job
      return current.state === 'done' || current.state === 'failed' ? current : null
    })
  })
})

test('/api/search: `next` is a marker of its own search; a marker of another search starts that search at its first page', async () => {
  const cursors: (string | undefined)[] = []
  const civitai: Source = { ...fakeSource('civitai', []), search: (query) => {
    cursors.push(query.cursor)
    return Promise.resolve({ hits: [], next: query.cursor ? '200|1|2' : '100|1|2' })
  } }
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}` }
    const get = async (query: string) => await (await fetch(`${url}/api/search?source=civitai&all=true&${query}`, { headers })).json() as SearchPage
    const first = await get('q=anime&baseModels=Qwen%202.1')
    assert(first.next && first.next !== '100|1|2' && !first.restarted, JSON.stringify(first))
    const second = await get(`q=anime&baseModels=Qwen%202.1&cursor=${encodeURIComponent(first.next!)}`)
    assertEquals([cursors[1], second.restarted], ['100|1|2', undefined])
    // the same marker handed to a search with other words, or a bare cursor, is never sent to Civitai
    const other = await get(`q=pixel&baseModels=Qwen%202.1&cursor=${encodeURIComponent(first.next!)}`)
    const bare = await get('q=anime&baseModels=Qwen%202.1&cursor=24')
    assertEquals([cursors[2], other.restarted, cursors[3], bare.restarted], [undefined, true, undefined, true])
  }, { sources: { civitai, hf: await fakeHuggingFace() } })
})

test('/api/targets: the MiniMax H3 target is served, and a scope on H3 families keeps it (the Qwen3-VL 32B encoder is its own family)', async () => {
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}` }
    await fetch(`${url}/api/configure`, { method: 'PUT', headers: { ...headers, 'content-type': 'application/json' }, body: JSON.stringify({ rules: [
      { kinds: ['diffusion-model', 'checkpoint', 'lora'], families: [{ within: 'minimax-h3' }] },
      { kinds: ['text-encoder'], families: [{ is: 'qwen3-vl-32b' }] },
      { kinds: ['vae'], families: [{ is: 'minimax-h3' }, { is: 'minimax-h3-audio' }] },
    ] }) })
    const targets = await (await fetch(`${url}/api/targets`, { headers })).json() as { id: string }[]
    assert(targets.some((t) => t.id === 'comfyui/minimax-h3'))
    assert(!targets.some((t) => t.id === 'comfyui/flux1-dev'))
    const taxonomy = await (await fetch(`${url}/api/taxonomy`, { headers })).json() as { families: { id: string }[] }
    const ids = taxonomy.families.map((f) => f.id)
    assert(['minimax-h3', 'minimax-h3-audio', 'qwen3-vl-32b'].every((id) => ids.includes(id)), ids.join())
    assert(!ids.includes('qwen3-vl'), 'the encoder family is `is`, not its parent')
    const result = await (await fetch(`${url}/api/configure`, { method: 'PUT', headers: { ...headers, 'content-type': 'application/json' }, body: JSON.stringify({ rules: [{ kinds: ['vae'], families: [{ is: 'minimax-h3-nope' }] }] }) })).status
    assertEquals(result, 400)
  }, { sources: { civitai: fakeSource('civitai', []), hf: await fakeHuggingFace() } })
})
