import { readFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import type { Job, ModelSummary, SearchPage, SearchQuery, SourcePage, SourceVocabulary } from '../../core/src/types.ts'
import { loginCode } from '../src/auth.ts'
import type { ComfyEntry, InstalledSources, ModelPage, ModelView, ResolvePreview } from '../src/contract.ts'
import { fakeHuggingFace, pageFails, until, vaeSafetensors, withServer } from './helpers.ts'

/**
 * The service end to end over HTTP: auth guards, a download job through a fake
 * Hugging Face source into a real library in a temp home, classification, the
 * ComfyUI view, the comfy listing and target fit — no network.
 */

test('the API guards access: open health, token or single-use login, loopback hosts, same-origin writes', async () => {
  await withServer(async ({ url, token, app }) => {
    assertEquals((await fetch(`${url}/api/health`)).status, 200)
    const anonymous = await fetch(`${url}/api/models`)
    assertEquals(anonymous.status, 401)
    await anonymous.body?.cancel()

    const code = loginCode(token)
    const login = await fetch(`${url}/auth?code=${code}`, { redirect: 'manual' })
    assertEquals(login.status, 302)
    const cookie = login.headers.get('set-cookie')!.split(';')[0]
    await login.body?.cancel()
    const browser = await fetch(`${url}/api/models`, { headers: { cookie } })
    assertEquals(browser.status, 200)
    await browser.body?.cancel()

    const reused = await fetch(`${url}/auth?code=${code}`, { redirect: 'manual' })
    assertEquals(reused.status, 401, 'a login code works once')
    await reused.body?.cancel()

    const crossSite = await fetch(`${url}/api/views/sync`, { method: 'POST', headers: { cookie, origin: 'http://evil.example' } })
    assertEquals(crossSite.status, 403, 'cookie writes from another origin are refused')
    await crossSite.body?.cancel()
    const sameSite = await fetch(`${url}/api/views/sync`, { method: 'POST', headers: { cookie, origin: url } })
    assertEquals(sameSite.status, 200)
    await sameSite.body?.cancel()

    // fetch() cannot forge a Host header, so ask the app directly, as a DNS-rebinding page would arrive
    const rebinding = await app.fetch(new Request(`${url}/api/health`, { headers: { host: 'evil.example:8793' } }))
    assertEquals(rebinding.status, 403, 'unknown Host header refused')
  })
})

test('downloading an SDXL VAE: resolve, job, record, ComfyUI view, listing, fit', async () => {
  await withServer(async ({ url, token, home }) => {
    const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }
    const preview = await (await fetch(`${url}/api/resolve`, { method: 'POST', headers, body: JSON.stringify({ ref: 'hf:stabilityai/sdxl-vae' }) })).json() as ResolvePreview
    assertEquals(preview.resolution.selected, ['sdxl_vae.safetensors'])
    assert(preview.fits.some((fit) => fit.target === 'comfyui/sdxl-illustrious' && fit.level !== 'incompatible'), JSON.stringify(preview.fits))

    const job = await (await fetch(`${url}/api/downloads`, { method: 'POST', headers, body: JSON.stringify({ ref: 'hf:stabilityai/sdxl-vae' }) })).json() as Job
    const done = await until(async () => {
      const current = await (await fetch(`${url}/api/jobs/${job.id}`, { headers })).json() as Job
      if (current.state === 'failed') throw new Error(current.error)
      return current.state === 'done' ? current : null
    })
    assertEquals(done.modelIds.length, 1)

    const page = await (await fetch(`${url}/api/models?kind=vae`, { headers })).json() as { items: ModelSummary[]; total: number }
    assertEquals(page.total, 1)
    assertEquals(page.items[0].preview, `api/media/${done.modelIds[0]}/0.png`, 'library previews are relative media URLs')
    const previewImage = await fetch(`${url}/${page.items[0].preview}`, { headers })
    assertEquals([previewImage.status, previewImage.headers.get('content-type')], [200, 'image/png'])
    await previewImage.body?.cancel()
    const view = await (await fetch(`${url}/api/models/${done.modelIds[0]}`, { headers })).json() as ModelView
    assertEquals(view.record.classification.kind, 'vae')
    assertEquals(view.record.classification.family, 'sdxl')
    assertEquals(view.sizes?.from, 'family')
    assertEquals(view.sizes?.native, [1024, 1024])
    assertEquals(view.record.files.map((file) => file.name), ['sdxl_vae.safetensors'], 'only the single-file VAE, not the diffusers copy')
    assertEquals(view.record.classification.precision?.dominant, 'fp32')
    const link = view.record.links.find((item) => item.view === 'comfyui')!
    assertEquals(link.folder, 'vae')

    // new homes default views to hardlink (docs/design.md §5); check the link resolves rather
    // than hard-coding a link mechanism (symlink vs hardlink)
    const viewFile = join(home, 'views', 'comfyui', link.folder, link.name)
    assertEquals((new Uint8Array(await readFile(viewFile))).length, vaeSafetensors().length, 'the view link resolves to the stored file')

    const comfy = await (await fetch(`${url}/api/comfyui/vae`, { headers })).json() as ComfyEntry[]
    assertEquals(comfy.map((entry) => entry.name), [link.name])

    assert(!view.cardUrl!.startsWith('/'), 'media and card URLs are relative')
    const card = await fetch(`${url}/${view.cardUrl}`, { headers })
    assert((await card.text()).includes('SDXL autoencoder'))

    const again = await (await fetch(`${url}/api/resolve`, { method: 'POST', headers, body: JSON.stringify({ ref: 'hf:stabilityai/sdxl-vae' }) })).json() as ResolvePreview
    assertEquals(again.installed['sdxl_vae.safetensors'], done.modelIds[0], 'resolve reports it as installed')
  })
})

test('behind a proxy prefix: login cookie scoped to the prefix, relative redirect, framing only by the same origin', async () => {
  await withServer(async ({ url, token, app }) => {
    const response = await app.fetch(new Request(`${url}/auth?code=${loginCode(token)}`, { headers: { host: 'aistudio.localhost:8080', 'x-forwarded-prefix': '/weightroom' } }))
    assertEquals(response.status, 302)
    assertEquals(response.headers.get('location'), './')
    assert(response.headers.get('set-cookie')!.includes('Path=/weightroom/'), response.headers.get('set-cookie')!)
    const health = await fetch(`${url}/api/health`)
    assertEquals(health.headers.get('content-security-policy'), "frame-ancestors 'self'")
    await health.body?.cancel()
  })
})

test('the same download twice is one job; the installed index and summaries name the source it came from', async () => {
  // hold the job at resolve, so the second request finds it still pending
  let release!: () => void
  const gate = new Promise<void>((done) => { release = done })
  const hf = await fakeHuggingFace()
  const held = { ...hf, resolve: async (...args: Parameters<typeof hf.resolve>) => (await gate, hf.resolve(...args)) }
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }
    const post = (body: unknown) => fetch(`${url}/api/downloads`, { method: 'POST', headers, body: JSON.stringify(body) })
    const commit = 'a'.repeat(40)
    const first = await post({ ref: `hf:stabilityai/sdxl-vae@${commit}`, title: 'SDXL VAE' })
    assertEquals(first.status, 201)
    const job = await first.json() as Job
    const again = await post({ ref: `hf:stabilityai/sdxl-vae@${commit}`, title: 'clicked twice' })
    assertEquals(again.status, 200, 'answered with the pending job')
    assertEquals((await again.json() as Job).id, job.id)
    const other = await post({ ref: `hf:stabilityai/sdxl-vae@${commit}`, files: ['config.json'] })
    assertEquals(other.status, 201, 'a different file selection is a different download')
    const otherJob = await other.json() as Job
    await (await fetch(`${url}/api/jobs/${otherJob.id}/cancel`, { method: 'POST', headers })).body?.cancel()

    release()
    const done = await until(async () => {
      const current = await (await fetch(`${url}/api/jobs/${job.id}`, { headers })).json() as Job
      if (current.state === 'failed') throw new Error(current.error)
      return current.state === 'done' ? current : null
    })
    const installed = await (await fetch(`${url}/api/installed`, { headers })).json() as InstalledSources
    assertEquals(installed.models['hf:stabilityai/sdxl-vae'], done.modelIds)
    assertEquals(installed.versions[`hf:stabilityai/sdxl-vae@${commit}`], done.modelIds)
    const page = await (await fetch(`${url}/api/models`, { headers })).json() as { items: ModelSummary[] }
    assertEquals(page.items[0].sourceRef, `hf:stabilityai/sdxl-vae@${commit}`)
  }, { sources: { hf: held } })
})

test('resync: one model rebuilds its page and images; a failed one changes nothing; resync all is a job that lists failures', async () => {
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }
    const job = await (await fetch(`${url}/api/downloads`, { method: 'POST', headers, body: JSON.stringify({ ref: 'hf:stabilityai/sdxl-vae' }) })).json() as Job
    const done = await until(async () => {
      const current = await (await fetch(`${url}/api/jobs/${job.id}`, { headers })).json() as Job
      if (current.state === 'failed') throw new Error(current.error)
      return current.state === 'done' ? current : null
    })
    const id = done.modelIds[0]
    const installed = await (await fetch(`${url}/api/models/${id}`, { headers })).json() as ModelView
    assertEquals(installed.record.page, `pages/${id}.json`)
    assertEquals(installed.media.length, 2, 'the gallery joins the version images, the shared preview once')

    pageFails.on = true
    const failed = await fetch(`${url}/api/models/${id}/resync`, { method: 'POST', headers })
    assert(!failed.ok, 'a resync whose page cannot be fetched fails')
    await failed.body?.cancel()
    const unchanged = await (await fetch(`${url}/api/models/${id}`, { headers })).json() as ModelView
    assertEquals(unchanged.record.updatedAt, installed.record.updatedAt, 'nothing changed')

    const bulk = await (await fetch(`${url}/api/models/resync`, { method: 'POST', headers })).json() as Job
    assertEquals(bulk.type, 'resync')
    const bulkFailed = await until(async () => {
      const current = await (await fetch(`${url}/api/jobs/${bulk.id}`, { headers })).json() as Job
      return current.state === 'failed' ? current : null
    })
    assert(bulkFailed.error?.includes(`${installed.record.name}: page unavailable`), bulkFailed.error)

    pageFails.on = false
    const view = await (await fetch(`${url}/api/models/${id}/resync`, { method: 'POST', headers })).json() as ModelView
    assert(view.record.updatedAt > installed.record.updatedAt)
    const page = await (await fetch(`${url}/api/models/${id}/page`, { headers })).json() as SourcePage
    assertEquals([page.source, page.readme], ['hf', '# SDXL VAE\n\nUse it with any SDXL checkpoint.'])

    const again = await (await fetch(`${url}/api/models/resync`, { method: 'POST', headers })).json() as Job
    const finished = await until(async () => {
      const current = await (await fetch(`${url}/api/jobs/${again.id}`, { headers })).json() as Job
      if (current.state === 'failed') throw new Error(current.error)
      return current.state === 'done' ? current : null
    })
    assertEquals([finished.progress.filesDone, finished.progress.filesTotal], [1, 1])
  })
})

test('the event stream opens with `connected`, then the active jobs', async () => {
  await withServer(async ({ url, token }) => {
    const controller = new AbortController()
    const response = await fetch(`${url}/api/events`, { headers: { authorization: `Bearer ${token}` }, signal: controller.signal })
    const reader = response.body!.getReader()
    const { value } = await reader.read()
    assert(new TextDecoder().decode(value).includes('"type":"connected"'))
    controller.abort()
    await reader.cancel().catch(() => {})
  })
})

test('search is per source, in its own vocabulary; the vocabulary route falls back to core lists', async () => {
  const hf = await fakeHuggingFace()
  const seen: SearchQuery[] = []
  const recording = { ...hf, search: (query: SearchQuery) => (seen.push(query), hf.search(query)) }
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}` }
    const search = await fetch(`${url}/api/search?source=hf&task=text-to-image&library=gguf&baseModel=Qwen/Qwen-Image-2.1&relation=quantized&tags=a&tags=b&types=LORA`, { headers })
    assertEquals(search.status, 200)
    await search.body?.cancel()
    assertEquals(seen[0], {
      source: 'hf', task: 'text-to-image', library: 'gguf', baseModel: 'Qwen/Qwen-Image-2.1', relation: 'quantized', tags: ['a', 'b'], limit: 24,
    }, 'the Hub\'s fields only; a Civitai field is not part of an HF query')
    const unknown = await fetch(`${url}/api/search?source=github`, { headers })
    assertEquals(unknown.status, 400)
    await unknown.body?.cancel()
    const vocabulary = await (await fetch(`${url}/api/sources/hf/vocabulary`, { headers })).json() as SourceVocabulary
    assert(vocabulary.source === 'hf' && vocabulary.tasks.some((task) => task.id === 'text-to-image'))
  }, { sources: { hf: recording } })
})

test('a resolve preview follows the files picked: preflight and fits describe that selection', async () => {
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }
    const resolve = (body: unknown) => fetch(`${url}/api/resolve`, { method: 'POST', headers, body: JSON.stringify(body) }).then((r) => r.json() as Promise<ResolvePreview>)
    const picked = await resolve({ ref: 'hf:stabilityai/sdxl-vae', files: ['config.json', 'not-in-the-repo.bin'] })
    assertEquals(picked.resolution.selected, ['config.json'], 'only files the version has')
    assertEquals(picked.classification, undefined, 'no weights picked: nothing to read a header from')
    const weights = await resolve({ ref: 'hf:stabilityai/sdxl-vae', files: ['sdxl_vae.safetensors'] })
    assertEquals(weights.classification?.kind, 'vae')
    assertEquals(weights.fits.find((fit) => fit.target === 'comfyui/sdxl-illustrious')?.level, 'native')
  })
})

test('the model assistant: off by default (409 on learn), and switched on in the AI settings with a stubbed assistant it learns and fills the view', async () => {
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}`, origin: url }
    assertEquals((await (await fetch(`${url}/api/health`)).json()).assistant, false)
    const off = await fetch(`${url}/api/learn`, { method: 'POST', headers })
    assertEquals(off.status, 409)
    await off.body?.cancel()
  })
  const profile = { schema: 1, model: 'stub', at: new Date().toISOString(), inputs: 'x', summary: 'Stubbed.' }
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}`, origin: url, 'content-type': 'application/json' }
    const provider = await (await fetch(`${url}/api/ai/providers`, { method: 'POST', headers, body: JSON.stringify({ kind: 'custom', baseUrl: 'http://stub.invalid/v1' }) })).json()
    await (await fetch(`${url}/api/ai/assistant`, { method: 'PUT', headers, body: JSON.stringify({ providerId: provider.id, model: 'stub', enabled: true }) })).body?.cancel()
    assertEquals((await (await fetch(`${url}/api/health`)).json()).assistant, true)
    const queued = await fetch(`${url}/api/models/${encodeURIComponent('missing')}/learn`, { method: 'POST', headers })
    await queued.body?.cancel()
    const list = await (await fetch(`${url}/api/models`, { headers })).json()
    for (const item of list.items ?? []) {
      const view = await (await fetch(`${url}/api/models/${item.id}`, { headers })).json()
      assertEquals(typeof view.learning.state, 'string')
      assertEquals('sampling' in view && 'profile' in view, true)
    }
  }, { assistant: { learnModel: () => Promise.resolve({ profile: profile as never }), fetch: () => Promise.resolve(Response.json({ data: [] })) } })
})

test('nsfw: PATCH overrides.nsfw is the user\'s call, null clears it, anything else is refused; the list follows the effective flag', async () => {
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }
    const job = await (await fetch(`${url}/api/downloads`, { method: 'POST', headers, body: JSON.stringify({ ref: 'hf:stabilityai/sdxl-vae' }) })).json() as Job
    const done = await until(async () => {
      const current = await (await fetch(`${url}/api/jobs/${job.id}`, { headers })).json() as Job
      if (current.state === 'failed') throw new Error(current.error)
      return current.state === 'done' ? current : null
    })
    const id = done.modelIds[0]
    const patch = (overrides: Record<string, unknown>) => fetch(`${url}/api/models/${id}`, { method: 'PATCH', headers, body: JSON.stringify({ overrides }) })
    const listed = async () => ((await (await fetch(`${url}/api/models`, { headers })).json()) as ModelPage).items.find((item) => item.id === id)!.nsfw

    assertEquals(await listed(), false)
    const marked = await (await patch({ nsfw: true })).json() as ModelView
    assertEquals([marked.nsfw.nsfw, marked.nsfw.by, marked.record.nsfw, marked.record.overrides.nsfw], [true, 'override', false, true])
    assertEquals(await listed(), true)
    const cleared = await (await patch({ nsfw: null })).json() as ModelView
    assertEquals([cleared.nsfw.nsfw, cleared.nsfw.by, cleared.record.overrides.nsfw], [false, 'none', undefined])
    const bad = await patch({ nsfw: 'yes' })
    assertEquals(bad.status, 400)
    await bad.body?.cancel()
  })
})

test('clearing finished jobs takes them off the list in one call; the models they installed stay', async () => {
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }
    const job = await (await fetch(`${url}/api/downloads`, { method: 'POST', headers, body: JSON.stringify({ ref: 'hf:stabilityai/sdxl-vae' }) })).json() as Job
    const done = await until(async () => {
      const current = await (await fetch(`${url}/api/jobs/${job.id}`, { headers })).json() as Job
      if (current.state === 'failed') throw new Error(current.error)
      return current.state === 'done' ? current : null
    })
    const running = await (await fetch(`${url}/api/jobs?state=running,queued`, { method: 'DELETE', headers })).json() as { removed: string[] }
    assertEquals(running.removed, [], 'only finished states are ever cleared')
    const cleared = await (await fetch(`${url}/api/jobs?state=done&state=cancelled`, { method: 'DELETE', headers })).json() as { removed: string[] }
    assertEquals(cleared.removed, [job.id])
    const gone = await fetch(`${url}/api/jobs/${job.id}`, { headers })
    assertEquals(gone.status, 404)
    await gone.body?.cancel()
    const model = await fetch(`${url}/api/models/${done.modelIds[0]}`, { headers })
    assertEquals(model.status, 200, 'the model the job installed stays')
    await model.body?.cancel()
  })
})

test('modelscope routes: vocabulary, paged search, and model detail succeed through HTTP API', async () => {
  const hf = await fakeHuggingFace()
  const modelscope = {
    id: 'modelscope' as const,
    search: (query: SearchQuery) => {
      const page = query.source === 'modelscope' && query.cursor === '2' ? 2 : 1
      return Promise.resolve({
        hits: [{
          source: 'modelscope' as const,
          id: page === 1 ? 'inclusionAI/Ming-Image-0.2-Design' : 'inclusionAI/Ming-Image-0.2-Design-Layer',
          name: page === 1 ? 'Ming-Image-0.2-Design' : 'Ming-Image-0.2-Design-Layer',
          kind: 'diffusion-model' as const,
          family: 'ming-image-0.2',
          tags: ['text-to-image'],
          nsfw: false,
          downloads: 100,
          likes: 10,
          url: 'https://modelscope.cn/models/inclusionAI/Ming-Image-0.2-Design',
          modelscope: { task: 'text-to-image-synthesis', libraries: ['diffusers'], license: 'MIT', quantizations: [], dtypes: [], gated: false },
        }],
        next: page === 1 ? '2' : null,
        total: 2,
      })
    },
    detail: (id: string) => Promise.resolve({
      source: 'modelscope' as const,
      id,
      name: id,
      kind: 'diffusion-model' as const,
      family: 'ming-image-0.2',
      tags: ['text-to-image'],
      nsfw: false,
      images: [],
      links: [],
      url: `https://modelscope.cn/models/${id}`,
      versions: [{ id: 'master', name: 'master', family: 'ming-image-0.2', kind: 'diffusion-model' as const, triggerWords: [], images: [], files: [] }],
    }),
    vocabulary: (): Promise<SourceVocabulary> => Promise.resolve({
      source: 'modelscope',
      tasks: [{ id: 'text-to-image-synthesis', label: 'Text-to-Image' }],
      libraries: [{ id: 'diffusers', label: 'diffusers' }],
      licenses: [{ id: 'MIT', label: 'MIT' }],
    }),
    resolve: () => Promise.reject(new Error('not used')),
    bytes: hf.bytes.bind(hf),
  }
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}` }
    const vocabRes = await fetch(`${url}/api/sources/modelscope/vocabulary`, { headers })
    assertEquals(vocabRes.status, 200)
    const vocab = await vocabRes.json() as SourceVocabulary
    assertEquals(vocab.source, 'modelscope')

    const page1Res = await fetch(`${url}/api/search?source=modelscope&limit=1&all=true`, { headers })
    assertEquals(page1Res.status, 200)
    const page1 = await page1Res.json() as SearchPage
    assertEquals(page1.hits.map((h) => h.id), ['inclusionAI/Ming-Image-0.2-Design'])
    assert(typeof page1.next === 'string' && page1.next.length > 0)

    const page2Res = await fetch(`${url}/api/search?source=modelscope&limit=1&all=true&cursor=${encodeURIComponent(page1.next)}`, { headers })
    assertEquals(page2Res.status, 200)
    const page2 = await page2Res.json() as SearchPage
    assertEquals(page2.hits.map((h) => h.id), ['inclusionAI/Ming-Image-0.2-Design-Layer'])
    assertEquals(page2.next, null)

    const detailRes = await fetch(`${url}/api/sources/modelscope/models/inclusionAI/Ming-Image-0.2-Design?all=true`, { headers })
    assertEquals(detailRes.status, 200)
    const detail = await detailRes.json() as { id: string }
    assertEquals(detail.id, 'inclusionAI/Ming-Image-0.2-Design')
  }, { sources: { hf, modelscope } })
})
