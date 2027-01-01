import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import type { ByteSource, Source, Sources } from '../../core/src/ports.ts'
import type { Job } from '../../core/src/types.ts'
import type { EnsureResponse, ViewSync } from '../src/contract.ts'
import { until, withServer } from './helpers.ts'

/**
 * `/api/ensure`: present (already has the link), linked (a file with the same sha256 exists
 * under another link), queued (a download is already pending for the same ref+link), the sha256
 * mismatch failure, and `dryRun` (nothing changes; reports linkable/missing instead).
 */

const REF = 'hf:stabilityai/sdxl-vae'
const LINK = { view: 'comfyui' as const, folder: 'vae', name: 'sdxl-vae.safetensors' }

async function postEnsure(url: string, headers: Record<string, string>, body: unknown) {
  const res = await fetch(`${url}/api/ensure`, { method: 'POST', headers, body: JSON.stringify(body) })
  return { status: res.status, body: await res.json() }
}

test('ensure: queues a missing model, is present on a repeat call, and links a known sha256 under a new placement', async () => {
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }

    const first = await postEnsure(url, headers, { models: [{ ref: REF, link: LINK }] })
    assertEquals(first.status, 200)
    const firstItem = (first.body as EnsureResponse).items[0]
    assertEquals(firstItem.state, 'queued')
    assert(firstItem.jobId)

    const done = await until(async () => {
      const job = await (await fetch(`${url}/api/jobs/${firstItem.jobId}`, { headers })).json() as Job
      if (job.state === 'failed') throw new Error(job.error)
      return job.state === 'done' ? job : null
    })
    const modelId = done.modelIds[0]

    const again = await postEnsure(url, headers, { models: [{ ref: REF, link: LINK }] })
    assertEquals((again.body as EnsureResponse).items[0], { ref: REF, link: LINK, state: 'present', modelId })

    const sha = (await (await fetch(`${url}/api/models/${modelId}`, { headers })).json() as { record: { files: { sha256: string | null }[] } }).record.files[0].sha256!
    const otherLink = { view: 'comfyui' as const, folder: 'vae', name: 'sdxl-vae-again.safetensors' }
    // a ref is still required outside dryRun (only dryRun+sha256 can omit it); it goes unused here
    // since the sha256 match (state 'linked') is found before a download would ever be needed
    const linked = await postEnsure(url, headers, { models: [{ ref: REF, link: otherLink, sha256: sha }] })
    assertEquals((linked.body as EnsureResponse).items[0], { ref: REF, link: otherLink, state: 'linked', modelId })

    const view = await (await fetch(`${url}/api/models/${modelId}`, { headers })).json() as { record: { links: unknown[] } }
    assertEquals(view.record.links.length, 2, 'the new placement was added to the same record')
  })
})

test('ensure: an item sha256 that does not match the installed file fails the job', async () => {
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }
    const result = await postEnsure(url, headers, { models: [{ ref: REF, link: LINK, sha256: 'f'.repeat(64) }] })
    const jobId = (result.body as EnsureResponse).items[0].jobId!

    const failed = await until(async () => {
      const job = await (await fetch(`${url}/api/jobs/${jobId}`, { headers })).json() as Job
      return job.state === 'failed' || job.state === 'done' ? job : null
    })
    assertEquals(failed.state, 'failed')
    assert(failed.error?.includes('f'.repeat(64)), failed.error)
  })
})

/** A source whose `resolve` never settles, so a submitted download job stays 'running' (not 'done') for the test's duration. */
function stuckSource(): Source {
  return {
    id: 'hf',
    search: () => Promise.resolve({ hits: [], next: null }),
    detail: () => Promise.reject(new Error('not used')),
    resolve: () => new Promise(() => {}),
    bytes: (): ByteSource => {
      throw new Error('not reached')
    },
  }
}

test('ensure: a second call for the same ref+link reports the already-pending job instead of queuing another', async () => {
  const sources: Sources = { hf: stuckSource() }
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }
    const first = await postEnsure(url, headers, { models: [{ ref: REF, link: LINK }] })
    const firstJobId = (first.body as EnsureResponse).items[0].jobId
    assert(firstJobId)

    const second = await postEnsure(url, headers, { models: [{ ref: REF, link: LINK }] })
    assertEquals((second.body as EnsureResponse).items[0].state, 'queued')
    assertEquals((second.body as EnsureResponse).items[0].jobId, firstJobId, 'the same pending job is reported, not a second one')

    const jobs = await (await fetch(`${url}/api/jobs`, { headers })).json() as Job[]
    assertEquals(jobs.filter((j) => j.type === 'download').length, 1)
  }, { sources })
})

test('ensure: dryRun changes nothing and reports linkable/missing; a conversion output (no ref) is checked by sha256 alone', async () => {
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }

    const missing = await postEnsure(url, headers, { models: [{ ref: REF, link: LINK }], dryRun: true })
    assertEquals((missing.body as EnsureResponse).items[0].state, 'missing')
    const jobsAfter = await (await fetch(`${url}/api/jobs`, { headers })).json() as Job[]
    assertEquals(jobsAfter.length, 0, 'dryRun never submits a job')

    // a ref-less item (e.g. a locally converted file) checked purely by sha256: 'missing' until
    // something with that hash exists, and refused outside dryRun
    const noRef = { link: { view: 'comfyui' as const, folder: 'other', name: 'converted.safetensors' }, sha256: 'a'.repeat(64) }
    const dryNoRef = await postEnsure(url, headers, { models: [noRef], dryRun: true })
    assertEquals((dryNoRef.body as EnsureResponse).items[0].state, 'missing')
    const refused = await postEnsure(url, headers, { models: [noRef] })
    assertEquals(refused.status, 400, 'a ref is required outside dryRun')

    const job = await (await fetch(`${url}/api/downloads`, { method: 'POST', headers, body: JSON.stringify({ ref: REF, link: LINK }) })).json() as Job
    const done = await until(async () => {
      const current = await (await fetch(`${url}/api/jobs/${job.id}`, { headers })).json() as Job
      return current.state === 'done' ? current : null
    })
    const modelId = done.modelIds[0]
    const sha = (await (await fetch(`${url}/api/models/${modelId}`, { headers })).json() as { record: { files: { sha256: string | null }[] } }).record.files[0].sha256!

    const presentDry = await postEnsure(url, headers, { models: [{ ref: REF, link: LINK, sha256: sha }], dryRun: true })
    assertEquals((presentDry.body as EnsureResponse).items[0].state, 'present')

    const otherLink = { view: 'comfyui' as const, folder: 'vae', name: 'elsewhere.safetensors' }
    const linkableDry = await postEnsure(url, headers, { models: [{ link: otherLink, sha256: sha }], dryRun: true })
    assertEquals((linkableDry.body as EnsureResponse).items[0], { link: otherLink, state: 'linkable', modelId })

    const stillJustOne = await (await fetch(`${url}/api/models/${modelId}`, { headers })).json() as { record: { links: unknown[] } }
    assertEquals(stillJustOne.record.links.length, 1, 'dryRun never actually adds the link')
  })
})

test('ensure: a bad link is refused with 400 before anything is touched', async () => {
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }
    const result = await postEnsure(url, headers, { models: [{ ref: REF, link: { view: 'comfyui', folder: '../escape', name: 'x.safetensors' } }] })
    assertEquals(result.status, 400)
  })
})

test('PUT /api/views/:view switches the link mode and resyncs; an unknown mode or view is refused', async () => {
  await withServer(async ({ url, token }) => {
    const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }

    const bad = await fetch(`${url}/api/views/comfyui`, { method: 'PUT', headers, body: JSON.stringify({ mode: 'copy' }) })
    assertEquals(bad.status, 400)
    await bad.body?.cancel()

    const badView = await fetch(`${url}/api/views/nope`, { method: 'PUT', headers, body: JSON.stringify({ mode: 'symlink' }) })
    assertEquals(badView.status, 404)
    await badView.body?.cancel()

    const ok = await fetch(`${url}/api/views/comfyui`, { method: 'PUT', headers, body: JSON.stringify({ mode: 'symlink' }) })
    assertEquals(ok.status, 200)
    const results = await ok.json() as ViewSync[]
    assert(results.some((r) => r.view === 'comfyui'))

    const status = await (await fetch(`${url}/api/views`, { headers })).json() as { view: string; mode: string }[]
    assertEquals(status.find((v) => v.view === 'comfyui')?.mode, 'symlink')
  })
})
