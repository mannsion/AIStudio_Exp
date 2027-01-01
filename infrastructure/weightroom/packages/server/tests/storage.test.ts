import { lstat, mkdir, stat, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import type { Job } from '../../core/src/types.ts'
import type { EnsureResponse, ModelPage, RemovalPlan, StorageReport } from '../src/contract.ts'
import { until, withServer, type ServerCtx } from './helpers.ts'

/** `/api/storage`, `/plan` and `/remove` end to end on a temporary home: a model is installed through the fake source, then measured, planned and removed. */

const LINK = { view: 'comfyui' as const, folder: 'vae', name: 'sdxl-vae.safetensors' }

function api({ url, token }: ServerCtx) {
  const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }
  return {
    get: async <T>(path: string) => await (await fetch(`${url}${path}`, { headers })).json() as T,
    send: async (method: string, path: string, body?: unknown) => {
      const res = await fetch(`${url}${path}`, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) })
      return { status: res.status, body: await res.json() as Record<string, unknown> }
    },
    job: async (id: string) => await until(async () => {
      const job = await (await fetch(`${url}/api/jobs/${id}`, { headers })).json() as Job
      return job.state === 'done' || job.state === 'failed' ? job : null
    }),
  }
}

async function installVae(ctx: ServerCtx) {
  const { send, job } = api(ctx)
  const ensured = (await send('POST', '/api/ensure', { models: [{ ref: 'hf:stabilityai/sdxl-vae', link: LINK }] })).body as unknown as EnsureResponse
  const done = await job(ensured.items[0].jobId!)
  assertEquals(done.state, 'done', done.error)
  return done.modelIds[0]
}

async function write(home: string, rel: string, size: number) {
  await mkdir(join(home, rel, '..'), { recursive: true })
  await writeFile(join(home, rel), new Uint8Array(size).fill(3))
}

test('storage: the report measures a model once (store file and view link), then the model is removed with its link and index row', async () => {
  await withServer(async (ctx) => {
    const { get, send, job } = api(ctx)
    const id = await installVae(ctx)
    assertEquals((await get<StorageReport>('/api/storage?refresh=1')).records[0].lastAskedAt, null, 'nothing asked for it yet: the first ensure only queued the download')
    await send('POST', '/api/ensure', { models: [{ ref: 'hf:stabilityai/sdxl-vae', link: LINK }] })
    const report = await get<StorageReport>('/api/storage?refresh=1')
    const item = report.records.find((record) => record.id === id)!
    assert(item.bytes > 0 && item.bytes < 1_000_000)
    assertEquals([item.kind, item.family, item.source], ['vae', 'sdxl', 'hf'])
    assertEquals(item.links, [LINK])
    assert(item.lastAskedAt, 'ensure answered with the record: stamped')
    assertEquals(report.totals.home, report.totals.models + report.totals.metadata + report.totals.leftovers)
    assertEquals(report.byKind[0].id, 'vae')
    assertEquals(report.hidden, { count: 0, bytes: 0 })
    const viewFile = join(ctx.home, 'views/comfyui/vae/sdxl-vae.safetensors')
    assertEquals(((await lstat(viewFile)).nlink ?? 0) >= 2, true, 'a hard-linked view')

    const plan = (await send('POST', '/api/storage/plan', { ids: [id] })).body as unknown as RemovalPlan
    assertEquals(plan.frees, item.bytes + item.extraBytes)
    assertEquals(plan.items[0].keeps, 0)

    const started = await send('POST', '/api/storage/remove', { ids: [id] })
    assertEquals(started.status, 201)
    const removed = await job(started.body.id as string)
    assertEquals(removed.state, 'done', removed.error)
    assertEquals(removed.type, 'remove')
    assertEquals(removed.modelIds, [id])
    assertEquals(removed.progress.filesDone, 1)
    assertEquals(removed.progress.bytesDone, plan.frees)
    assertEquals(started.body.title, 'Remove 1 model')

    assertEquals((await get<ModelPage>('/api/models')).total, 0)
    for (const gone of [`store/${id}`, `records/${id}.json`, 'views/comfyui/vae/sdxl-vae.safetensors']) await lstat(join(ctx.home, gone)).then(() => assert(false, gone), () => {})
    const after = await get<StorageReport>('/api/storage')
    assertEquals(after.records.length, 0, 'a removal drops the cached measurement')
  })
})

test('storage: a model the host pins is refused with 409 unless forced', async () => {
  await withServer(async (ctx) => {
    const { get, send, job } = api(ctx)
    const id = await installVae(ctx)
    const sha = (await get<{ record: { files: { sha256: string }[] } }>(`/api/models/${id}`)).record.files[0].sha256
    assertEquals((await send('PUT', '/api/configure', { by: 'AIStudio', uses: [{ by: 'AIStudio · image stage', pinned: true, sha256: sha }] })).status, 200)
    assertEquals((await send('PUT', '/api/configure', { uses: [{ by: '', pinned: true, sha256: sha }] })).status, 400)

    const report = await get<StorageReport>('/api/storage?refresh=1')
    assertEquals(report.records[0].uses, [{ by: 'AIStudio · image stage', pinned: true }])
    const refused = await send('POST', '/api/storage/remove', { ids: [id] })
    assertEquals(refused.status, 409)
    assert(String((refused.body.error as { message: string }).message).includes('sdxl-vae'))
    assertEquals((await get<ModelPage>('/api/models')).total, 1)

    const forced = await send('POST', '/api/storage/remove', { ids: [id], force: true })
    assertEquals(forced.status, 201)
    assertEquals((await job(forced.body.id as string)).state, 'done')
    assertEquals((await get<ModelPage>('/api/models')).total, 0)
  })
})

test('storage: leftovers are listed and removed; only listed, removable paths, never an escape', async () => {
  await withServer(async (ctx) => {
    const { get, send, job } = api(ctx)
    await write(ctx.home, 'inbox/forge/lora.safetensors', 300_000)
    await write(ctx.home, 'store/01ORPHAN0000000000000000/x.bin', 200_000)
    await write(ctx.home, 'cache/thumbs/abc', 100_000)
    await write(ctx.home, 'transfers/xyz.partial', 400_000)
    await writeFile(join(ctx.home, 'transfers/xyz.state.json'), JSON.stringify({ dest: join(ctx.home, 'store/01GONE/x.bin'), size: 800_000, rangeSize: 200_000, ranges: [true, true, false, false] }), 'utf8')
    // a transfer id with dots in it (`<record>.<file name>`), as real downloads name theirs
    await write(ctx.home, 'transfers/01DOT.model.v1.safetensors.partial', 100_000)
    await writeFile(join(ctx.home, 'transfers/01DOT.model.v1.safetensors.state.json'), JSON.stringify({ dest: join(ctx.home, 'store/01DOT/model.v1.safetensors'), size: 200_000, rangeSize: 100_000, ranges: [true, false] }), 'utf8')
    const report = await get<StorageReport>('/api/storage?refresh=1')
    const by = new Map(report.leftovers.map((item) => [item.path, item]))
    assertEquals(by.get('inbox/forge/lora.safetensors')!.kind, 'inbox')
    assertEquals(by.get('store/01ORPHAN0000000000000000')!.kind, 'orphan')
    assertEquals(by.get('cache/thumbs')!.kind, 'cache')
    assertEquals(by.get('cache/sources.sqlite')!.removable, false)
    assertEquals(by.get('transfers/xyz.partial')!.kind, 'transfer')
    assert(by.get('transfers/xyz.partial')!.note.startsWith('Partial download, 400 KB of 800 KB'), by.get('transfers/xyz.partial')!.note)

    for (const path of ['../outside', '/etc/passwd', 'records', 'state/api.token', 'cache/sources.sqlite', 'store/01ORPHAN0000000000000000/x.bin']) {
      const refused = await send('POST', '/api/storage/remove', { leftovers: [path] })
      assertEquals(refused.status, 400, path)
    }
    assertEquals((await send('POST', '/api/storage/remove', {})).status, 400)
    await stat(join(ctx.home, 'state/api.token')) // still there

    const paths = ['inbox/forge/lora.safetensors', 'store/01ORPHAN0000000000000000', 'cache/thumbs', 'transfers/xyz.partial', 'transfers/01DOT.model.v1.safetensors.partial']
    const plan = (await send('POST', '/api/storage/plan', { leftovers: paths })).body as unknown as RemovalPlan
    assertEquals(plan.leftovers.length, 5)
    const started = await send('POST', '/api/storage/remove', { leftovers: paths })
    assertEquals(started.body.title, 'Remove 5 leftovers')
    const done = await job(started.body.id as string)
    assertEquals(done.state, 'done', done.error)
    assertEquals(done.progress.filesDone, 5)
    assertEquals(done.progress.bytesDone, plan.frees)
    for (const gone of ['inbox/forge/lora.safetensors', 'store/01ORPHAN0000000000000000', 'transfers/xyz.partial', 'transfers/xyz.state.json', 'transfers/01DOT.model.v1.safetensors.partial', 'transfers/01DOT.model.v1.safetensors.state.json', 'cache/thumbs/abc']) {
      await lstat(join(ctx.home, gone)).then(() => assert(false, gone), () => {})
    }
    assertEquals((await get<StorageReport>('/api/storage')).leftovers.some((item) => item.removable), false)
  })
})
