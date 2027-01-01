import { test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createDiskControl, stackImages } from '../server/control/disk.ts'
import { ControlRequestError } from '../server/control/service.ts'
import { createHandler } from '../server/handler.ts'
import { createConfigStore } from '../server/config.ts'
import { createQueue } from '../server/queue.ts'
import { assert, assertEquals, rejects } from './test-helpers.ts'

/** A fake Docker Engine API on a unix socket: nothing real is listed or removed. */
type Image = { Id: string; RepoTags: string[] | null; Created: number; Size: number; SharedSize: number }
async function fakeDocker(state: { images: Image[]; containers: { Names: string[]; ImageID: string; State: string }[]; deletes: string[]; prunes: number; busyCache?: boolean }) {
  const dir = await mkdtemp(join(tmpdir(), 'aistudio-disk-'))
  const path = `${dir}/docker.sock`
  const server = Bun.serve({ unix: path, fetch: (request) => {
    const url = new URL(request.url)
    const route = url.pathname.replace('/v1.52', '')
    if (route === '/system/df' && url.searchParams.get('type') === 'image') return Response.json({ LayersSize: state.images.reduce((sum, image) => sum + image.Size - image.SharedSize, 0), Images: state.images })
    if (route === '/system/df' && url.searchParams.get('type') === 'volume') return Response.json({ Volumes: [
      { Name: 'aistudio_anatomy-data', Labels: { 'com.docker.compose.project': 'aistudio' }, UsageData: { Size: 500, RefCount: 1 } },
      { Name: 'aistudio_loose', Labels: null, UsageData: { Size: 7, RefCount: 0 } },
      { Name: 'other_data', Labels: { 'com.docker.compose.project': 'other' }, UsageData: { Size: 9, RefCount: 0 } }] })
    if (route === '/system/df' && url.searchParams.get('type') === 'build-cache') return Response.json({ BuildCache: [{ Size: 10, InUse: false, Shared: false }, { Size: 20, InUse: true, Shared: false }, { Size: 40, InUse: false, Shared: true }] })
    if (route === '/containers/json') return Response.json(state.containers)
    if (request.method === 'DELETE' && route.startsWith('/images/')) {
      const ref = decodeURIComponent(route.slice('/images/'.length))
      state.deletes.push(ref)
      const index = state.images.findIndex((image) => image.RepoTags?.includes(ref))
      if (index < 0) return Response.json({ message: 'No such image' }, { status: 404 })
      const image = state.images[index]!
      image.RepoTags = image.RepoTags!.filter((tag) => tag !== ref)
      if (image.RepoTags.length) return Response.json([{ Untagged: ref }])
      state.images.splice(index, 1)
      return Response.json([{ Untagged: ref }, { Deleted: image.Id }])
    }
    if (request.method === 'POST' && route === '/build/prune') { state.prunes++; return Response.json({ CachesDeleted: ['a', 'b'], SpaceReclaimed: 10 }) }
    return new Response('not found', { status: 404 })
  } })
  return { path, close: async () => { await server.stop(true); await rm(dir, { recursive: true, force: true }) } }
}
const image = (id: string, tags: string[] | null, size: number, shared = 0): Image => ({ Id: `sha256:${id.repeat(64).slice(0, 64)}`, RepoTags: tags, Created: 1700000000, Size: size, SharedSize: shared })

test('only AIStudio repositories are listed, with their containers and unique size', () => {
  const listed = stackImages([
    image('a', ['aistudio-anatomy:local', 'aistudio-anatomy:before-x'], 100, 30), image('b', ['weightroom:local'], 50), image('c', ['topo-base:1'], 5), image('d', ['ubuntu:24.04'], 70), image('e', null, 9), image('f', ['aistudio/other:1', 'my-aistudio-x:1'], 9),
  ], [{ Names: ['/aistudio-anatomy-1'], ImageID: image('a', null, 0).Id, State: 'exited' }])
  assertEquals(listed.map((entry) => entry.tags[0]), ['aistudio-anatomy:local', 'weightroom:local', 'topo-base:1'])
  assertEquals([listed[0]!.uniqueSize, listed[0]!.sharedSize], [70, 30])
  assert(listed[0]!.blocked?.includes('aistudio-anatomy-1'), 'a stopped container still blocks')
  assertEquals(listed[1]!.blocked, null)
  assert(listed[0]!.inUse && listed[1]!.inUse && !listed[2]!.inUse, ':local tags are in use, others only with a running container')
})

test('disk reads images, volumes and build cache; Docker down is a plain error', async () => {
  const state = { images: [image('a', ['aistudio-comfyui:local'], 100)], containers: [], deletes: [], prunes: 0 }
  const docker = await fakeDocker(state)
  try {
    const disk = await createDiskControl({ socket: docker.path, project: 'aistudio', busy: () => false }).disk()
    assertEquals(disk.error, null)
    assertEquals(disk.buildCache, { total: 70, reclaimable: 10, entries: 3 })
    assertEquals(disk.volumes, [{ name: 'aistudio_anatomy-data', size: 500, containers: 1 }, { name: 'aistudio_loose', size: 7, containers: 0 }])
  } finally { await docker.close() }
  const down = await createDiskControl({ socket: '/nonexistent/docker.sock', project: 'aistudio', busy: () => false }).disk()
  assert(down.error?.includes('could not be read') && down.images.length === 0)
})

test('removal re-checks each image, frees only a last tag, and refuses while busy', async () => {
  const state = { images: [image('a', ['aistudio-anatomy:local', 'aistudio-anatomy:old'], 100, 20), image('b', ['aistudio-conductor:old'], 40), image('c', ['aistudio-app:old'], 10), image('d', ['ubuntu:24.04'], 70)],
    containers: [{ Names: ['/aistudio-app-1'], ImageID: image('c', null, 0).Id, State: 'running' }], deletes: [] as string[], prunes: 0 }
  const docker = await fakeDocker(state)
  let busy = true
  const disk = createDiskControl({ socket: docker.path, project: 'aistudio', busy: () => busy })
  try {
    await rejects(() => disk.remove({ refs: ['aistudio-conductor:old'] }), 409)
    await rejects(() => disk.pruneBuildCache(), 409)
    busy = false
    await rejects(() => disk.remove({ refs: [] }), 400)
    await rejects(() => disk.remove({ refs: ['bad ref;'] }), 400)
    await rejects(() => disk.remove({ refs: Array.from({ length: 201 }, (_, index) => `aistudio-x:${index}`) }), 400)
    const result = await disk.remove({ refs: ['aistudio-anatomy:old', 'aistudio-conductor:old', 'aistudio-app:old', 'ubuntu:24.04', 'aistudio-ghost:1'] })
    assertEquals(result.results.map((entry) => entry.ok), [true, true, false, false, false])
    assertEquals(result.results[0]!.deleted, [])
    assertEquals(result.results[1]!.deleted, [state.images.length ? image('b', null, 0).Id : ''])
    assert(result.results[2]!.error?.includes('aistudio-app-1'))
    assertEquals(state.deletes, ['aistudio-anatomy:old', 'aistudio-conductor:old'], 'blocked and foreign images never reach Docker')
    assertEquals(result.freed, 40, 'the first tag frees nothing; the last tag frees the image')
    assertEquals(await disk.pruneBuildCache(), { freed: 10, entries: 2 })
    assertEquals(state.prunes, 1)
  } finally { await docker.close() }
  assert(new ControlRequestError('x') instanceof Error)
})

test('disk routes need the service token and map a refusal to its status', async () => {
  const docker = await fakeDocker({ images: [image('a', ['aistudio-app:old'], 10)], containers: [], deletes: [], prunes: 0 })
  try {
    const config = createConfigStore()
    const handler = createHandler({ token: 'fixture-only-conductor-token', config, queue: createQueue({ config }), disk: createDiskControl({ socket: docker.path, project: 'aistudio', busy: () => true }) })
    const headers = { authorization: 'Bearer fixture-only-conductor-token', 'content-type': 'application/json' }
    assertEquals((await handler(new Request('http://localhost/control/disk'))).status, 401)
    const listing = await handler(new Request('http://localhost/control/disk', { headers }))
    assertEquals([listing.status, (await listing.json()).images.length], [200, 1])
    const refused = await handler(new Request('http://localhost/control/disk/images/remove', { method: 'POST', headers, body: JSON.stringify({ refs: ['aistudio-app:old'] }) }))
    assertEquals(refused.status, 409)
    await refused.body?.cancel()
    const pruned = await handler(new Request('http://localhost/control/disk/build-cache/prune', { method: 'POST', headers, body: '{}' }))
    assertEquals(pruned.status, 409)
    await pruned.body?.cancel()
  } finally { await docker.close() }
})
