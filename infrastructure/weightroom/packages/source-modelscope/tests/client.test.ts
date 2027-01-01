import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { createModelScopeSource } from '../mod.ts'

test('ModelScope source search, detail, resolve, vocabulary, and 206 range download', async () => {
  let seenSearchBody: Record<string, unknown> | null = null

  const server = Bun.serve({ port: 0, hostname: '127.0.0.1', fetch: async (request) => {
    const url = new URL(request.url)
    if (url.pathname === '/api/v1/dolphin/models' && request.method === 'PUT') {
      seenSearchBody = await request.json() as Record<string, unknown>
      const pageNumber = Number(seenSearchBody.PageNumber ?? 1)
      return Response.json({
        Code: 200,
        Data: {
          Model: {
            TotalCount: 2,
            Models: [{
              Path: 'inclusionAI',
              Name: pageNumber === 1 ? 'Ming-Image-0.2-Design' : 'Ming-Image-0.2-Design-Layer',
              Downloads: 100,
              Stars: 12,
              License: 'MIT',
              Revision: 'master',
              Libraries: ['diffusers'],
              Tags: ['text-to-image'],
              Tasks: [{ Name: 'text-to-image-synthesis' }],
            }],
          },
          FiledAgg: {
            libraries: [{ Value: 'diffusers', Count: 10 }],
            license: [{ Value: 'MIT', Count: 10 }],
          },
        },
      })
    }
    if (url.pathname === '/api/v1/models/inclusionAI/Ming-Image-0.2-Design') {
      return Response.json({
        Code: 200,
        Data: {
          Path: 'inclusionAI',
          Name: 'Ming-Image-0.2-Design',
          ReadMeContent: '# Hello ModelScope',
          Downloads: 100,
          Stars: 12,
          License: 'MIT',
          Revision: 'master',
          Libraries: ['diffusers'],
          Tags: ['text-to-image'],
          Tasks: [{ Name: 'text-to-image-synthesis' }],
        },
      })
    }
    if (url.pathname === '/api/v1/models/inclusionAI/Ming-Image-0.2-Design/repo/files') {
      return Response.json({
        Code: 200,
        Data: {
          Files: [
            { Path: 'weights.safetensors', Name: 'weights.safetensors', Size: 8, Sha256: '11'.repeat(32), Type: 'blob', Revision: 'deadbeef1234', CommittedDate: 1700000000 },
            { Path: 'dir', Name: 'dir', Type: 'tree' },
          ],
        },
      })
    }
    if (url.pathname === '/models/inclusionAI/Ming-Image-0.2-Design/resolve/deadbeef1234/weights.safetensors') {
      const range = request.headers.get('range')
      const bytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8])
      if (range === 'bytes=0-3') {
        return new Response(bytes.slice(0, 4), {
          status: 206,
          headers: { 'Content-Range': 'bytes 0-3/8', 'Content-Length': '4' },
        })
      }
      return new Response(bytes, { status: 200 })
    }
    return new Response('not found', { status: 404 })
  } })

  try {
    const baseUrl = `http://127.0.0.1:${server.port}`
    const source = createModelScopeSource({ baseUrl })

    const page = await source.search({ source: 'modelscope', q: 'ming', task: 'text-to-image-synthesis', library: 'diffusers', sort: 'DownloadsCount', limit: 1 })
    assertEquals(page.hits.length, 1)
    assertEquals(page.hits[0].id, 'inclusionAI/Ming-Image-0.2-Design')
    assertEquals(page.next, '2')
    const captured = seenSearchBody as { Name?: string; SortBy?: string; Criterion?: unknown[] } | null
    assertEquals(captured?.Name, 'ming')
    assertEquals(captured?.SortBy, 'DownloadsCount')
    assertEquals(captured?.Criterion, [
      { category: 'tasks', predicate: 'contains', values: ['text-to-image-synthesis'] },
      { category: 'libraries', predicate: 'contains', values: ['diffusers'] },
    ])

    const page2 = await source.search({ source: 'modelscope', q: 'ming', task: 'text-to-image-synthesis', library: 'diffusers', sort: 'DownloadsCount', limit: 1, cursor: page.next! })
    assertEquals(page2.hits[0].id, 'inclusionAI/Ming-Image-0.2-Design-Layer')
    assertEquals(page2.next, null)

    const vocab = await source.vocabulary!()
    assertEquals(vocab.source, 'modelscope')

    const detail = await source.detail('inclusionAI/Ming-Image-0.2-Design')
    assertEquals(detail.card, '# Hello ModelScope')
    assertEquals(detail.versions[0].files.length, 1)

    const resolved = await source.resolve({ source: 'modelscope', repo: 'inclusionAI/Ming-Image-0.2-Design' })
    assertEquals(resolved.selected, ['weights.safetensors'])

    const response = await source.bytes(resolved.files[0]).get({ start: 0, end: 3 }, new AbortController().signal)
    assertEquals(new Uint8Array(await response.arrayBuffer()), new Uint8Array([1, 2, 3, 4]))
  } finally {
    await server.stop(true)
  }
})
