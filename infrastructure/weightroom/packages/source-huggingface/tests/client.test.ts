import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { createHuggingFaceSource } from '../mod.ts'
import { startFakeHuggingFace } from './fake-server.ts'

const REPOS = {
  'nerijs/pixel-art-xl': { model: 'model-lora.json', tree: 'tree-lora.json', readme: 'readme-lora.md' },
  'Cloudflare/clef': { model: 'model-sharded.json', tree: 'tree-sharded.json', readme: 'readme-sharded.md' },
  'ggml-org/gemma-3-4b-it-GGUF': { model: 'model-gguf-mmproj.json', tree: 'tree-gguf-mmproj.json' },
}

test('search(): maps hits from a plain array response', async () => {
  const server = startFakeHuggingFace({ repos: REPOS })
  try {
    const source = createHuggingFaceSource({ baseUrl: server.baseUrl })
    const page = await source.search({ source: 'hf', q: 'pixel art' })
    assert(page.hits.length > 0)
    assertEquals(page.hits[0].source, 'hf')
  } finally {
    await server.close()
  }
})

test('search(): follows Link-header pagination and a stored cursor resumes it', async () => {
  const server = startFakeHuggingFace({ repos: REPOS, searchPageSize: 1 })
  try {
    const source = createHuggingFaceSource({ baseUrl: server.baseUrl })
    const first = await source.search({ source: 'hf' })
    assertEquals(first.hits.length, 1)
    assert(first.next) // more repos than the page size
    const second = await source.search({ source: 'hf', cursor: first.next! })
    assertEquals(second.hits.length, 1)
    assert(second.hits[0].id !== first.hits[0].id)
  } finally {
    await server.close()
  }
})

test('detail(): fetches the model and its card together', async () => {
  const server = startFakeHuggingFace({ repos: REPOS })
  try {
    const source = createHuggingFaceSource({ baseUrl: server.baseUrl })
    const detail = await source.detail('nerijs/pixel-art-xl')
    assertEquals(detail.id, 'nerijs/pixel-art-xl')
    assertEquals(detail.kind, 'lora')
    assert(detail.card?.includes('Pixel Art XL'))
  } finally {
    await server.close()
  }
})

test('detail(): a repo with no README still succeeds, with no card', async () => {
  const server = startFakeHuggingFace({ repos: { 'org/no-readme': { model: 'model-gguf.json', tree: 'tree-gguf.json' } } })
  try {
    const source = createHuggingFaceSource({ baseUrl: server.baseUrl })
    const detail = await source.detail('org/no-readme')
    assertEquals(detail.card, undefined)
  } finally {
    await server.close()
  }
})

test('resolve(): revision → commit, tree, and card all come together for a sharded repo', async () => {
  const server = startFakeHuggingFace({ repos: REPOS })
  try {
    const source = createHuggingFaceSource({ baseUrl: server.baseUrl })
    const resolution = await source.resolve({ source: 'hf', repo: 'Cloudflare/clef' })
    assertEquals(resolution.source.type, 'hf')
    if (resolution.source.type === 'hf') {
      assertEquals(resolution.source.repo, 'Cloudflare/clef')
      assertEquals(resolution.source.paths.includes('model.safetensors.index.json'), true)
      assertEquals(resolution.source.paths.includes('joint_head.safetensors'), false)
    }
    assertEquals(resolution.kind, 'llm')
  } finally {
    await server.close()
  }
})

test('resolve(): tree pagination via Link header is followed to completion', async () => {
  const server = startFakeHuggingFace({ repos: REPOS, treePageSize: 3 })
  try {
    const source = createHuggingFaceSource({ baseUrl: server.baseUrl })
    const resolution = await source.resolve({ source: 'hf', repo: 'Cloudflare/clef' })
    // the full sharded tree fixture has 25 entries — all of them must have arrived despite paging
    assertEquals(resolution.files.length, 25)
  } finally {
    await server.close()
  }
})

test('resolve(): an explicit path overrides the default selection', async () => {
  const server = startFakeHuggingFace({ repos: REPOS })
  try {
    const source = createHuggingFaceSource({ baseUrl: server.baseUrl })
    const resolution = await source.resolve({ source: 'hf', repo: 'nerijs/pixel-art-xl', path: 'pixel-art-xl.safetensors' })
    assertEquals(resolution.selected, ['pixel-art-xl.safetensors'])
  } finally {
    await server.close()
  }
})

test('token: sent to the huggingface.co origin (API calls and the README), dropped on the cdn redirect', async () => {
  let sawTokenOnCdn = false
  let sawTokenOnReadme = false
  const server = startFakeHuggingFace({
    requireToken: 'hf-secret',
    repos: REPOS,
    redirectDownloadsToCdn: true,
    onRequest(req) {
      const url = new URL(req.url)
      if (url.hostname === '127.0.0.1' && req.headers.has('authorization')) {
        if (url.port === new URL(server.cdnOrigin).port) sawTokenOnCdn = true
        if (url.pathname.endsWith('/README.md')) sawTokenOnReadme = true
      }
    },
  })
  try {
    const source = createHuggingFaceSource({ baseUrl: server.baseUrl, token: 'hf-secret' })
    // resolve() itself needed the token for /api/models/* and the README fetch to succeed at all
    const resolution = await source.resolve({ source: 'hf', repo: 'nerijs/pixel-art-xl' })
    assertEquals(resolution.selected, ['pixel-art-xl.safetensors'])
    assertEquals(sawTokenOnReadme, true) // README.md is same-origin — the token legitimately applies
    const file = resolution.files.find((f) => f.path === 'pixel-art-xl.safetensors')!
    const response = await source.bytes(file).get(null, new AbortController().signal)
    assertEquals(response.status, 200)
    assertEquals(await response.text(), 'cdn-bytes:nerijs/pixel-art-xl/8bf4a4d9ea283e00a51fafda8e0539f8248ea037/pixel-art-xl.safetensors')
    assertEquals(sawTokenOnCdn, false) // dropped on the redirect to the separate cdn-lfs-style origin
  } finally {
    await server.close()
  }
})

test('without a token, /api/* calls are rejected (requireToken enforced)', async () => {
  const server = startFakeHuggingFace({ requireToken: 'hf-secret', repos: REPOS })
  try {
    const source = createHuggingFaceSource({ baseUrl: server.baseUrl }) // no token
    let threw = false
    try {
      await source.detail('nerijs/pixel-art-xl')
    } catch {
      threw = true
    }
    assertEquals(threw, true)
  } finally {
    await server.close()
  }
})

test('gated repo: a 401/403 straight from huggingface.co gets a clear message', async () => {
  const server = startFakeHuggingFace({
    repos: REPOS,
    downloadStatus: { 'nerijs/pixel-art-xl/pixel-art-xl.safetensors': 403 },
  })
  try {
    const source = createHuggingFaceSource({ baseUrl: server.baseUrl })
    const resolution = await source.resolve({ source: 'hf', repo: 'nerijs/pixel-art-xl' })
    const file = resolution.files.find((f) => f.path === 'pixel-art-xl.safetensors')!
    let message = ''
    try {
      await source.bytes(file).get(null, new AbortController().signal)
    } catch (error) {
      message = String((error as Error).message)
    }
    assert(message.toLowerCase().includes('gated'))
  } finally {
    await server.close()
  }
})

test('bytes(): a Range header is sent and the response status/body pass through', async () => {
  const server = startFakeHuggingFace({ repos: REPOS })
  try {
    const source = createHuggingFaceSource({ baseUrl: server.baseUrl })
    const resolution = await source.resolve({ source: 'hf', repo: 'nerijs/pixel-art-xl' })
    const file = resolution.files.find((f) => f.path === 'pixel-art-xl.safetensors')!
    const response = await source.bytes(file).get({ start: 0, end: 4 }, new AbortController().signal)
    assertEquals(response.status, 206)
  } finally {
    await server.close()
  }
})
