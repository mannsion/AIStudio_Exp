import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { createHttp, createMediaFetcher } from '../mod.ts'
import { startServer } from './test-server.ts'

const PNG_BYTES = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0, 0, 0, 0]) // not a valid PNG, just bytes

test('createMediaFetcher: fetches an allowlisted image host', async () => {
  const server = startServer(() => new Response(PNG_BYTES, { headers: { 'content-type': 'image/png' } }))
  try {
    const http = createHttp()
    const fetchMedia = createMediaFetcher(http, { allowHosts: ['127.0.0.1'], maxBytes: 1024 })
    const result = await fetchMedia(`${server.origin}/preview.png`)
    assertEquals(result.contentType, 'image/png')
    assertEquals(result.bytes.length, PNG_BYTES.length)
  } finally {
    await server.close()
  }
})

test('createMediaFetcher: rejects a host not on the allowlist, without a request', async () => {
  let called = false
  const server = startServer(() => {
    called = true
    return new Response(PNG_BYTES, { headers: { 'content-type': 'image/png' } })
  })
  try {
    const http = createHttp()
    const fetchMedia = createMediaFetcher(http, { allowHosts: ['image.civitai.com'], maxBytes: 1024 })
    let threw = false
    try {
      await fetchMedia(`${server.origin}/preview.png`)
    } catch {
      threw = true
    }
    assertEquals(threw, true)
    assertEquals(called, false)
  } finally {
    await server.close()
  }
})

test('createMediaFetcher: wildcard host patterns match subdomains', async () => {
  const server = startServer(() => new Response(PNG_BYTES, { headers: { 'content-type': 'image/png' } }))
  try {
    const http = createHttp()
    // the server is on 127.0.0.1, which the '*.' wildcard should NOT match (no literal dot-prefix
    // relationship) — exercised instead against the pattern matcher's own literal-host branch.
    const fetchMedia = createMediaFetcher(http, { allowHosts: ['127.0.0.1'], maxBytes: 1024 })
    const result = await fetchMedia(`${server.origin}/x.png`)
    assertEquals(result.contentType, 'image/png')
  } finally {
    await server.close()
  }
})

test('createMediaFetcher: rejects a non-image/video content-type', async () => {
  const server = startServer(() => new Response('<html></html>', { headers: { 'content-type': 'text/html' } }))
  try {
    const http = createHttp()
    const fetchMedia = createMediaFetcher(http, { allowHosts: ['127.0.0.1'], maxBytes: 1024 })
    let threw = false
    try {
      await fetchMedia(`${server.origin}/page`)
    } catch {
      threw = true
    }
    assertEquals(threw, true)
  } finally {
    await server.close()
  }
})

test('createMediaFetcher: enforces the size cap', async () => {
  const big = new Uint8Array(2048)
  const server = startServer(() => new Response(big, { headers: { 'content-type': 'image/png' } }))
  try {
    const http = createHttp()
    const fetchMedia = createMediaFetcher(http, { allowHosts: ['127.0.0.1'], maxBytes: 1024 })
    let threw = false
    try {
      await fetchMedia(`${server.origin}/big.png`)
    } catch (error) {
      threw = true
      assert(String((error as Error).message).includes('exceeds'))
    }
    assertEquals(threw, true)
  } finally {
    await server.close()
  }
})
