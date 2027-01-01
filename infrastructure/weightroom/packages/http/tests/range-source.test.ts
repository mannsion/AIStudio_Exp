import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { createHttp, rangedByteSource } from '../mod.ts'
import { startServer } from './test-server.ts'

test('rangedByteSource: sends a Range header and returns the response', async () => {
  let seenRange: string | null = null
  const server = startServer((req) => {
    seenRange = req.headers.get('range')
    return new Response('hello', { status: 206, headers: { 'content-range': 'bytes 0-4/5' } })
  })
  try {
    const http = createHttp()
    const source = rangedByteSource(http, {
      name: 'file.bin',
      size: 5,
      sha256: null,
      url: () => `${server.origin}/file.bin`,
    })
    const response = await source.get({ start: 0, end: 4 }, new AbortController().signal)
    assertEquals(response.status, 206)
    assertEquals(seenRange, 'bytes=0-4')
  } finally {
    await server.close()
  }
})

test('rangedByteSource: a whole-body get(null) omits the Range header', async () => {
  let seenRange: string | null | undefined
  const server = startServer((req) => {
    seenRange = req.headers.get('range')
    return new Response('hello')
  })
  try {
    const http = createHttp()
    const source = rangedByteSource(http, { name: 'file.bin', size: null, sha256: null, url: () => `${server.origin}/file.bin` })
    await source.get(null, new AbortController().signal)
    assertEquals(seenRange, null)
  } finally {
    await server.close()
  }
})

test('rangedByteSource: an expired signed link (401/403 after a cross-origin redirect) is re-resolved once', async () => {
  let storageCalls = 0
  const storage = startServer((req) => {
    storageCalls++
    const url = new URL(req.url)
    // the first signed link is "expired"; the second (fresh) link succeeds
    if (url.pathname === '/signed-expired') return new Response('expired', { status: 403 })
    return new Response('fresh bytes', { status: 200 })
  })
  const api = startServer(() => new Response(null, { status: 302, headers: { location: `${storage.origin}/signed-expired` } }))
  try {
    const http = createHttp()
    let urlCalls = 0
    const source = rangedByteSource(http, {
      name: 'file.bin',
      size: null,
      sha256: null,
      url: () => {
        urlCalls++
        // first resolution redirects to the expired link; the second goes straight to the fresh one
        return urlCalls === 1 ? `${api.origin}/resolve` : `${storage.origin}/signed-fresh`
      },
    })
    const response = await source.get(null, new AbortController().signal)
    assertEquals(response.status, 200)
    assertEquals(await response.text(), 'fresh bytes')
    assertEquals(urlCalls, 2)
    assertEquals(storageCalls, 2)
  } finally {
    await api.close()
    await storage.close()
  }
})

test('rangedByteSource: a 403 with no redirect (real denial) is not retried and throws', async () => {
  let calls = 0
  const server = startServer(() => {
    calls++
    return new Response('denied', { status: 403 })
  })
  try {
    const http = createHttp()
    const source = rangedByteSource(http, { name: 'file.bin', size: null, sha256: null, url: () => `${server.origin}/denied` })
    let threw = false
    try {
      await source.get(null, new AbortController().signal)
    } catch {
      threw = true
    }
    assertEquals(threw, true)
    assertEquals(calls, 1)
  } finally {
    await server.close()
  }
})
