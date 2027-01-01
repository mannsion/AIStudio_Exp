import { test } from 'bun:test'
import { browserPolicy, parseBrowserPolicy } from '../server/configuration.ts'
import { createHandler } from '../server/handler.ts'
import type { BrowserPool } from '../server/pool.ts'

function assert(value: unknown): asserts value { if (!value) throw new Error('Assertion failed') }

test('browser policy requires complete positive limits and coherent result bounds', () => {
  const modified = structuredClone(browserPolicy)
  modified.pool.maxSessions = 2
  modified.page.readDefaultChars = 20
  assert(parseBrowserPolicy(modified).pool.maxSessions === 2)
  for (const invalid of [
    { ...modified, request: { ...modified.request, bodyBytes: 0 } },
    { ...modified, page: { ...modified.page, readDefaultChars: modified.page.readMaxChars + 1 } },
    { ...modified, pool: { ...modified.pool, unknown: 1 } },
  ]) {
    let rejected = false
    try { parseBrowserPolicy(invalid) } catch { rejected = true }
    assert(rejected)
  }
})

test('browser authenticated requests enforce configured body and field limits before opening a session', async () => {
  const handler = createHandler({ token: 'fixture', pool: {} as BrowserPool })
  const request = (body: string, id = 'test') => handler(new Request(`http://fixture/sessions/${id}/open`, {
    method: 'POST', headers: { authorization: 'Bearer fixture' }, body,
  }))
  const oversized = await request('x'.repeat(browserPolicy.request.bodyBytes + 1))
  assert(oversized.status === 413)
  assert((await request(JSON.stringify({ url: 'x'.repeat(browserPolicy.request.urlChars + 1) }))).status === 400)
  assert((await request('{}', 'x'.repeat(browserPolicy.request.sessionIdChars + 1))).status === 400)
})
