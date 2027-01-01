import { test } from 'bun:test'
import { BUILD_HEADER, STALE_HEADER } from '../../src/lib/build.ts'
import { staleCallResponse, withoutStorage } from '../../src/server/build.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('a server function call from another build is refused with the server build, one from this build runs', async () => {
  const call = (build?: string) => new Request('http://localhost/_serverFn/id', { method: 'POST', headers: build ? { [BUILD_HEADER]: build } : {} })
  assert(staleCallResponse(call('this'), 'this') === null)
  for (const request of [call('earlier'), call()]) {
    const refused = staleCallResponse(request, 'this')!
    assert(refused.status === 409 && refused.headers.get(STALE_HEADER) === 'this' && refused.headers.get('cache-control') === 'no-store')
    assert((await refused.text()).includes('Reload the page'))
  }
})

test('pages are never stored by the browser; other responses keep their headers', async () => {
  const page = withoutStorage(new Response('<html></html>', { headers: { 'content-type': 'text/html; charset=utf-8' } }))
  assert(page.headers.get('cache-control') === 'no-store')
  const json = withoutStorage(new Response('{}', { headers: { 'content-type': 'application/json', 'cache-control': 'max-age=60' } }))
  assert(json.headers.get('cache-control') === 'max-age=60')
  // a fetched response's headers are immutable: the page is copied with the header
  const server = Bun.serve({ port: 0, hostname: '127.0.0.1', idleTimeout: 0, fetch: () => new Response('<html>page</html>', { headers: { 'content-type': 'text/html' } }) })
  try {
    const fetched = await fetch(`http://127.0.0.1:${server.port!}/`)
    const stored = withoutStorage(fetched)
    assert(stored.headers.get('cache-control') === 'no-store' && await stored.text() === '<html>page</html>')
  } finally { await server.stop(true) }
})
