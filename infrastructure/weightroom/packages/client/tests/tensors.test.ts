import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { createClient } from '../src/client.ts'

test('tensors(id) and variants() call their routes', async () => {
  const seen: string[] = []
  const client = createClient({
    baseUrl: 'http://127.0.0.1:8793',
    fetch: (async (input: RequestInfo | URL) => {
      seen.push(String(input))
      return new Response(JSON.stringify(String(input).endsWith('/tensors') ? { files: [] } : { variants: [] }), { status: 200 })
    }) as typeof fetch,
  })
  assertEquals(await client.tensors('01J/x'), { files: [] })
  assertEquals(await client.variants(), { variants: [] })
  assertEquals(seen, ['http://127.0.0.1:8793/api/models/01J%2Fx/tensors', 'http://127.0.0.1:8793/api/variants'])
})
