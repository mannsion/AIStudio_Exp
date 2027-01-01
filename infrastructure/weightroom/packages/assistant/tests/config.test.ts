import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { createAssistantClient } from '../mod.ts'
import { startServer } from './test-fixtures.ts'

test('createAssistantClient: a keyed provider gets the bearer key, a keyless one sends no authorization', async () => {
  const seen: (string | null)[] = []
  const server = startServer((req) => {
    seen.push(req.headers.get('authorization'))
    return Response.json({ choices: [{ message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }] })
  })
  try {
    await createAssistantClient({ baseUrl: `${server.origin}/v1`, model: 'm', apiKey: 'sk-test' }).chat([{ role: 'user', content: 'hi' }], [])
    await createAssistantClient({ baseUrl: `${server.origin}/v1`, model: 'm', apiKey: '' }).chat([{ role: 'user', content: 'hi' }], [])
    assertEquals(seen, ['Bearer sk-test', null])
  } finally {
    await server.close()
  }
})
