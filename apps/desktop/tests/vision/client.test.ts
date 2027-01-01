import { test } from 'bun:test'
import { assert } from '../support/assert.ts'
import { createVisionClient } from '../../src/server/vision/client.ts'

test('analyze asks for the named analyzers only', async () => {
  const urls: string[] = []
  const client = createVisionClient(async () => 'http://vision', async (input) => {
    urls.push(String(input))
    return new Response('{}', { status: 200 })
  })
  const bytes = new Uint8Array(1)
  await client.analyze(bytes, 'image/png')
  await client.analyze(bytes, 'image/png', { analyzers: ['face-id', 'a b'] })
  await client.analyze(bytes, 'image/png', { analyzers: [] })
  assert(urls[0] === 'http://vision/analyze' && urls[2] === 'http://vision/analyze', urls.join(' '))
  assert(urls[1] === 'http://vision/analyze?analyzers=face-id,a%20b', urls[1])
})
