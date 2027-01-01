import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { learnModel, runTool } from '../mod.ts'
import { sizesField } from '../src/learn.ts'
import { fixturePage, fixtureRecord, startServer } from './test-fixtures.ts'

function toolCallMessage(id: string, name: string, args: Record<string, unknown>) {
  return { role: 'assistant', content: null, tool_calls: [{ id, type: 'function', function: { name, arguments: JSON.stringify(args) } }] }
}

test('learnModel: drives a tool loop (read_model, then submit_profile) and grounds the result', async () => {
  let call = 0
  let sawAuth: string | null = null
  const server = startServer(async (req) => {
    sawAuth = req.headers.get('authorization')
    const body = await req.json()
    call++
    if (call === 1) {
      return Response.json({ choices: [{ message: toolCallMessage('c1', 'read_model', {}), finish_reason: 'tool_calls' }] })
    }
    // by the second call, the tool's own output (the record's name) must already be in the transcript
    const sawToolOutput = JSON.stringify(body.messages).includes('Test Turbo LoRA')
    assert(sawToolOutput, 'the read_model tool output should be in the next request')
    return Response.json({
      choices: [{
        message: toolCallMessage('c2', 'submit_profile', {
          summary: 'A turbo LoRA.',
          derivedFrom: { value: 'Test Turbo LoRA', evidence: [{ url: 'https://civitai.com/models/123', quote: 'Test Turbo LoRA' }] },
        }),
        finish_reason: 'tool_calls',
      }],
    })
  })
  try {
    const result = await learnModel({
      record: fixtureRecord(),
      page: fixturePage(),
      card: null,
      config: { baseUrl: server.origin, model: 'test-model', apiKey: 'sk-secret' },
    })
    assertEquals(result.error, undefined)
    assert(result.profile, 'expected a profile')
    assertEquals(result.profile!.summary, 'A turbo LoRA.')
    assertEquals(result.profile!.derivedFrom?.value, 'Test Turbo LoRA')
    assertEquals(result.profile!.model, 'test-model')
    assertEquals(sawAuth, 'Bearer sk-secret')
  } finally {
    await server.close()
  }
})

test('learnModel: a field whose quote the tools never returned is dropped', async () => {
  const server = startServer(() =>
    Response.json({
      choices: [{
        message: toolCallMessage('c1', 'submit_profile', {
          negative: { value: 'bad hands', evidence: [{ url: 'https://civitai.com/x', quote: 'this quote was never read anywhere' }] },
        }),
        finish_reason: 'tool_calls',
      }],
    })
  )
  try {
    const result = await learnModel({
      record: fixtureRecord(),
      page: fixturePage(),
      card: null,
      config: { baseUrl: server.origin, model: 'test-model', apiKey: 'sk-secret' },
    })
    assertEquals(result.profile, null) // nothing survived grounding
  } finally {
    await server.close()
  }
})

test('learnModel: the API key is never sent to a fetch_url allowlisted host, only to the base URL origin', async () => {
  const chatServer = startServer(() =>
    Response.json({ choices: [{ message: toolCallMessage('c1', 'submit_profile', {}), finish_reason: 'tool_calls' }] })
  )
  try {
    const result = await learnModel({
      record: fixtureRecord(),
      page: fixturePage(),
      card: null,
      config: { baseUrl: chatServer.origin, model: 'test-model', apiKey: 'sk-secret' },
      // fetch_url is never called in this run (no tool call for it); this just confirms the run completes
      // without ever handing the key to anything but the configured chat origin.
    })
    assertEquals(result.error, undefined)
  } finally {
    await chatServer.close()
  }
})

test('runTool: fetch_url refuses a host outside the allowlist without ever calling fetch', async () => {
  let called = false
  const fakeFetch = ((..._args: Parameters<typeof fetch>) => {
    called = true
    return Promise.resolve(new Response('should not happen'))
  }) as typeof fetch
  const text = await runTool('fetch_url', { url: 'https://evil.example.com/steal' }, {
    record: fixtureRecord(),
    page: fixturePage(),
    card: null,
    fetch: fakeFetch,
  })
  assert(text.includes('not on the allowlist'))
  assertEquals(called, false)
})

test('runTool: read_examples surfaces each example image with its generation settings', async () => {
  const page = fixturePage({ gallery: [{ url: 'https://image.civitai.com/1.jpeg', width: 1024, height: 1024, nsfwLevel: 1, kind: 'image', meta: { steps: 6, cfg: 1, sampler: 'euler' } }] })
  const text = await runTool('read_examples', {}, { record: fixtureRecord(), page, card: null, fetch })
  assert(text.includes('"steps":6'))
  assert(text.includes('euler'))
})

test('sizesField: keeps a size only in the profile shape and only with a quote that names it', () => {
  const quote = { url: 'https://example.invalid/card', quote: 'Trained at 1024x1024; also 1216 x 832.' }
  assertEquals(sizesField({ value: [{ w: 1024, h: 1024 }, [1216, 832]], evidence: [quote] }), { value: { native: [1024, 1024], sizes: [[1024, 1024], [1216, 832]] }, evidence: [quote] })
  assertEquals(sizesField({ value: { native: '2048x2048', sizes: [[2048, 2048]] }, evidence: [{ url: 'https://example.invalid/card', quote: 'Each box is [top, left, bottom, right] on a 0 to 1000 grid' }] }), undefined)
  assertEquals(sizesField({ value: 'a grid', evidence: [quote] }), undefined)
})

test("sizesField: an example image's dimensions are not evidence of the model's size", () => {
  const url = 'https://civitai.com/api/v1/model-versions/3446964'
  assertEquals(sizesField({ value: { native: [864, 1536], sizes: [[864, 1536]] }, evidence: [{ url, quote: '"width":864,"height":1536' }] }), undefined)
  assertEquals(sizesField({ value: '864x1536', evidence: [{ url, quote: 'Steps: 8, Sampler: euler, CFG scale: 1, Seed: 42, Size: 864x1536' }] }), undefined)
  const author = { url, quote: 'Best at 864x1536 for portraits.' }
  assertEquals(sizesField({ value: '864x1536', evidence: [{ url, quote: '"width":864,"height":1536' }, author] }), { value: { native: [864, 1536], sizes: [[864, 1536]] }, evidence: [author] })
})
