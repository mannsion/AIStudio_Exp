import { test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PLUGIN_CONTRACT_VERSION } from '../contracts/plugins.ts'
import { createServer } from '../server/main.ts'
import type { ProxyConfig } from '../server/types.ts'
import { assert, assertEquals, deferred, runtimeConfig, serve, waitFor } from './test-helpers.ts'

/** Conductor's one-off model question (`POST /agents/ask`): a fake OpenAI-compatible model behind Conductor's own provider routes. */
type Chunk = Record<string, unknown>
const sse = (chunks: Chunk[]) => new Response(`${chunks.map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`).join('')}data: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } })
const base = { id: 'r', object: 'chat.completion.chunk', created: 0, model: 'judge-model' }
const textReply = (text: string) => sse([
  { ...base, choices: [{ index: 0, delta: { role: 'assistant', content: text }, finish_reason: null }] },
  { ...base, choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] },
])

async function world(script: (body: Record<string, unknown>) => Response | Promise<Response>, enabled = true) {
  const dir = await mkdtemp(join(tmpdir(), 'aistudio-conductor-ask-'))
  const model = serve(async (request) => script(await request.json()))
  let self = ''
  const server = await createServer(dir, () => self)
  await server.queue.plugins.host.register({
    contractVersion: PLUGIN_CONTRACT_VERSION, id: 'capped-local', version: '1.0.0', kind: 'provider',
    capabilities: { dialect: 'openai-completions', auth: 'bearer', signIn: false, local: false, thinkingCapField: 'reasoning_budget_tokens' },
  })
  const http = serve(server.handler)
  self = http.url
  const config: ProxyConfig = {
    ...runtimeConfig(), revision: 'ask', agents: {}, browser: null,
    providers: [{ id: 'custom-local', label: 'Local', baseUrl: `${model.url}/v1`, apiKey: null, api: 'openai-completions', plugin: 'capped-local', parallel: false, maxParallel: 1, enabled }],
  }
  server.config.set(config)
  const ask = (body: unknown, signal?: AbortSignal) => fetch(`${http.url}/agents/ask`, { method: 'POST', headers: { authorization: `Bearer ${server.token}`, 'content-type': 'application/json' }, body: JSON.stringify(body), signal })
  return {
    ask,
    async close() {
      await server.agents.stop()
      await http.close(); await model.close()
      await rm(dir, { recursive: true, force: true })
    },
  }
}

test('a one-off question goes to the named provider and model with its picture, thinking cap and level, and answers', async () => {
  const bodies: Record<string, unknown>[] = []
  const w = await world((body) => { bodies.push(body); return textReply('{"score": 7}') })
  try {
    const response = await w.ask({ workspaceId: 'ws-1', provider: 'custom-local', model: 'judge-model', system: 'You judge images.', prompt: 'Judge this.', images: [{ data: 'aGVsbG8=', mimeType: 'image/png' }], reasoning: 'low', thinkingTokens: 2048 })
    assertEquals(response.status, 200)
    assertEquals((await response.json()).text, '{"score": 7}')
    assertEquals(bodies.length, 1)
    const sent = JSON.stringify(bodies[0].messages)
    assert(sent.includes('You judge images.') && sent.includes('Judge this.') && sent.includes('image_url'), sent)
    assertEquals(bodies[0].model, 'judge-model')
    assertEquals(bodies[0].reasoning_effort, 'low')
    assertEquals(bodies[0].reasoning_budget_tokens, 2048)
  } finally { await w.close() }
})

test('a one-off question refuses a bad body, an unknown provider and a provider that is off', async () => {
  const w = await world(() => textReply('x'), false)
  try {
    assertEquals((await w.ask({ workspaceId: 'ws-1', provider: 'custom-local', model: 'judge-model', prompt: '' })).status, 400)
    const unknown = await w.ask({ workspaceId: 'ws-1', provider: 'nowhere', model: 'm', prompt: 'hi' })
    assertEquals(unknown.status, 400)
    assert((await unknown.text()).includes('Unknown provider'))
    const off = await w.ask({ workspaceId: 'ws-1', provider: 'custom-local', model: 'm', prompt: 'hi' })
    assertEquals(off.status, 400)
    assert((await off.text()).includes('turned off'))
  } finally { await w.close() }
})

test('a one-off question stops when the client goes away', async () => {
  let reached = false
  const release = deferred<void>()
  const w = await world(async () => { reached = true; await release.promise; return textReply('late') })
  try {
    const controller = new AbortController()
    const pending = w.ask({ workspaceId: 'ws-1', provider: 'custom-local', model: 'm', prompt: 'hi' }, controller.signal).then(() => 'answered', () => 'aborted')
    await waitFor(() => reached, 5000)
    controller.abort()
    assertEquals(await pending, 'aborted')
  } finally { release.resolve(); await w.close() }
})
