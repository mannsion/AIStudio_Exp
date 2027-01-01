import { test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { runtimeConfig } from './test-helpers.ts'
import { createServer } from '../server/main.ts'
import type { ProxyConfig, QueueSnapshot } from '../server/types.ts'
import { assert, deferred, serve, waitFor } from './test-helpers.ts'

/**
 * Proxy-side agents: a run's model calls come back through the proxy's own
 * routes, on behalf of the caller's session, so they queue in the provider's
 * lane and show as that session's requests with origin 'agent'.
 */
function stream(text: string) {
  const chunk = { id: 'r', object: 'chat.completion.chunk', created: 0, model: 'test-model', choices: [{ index: 0, delta: { role: 'assistant', content: text }, finish_reason: 'stop' }] }
  return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } })
}

async function withAgents(upstream: (request: Request) => Response | Promise<Response>, run: (ctx: { config: ProxyConfig; call: (path: string, init?: RequestInit) => Promise<Response> }) => Promise<void>) {
  const dir = await mkdtemp(join(tmpdir(), 'aistudio-ai-proxy-agents-'))
  const model = serve(upstream)
  let self = ''
  const server = await createServer(dir, () => self)
  const http = serve(server.handler)
  self = http.url
  const call = (path: string, init: RequestInit = {}) => fetch(`${http.url}${path}`, { ...init, headers: { authorization: `Bearer ${server.token}`, 'content-type': 'application/json', ...(init.headers ?? {}) } })
  const config: ProxyConfig = {
    ...runtimeConfig(),
    revision: 'agents', agents: { research: { model: { provider: 'custom-local', model: 'test-model' }, toolsets: [] } }, browser: null,
    providers: [{ id: 'custom-local', label: 'Local', baseUrl: `${model.url}/v1`, apiKey: null, api: 'openai-completions', parallel: false, maxParallel: 1, enabled: true }],
  }
  try {
    assert((await call('/config', { method: 'PUT', body: JSON.stringify(config) })).ok)
    await run({ call, config })
  } finally {
    await server.agents.stop()
    await http.close()
    await model.close()
    await rm(dir, { recursive: true, force: true })
  }
}

test('the research agent answers through the proxy, queued under the caller\'s session', async () => {
  const seen: { path: string; auth: string | null; system: string }[] = []
  await withAgents(async (request) => {
    const body = await request.json()
    seen.push({ path: new URL(request.url).pathname, auth: request.headers.get('authorization'), system: String(body.messages?.[0]?.content ?? '') })
    return stream('Gothic plate armour has fluted surfaces.')
  }, async ({ call }) => {
    const response = await call('/agents/research/runs', { method: 'POST', body: JSON.stringify({ sessionId: 'hero-designer:abc', message: 'What makes armour look gothic?', context: 'Designing a knight.' }) })
    const result = await response.json()
    assert(response.ok && result.text.includes('fluted') && result.model === 'custom-local/test-model', JSON.stringify(result))
    assert(seen.length === 1 && seen[0].path === '/v1/chat/completions' && seen[0].auth === null, 'the provider sees no proxy token')
    assert(seen[0].system.includes('Designing a knight.'), 'the caller\'s background reaches the instructions')
    const snapshot = await (await call('/queue')).json() as QueueSnapshot
    const request = snapshot.requests.find((item) => item.sessionId === 'hero-designer:abc')
    assert(request?.origin.kind === 'agent' && request.origin.agent === 'research' && request.state === 'done', JSON.stringify(request))
    assert(snapshot.runs.some((run) => run.id === result.runId && run.state === 'done' && run.sessionId === 'hero-designer:abc'))
  })
})

test('cancelling the session stops a running research run', async () => {
  const hold = deferred()
  await withAgents(async () => {
    await hold.promise
    return stream('too late')
  }, async ({ call }) => {
    const pending = call('/agents/research/runs', { method: 'POST', body: JSON.stringify({ sessionId: 's-1', message: 'Slow question' }) })
    await waitFor(async () => ((await (await call('/queue')).json()) as QueueSnapshot).requests.some((item) => item.sessionId === 's-1' && item.state !== 'queued'), 5000)
    assert((await call('/sessions/s-1/cancel', { method: 'POST', body: '{}' })).ok)
    const response = await pending
    const body = await response.json()
    assert(response.status === 409 && body.error.code === 'cancelled', `${response.status} ${JSON.stringify(body)}`)
    hold.resolve()
    const snapshot = await (await call('/queue')).json() as QueueSnapshot
    assert(snapshot.runs.find((run) => run.sessionId === 's-1')?.state === 'cancelled')
  })
})

test('agent runs report request problems with their status', async () => {
  await withAgents(() => stream('x'), async ({ call }) => {
    assert((await call('/agents/nobody/runs', { method: 'POST', body: JSON.stringify({ sessionId: 's', message: 'hi' }) })).status === 404)
    assert((await call('/agents/research/runs', { method: 'POST', body: JSON.stringify({ sessionId: 's' }) })).status === 400)
    const disabled = await call('/agents/research/runs', { method: 'POST', body: JSON.stringify({ sessionId: 's', message: 'hi', model: { provider: 'nope', model: 'm' } }) })
    assert(disabled.status === 404)
  })
})

test('new configured agent identifiers use the generic executable and their own instructions', async () => {
  let instructions = ''
  await withAgents(async (request) => {
    const body = await request.json()
    instructions = String(body.messages?.[0]?.content ?? '')
    return stream('Configured helper answered.')
  }, async ({ call, config }) => {
    config.agents.archivist = { model: { provider: 'custom-local', model: 'test-model' }, toolsets: [] }
    config.policy.agents.definitions.archivist = { instructions: 'Catalog the supplied documents.', contextHeading: 'Source notes:' }
    assert((await call('/config', { method: 'PUT', body: JSON.stringify(config) })).ok)
    const result = await call('/agents/archivist/runs', { method: 'POST', body: JSON.stringify({ sessionId: 'new-agent', message: 'Catalog these notes.', context: 'A safe fixture.' }) })
    assert(result.ok)
    await result.text()
    assert(instructions.includes('Catalog the supplied documents.') && instructions.includes('Source notes:'))
    assert(!instructions.includes('research agent'))
  })
})
