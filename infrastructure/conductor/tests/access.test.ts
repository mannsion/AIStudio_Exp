import { test } from 'bun:test'
import { createConfigStore } from '../server/config.ts'
import { createQueue } from '../server/queue.ts'
import { createHandler } from '../server/handler.ts'
import { lockConfiguredRuntime } from '../server/lifecycle/lock.ts'
import { ConfigurationUnavailableError } from '../server/setup/repository.ts'
import { assert, deferred, runtimeConfig, serve } from './test-helpers.ts'
import type { ProxyConfig } from '../server/types.ts'

const token = 'fixture-server-token'
const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }
const baseConfig = (): ProxyConfig => ({ ...runtimeConfig(), revision: 'fixture', providers: [], agents: {}, browser: null })

function pausedBody(text: string) {
  const waiting = deferred<void>()
  const release = deferred<void>()
  let first = true
  const bytes = new TextEncoder().encode(text)
  const stream = new ReadableStream<Uint8Array>({
    async pull(controller) {
      if (first) { first = false; controller.enqueue(bytes.slice(0, 1)); return }
      waiting.resolve()
      await release.promise
      controller.enqueue(bytes.slice(1))
      controller.close()
    },
  })
  return { stream, waiting: waiting.promise, release: () => release.resolve() }
}

test('locked Conductor denies queue streams and session metadata before handlers run', async () => {
  const config = createConfigStore(); config.set(baseConfig())
  const queue = createQueue({ config })
  let authorizations = 0
  const handler = createHandler({ token, config, queue, authorize: async () => { authorizations++; throw new ConfigurationUnavailableError(423, 'Unlock the global vault.') } })
  for (const path of ['/queue', '/queue/events']) {
    const result = await handler(new Request(`http://conductor${path}`, { headers }))
    assert(result.status === 423)
    await result.body?.cancel()
  }
  const session = await handler(new Request('http://conductor/sessions/private', { method: 'PUT', headers, body: '{"label":"private-fixture"}' }))
  assert(session.status === 423 && authorizations === 3)
  assert(queue.snapshot([]).sessions.length === 0)
})

test('configuration admitted before a lock cannot restore stale credentials after unlocking', async () => {
  const config = createConfigStore(); config.set(baseConfig())
  const queue = createQueue({ config })
  const handler = createHandler({ token, config, queue, authorize: async () => {} })
  const incoming = { ...baseConfig(), revision: 'old-request' }
  const body = pausedBody(JSON.stringify(incoming))
  const pending = handler(new Request('http://conductor/config', { method: 'PUT', headers, body: body.stream }))
  await body.waiting
  lockConfiguredRuntime(config, queue)
  config.set({ ...baseConfig(), revision: 'new-unlocked-configuration' })
  body.release()
  const result = await pending
  assert(result.status === 423)
  assert(config.get()?.revision === 'new-unlocked-configuration')
})

test('a model body arriving after a lock is never admitted to the queue', async () => {
  const config = createConfigStore()
  config.set({ ...baseConfig(), providers: [{ id: 'test', label: 'Test', baseUrl: 'http://127.0.0.1:1', apiKey: 'fixture-key', api: 'openai-completions', parallel: false, maxParallel: 1, enabled: true }] })
  const queue = createQueue({ config })
  const handler = createHandler({ token, config, queue, authorize: async () => {} })
  const body = pausedBody('{"model":"fixture-model","messages":[]}')
  const pending = handler(new Request('http://conductor/p/test/v1/chat/completions', { method: 'POST', headers, body: body.stream }))
  await body.waiting
  lockConfiguredRuntime(config, queue)
  body.release()
  const result = await pending
  assert(result.status === 423 && queue.snapshot([]).requests.length === 0)
})

test('locking closes an existing queue event stream and clears its timers', async () => {
  const config = createConfigStore(); config.set(baseConfig())
  const queue = createQueue({ config })
  const handler = createHandler({ token, config, queue, authorize: async () => {} })
  const response = await handler(new Request('http://conductor/queue/events', { headers }))
  assert(response.status === 200)
  const reader = response.body!.getReader()
  assert(!(await reader.read()).done)
  lockConfiguredRuntime(config, queue)
  assert((await reader.read()).done)
  reader.releaseLock()
})

test('a successful queued model request authorizes exactly once; sequential requests authorize once each', async () => {
  const upstream = serve(async (request) => { await request.text(); return new Response(JSON.stringify({ ok: true }), { headers: { 'content-type': 'application/json' } }) })
  try {
    const config = createConfigStore()
    config.set({ ...baseConfig(), providers: [{ id: 'test', label: 'Test', baseUrl: `${upstream.url}/v1`, apiKey: 'fixture-key', api: 'openai-completions', parallel: true, maxParallel: 4, enabled: true }] })
    const queue = createQueue({ config })
    let authorizations = 0
    const handler = createHandler({ token, config, queue, authorize: async () => { authorizations++ } })
    for (let request = 1; request <= 3; request++) {
      const result = await handler(new Request('http://conductor/p/test/v1/chat/completions', { method: 'POST', headers, body: '{"model":"fixture-model","messages":[]}' }))
      assert(result.status === 200, `request ${request} must reach the upstream`)
      await result.body?.cancel()
      assert(authorizations === request, `request ${request} must call authorize exactly once (saw ${authorizations})`)
    }
  } finally {
    upstream.close()
  }
})

test('a lock discovered between a request\'s own checkpoints denies it without a second authorize call', async () => {
  const upstream = serve(async (request) => { await request.text(); return new Response(JSON.stringify({ ok: true }), { headers: { 'content-type': 'application/json' } }) })
  try {
    const config = createConfigStore()
    config.set({ ...baseConfig(), providers: [{ id: 'test', label: 'Test', baseUrl: `${upstream.url}/v1`, apiKey: 'fixture-key', api: 'openai-completions', parallel: true, maxParallel: 4, enabled: true }] })
    const queue = createQueue({ config })
    let authorizations = 0
    // authorize approves readiness once, but the lock lands right after it returns, before the request's
    // later checkpoints (after reading its body, after waiting in the queue). Those must deny it using only
    // the cheap epoch comparison -- they must not call authorize a second time to notice the lock.
    const handler = createHandler({ token, config, queue, authorize: async () => { authorizations++; queueMicrotask(() => lockConfiguredRuntime(config, queue)) } })
    const result = await handler(new Request('http://conductor/p/test/v1/chat/completions', { method: 'POST', headers, body: '{"model":"fixture-model","messages":[]}' }))
    assert(result.status === 423, 'the epoch check must deny the request once the lock lands mid-flight')
    assert(authorizations === 1, 'denial must come from the cheap epoch check, not a second authorize() call')
  } finally {
    upstream.close()
  }
})
