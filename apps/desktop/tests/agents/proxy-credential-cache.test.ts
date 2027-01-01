import { test } from 'bun:test'
import { createAiProxyClient } from '../../src/server/ai-proxy/client.ts'
import type { ProxyConfig } from '../../../../infrastructure/conductor/server/types.ts'
import { TEST_CONDUCTOR_POLICY, TEST_POLICIES } from '../support/settings.ts'

function assert(value: unknown, message: string): void { if (!value) throw new Error(message) }

test('proxy refreshes time-dependent credentials and pushes the new configuration', async () => {
  let time = 0
  let builds = 0
  let configRevision = 'unchanged'
  let proxyRevision: string | null = null
  const pushed: string[] = []
  const originalFetch = globalThis.fetch
  globalThis.fetch = async (_input, init) => {
    if (init?.method === 'PUT') {
      const config = JSON.parse(String(init.body)) as ProxyConfig
      proxyRevision = config.revision
      pushed.push(config.revision)
      return Response.json({})
    }
    return Response.json({ revision: proxyRevision })
  }
  try {
    const policies = { ...TEST_POLICIES, requests: { ...TEST_POLICIES.requests, providerRefreshEarlyMs: 1000 } }
    const proxy = createAiProxyClient(() => ({ baseUrl: 'http://proxy.fixture', token: 'fixture' }), async () => {
      builds++
      return { revision: `credential-${builds}`, policy: TEST_CONDUCTOR_POLICY, toolsets: {}, agents: {}, browser: null,
        providers: [{ id: 'openai', label: 'OpenAI', baseUrl: 'https://fixture.invalid', apiKey: `fixture-${builds}`, api: 'openai-completions', parallel: true, maxParallel: 1, enabled: true }] }
    }, async () => policies, async () => configRevision, () => time)
    await proxy.ensureConfigured()
    time = 499
    await proxy.ensureConfigured()
    assert(builds === 1 && pushed.length === 1, 'The cached configuration should be reused before its refresh deadline.')
    time = 500
    await proxy.ensureConfigured()
    assert(builds === 2 && pushed.join(',') === 'credential-1,credential-2', 'Credential refresh must push the new configuration without a settings change.')
    configRevision = 'changed'
    await proxy.ensureConfigured()
    assert(builds === 3 && pushed.at(-1) === 'credential-3', 'A settings revision must invalidate the cache immediately.')
  } finally { globalThis.fetch = originalFetch }
})

test('concurrent credential builds coalesce and failed builds can retry', async () => {
  let builds = 0
  let release!: () => void
  const pending = new Promise<void>((resolve) => { release = resolve })
  const proxy = createAiProxyClient(() => ({ baseUrl: 'http://proxy.fixture', token: 'fixture' }), async () => {
    builds++
    if (builds === 1) { await pending; throw new Error('fixture failure') }
    return { revision: 'recovered', policy: TEST_CONDUCTOR_POLICY, toolsets: {}, agents: {}, browser: null,
      providers: [{ id: 'openai', label: 'OpenAI', baseUrl: 'https://fixture.invalid', apiKey: 'fixture', api: 'openai-completions', parallel: true, maxParallel: 1, enabled: true }] }
  }, async () => TEST_POLICIES, async () => 'unchanged', () => 0)
  const first = proxy.credential('openai')
  const second = proxy.credential('openai')
  await Promise.resolve()
  release()
  const failed = await Promise.allSettled([first, second])
  assert(builds === 1 && failed.every((result) => result.status === 'rejected'), 'Concurrent callers should share the failing build.')
  assert(await proxy.credential('openai') === 'fixture' && builds === 2, 'A failed build must not poison the cache.')
})
