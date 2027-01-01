import { test } from 'bun:test'
import { buildProxyConfig } from '../../src/server/ai-proxy/client.ts'
import { parseConfig } from '../../../../infrastructure/conductor/server/config.ts'
import { parseAppSettings } from '../../src/lib/app-settings.ts'
import { withSettingsFixture, TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
test('unavailable optional agent providers cannot block compilation of the usable runtime provider', () => withSettingsFixture(async ({ engine }) => {
  const settings = (await engine.list('global')).find((document) => document.id === 'app/settings')!
  await engine.updateGlobalWithFiles(settings.id, settings.source, (value) => {
    const current = parseAppSettings(value, TEST_CATALOG, TEST_POLICIES)
    return {
      ...current,
      providers: { ...current.providers, openai: { ...current.providers.openai, enabled: true } },
      customProviders: [{
        id: 'custom-local', label: 'Local', baseUrl: 'http://local.fixture:8000/v1', runtimeApi: 'openai-completions',
        apiKey: 'optional', models: 'listing', modelIds: [], enabled: true, parallel: true, maxParallel: 2,
      }],
      proxyAgents: { ...current.proxyAgents, research: { ...current.proxyAgents.research, provider: 'custom-local', model: 'saved-plugin-model' } },
    }
  }, async () => [])
  const expected = (await engine.snapshot('global')).find((document) => document.id === 'app/settings')!.source
  for (const failure of ['unavailable', 'disabled', 'credential'] as const) {
    const keys: string[] = []
    const result = await buildProxyConfig({ documents: () => engine.snapshot('global'), browser: () => ({ baseUrl: 'http://browser.fixture', token: '' }),
      access: async (id) => {
        if (id === 'custom-local' && failure === 'unavailable') throw new Error('Fixture service disabled')
        return { baseUrl: `https://${id}.fixture/v1`, api: 'openai-completions', enabled: id !== 'custom-local' || failure !== 'disabled' }
      },
      credential: async (id) => { keys.push(id); return id === 'custom-local' ? { ok: false, error: 'Fixture credential unavailable' } : { ok: true, apiKey: 'private-fixture-key' } },
    })
    assert(result.providers.find((provider) => provider.id === 'openai')?.enabled)
    assert(result.agents.research.model === null)
    assert(!result.providers.find((provider) => provider.id === 'custom-local')?.enabled)
    if (failure !== 'credential') assert(!keys.includes('custom-local'), 'Disabled/unresolvable services must not resolve or refresh credentials.')
    assert(parseConfig(result).agents.research.model === null, 'The actual Conductor validator accepts the usable runtime projection.')
    assert((await engine.snapshot('global')).find((document) => document.id === 'app/settings')!.source === expected, 'Effective availability never rewrites saved agent choices.')
  }
}))

test('configured agents retain their model only while its effective provider is enabled and credentialed', () => withSettingsFixture(async ({ engine }) => {
  const settings = (await engine.list('global')).find((document) => document.id === 'app/settings')!
  await engine.updateGlobalWithFiles(settings.id, settings.source, (value) => {
    const current = parseAppSettings(value, TEST_CATALOG, TEST_POLICIES)
    return { ...current, providers: { ...current.providers, openai: { ...current.providers.openai, enabled: true } }, proxyAgents: { ...current.proxyAgents, research: { ...current.proxyAgents.research, provider: 'openai', model: 'explicit-model' } } }
  }, async () => [])
  const result = await buildProxyConfig({ documents: () => engine.snapshot('global'), browser: () => ({ baseUrl: 'http://browser.fixture', token: '' }), access: async (id) => ({ baseUrl: `https://${id}.fixture/v1`, api: 'openai-completions', enabled: true }), credential: async () => ({ ok: true, apiKey: 'private-fixture-key' }) })
  assert(JSON.stringify(result.agents.research.model) === JSON.stringify({ provider: 'openai', model: 'explicit-model' }))
  assert(parseConfig(result).agents.research.model?.model === 'explicit-model')
}))

test('custom OpenAI and Anthropic providers are pushed to Conductor: keyless with null apiKey, saved key passed, both accepted by parseConfig', () => withSettingsFixture(async ({ engine }) => {
  const settings = (await engine.list('global')).find((document) => document.id === 'app/settings')!
  await engine.updateGlobalWithFiles(settings.id, settings.source, (value) => {
    const current = parseAppSettings(value, TEST_CATALOG, TEST_POLICIES)
    return {
      ...current,
      customProviders: [
        {
          id: 'custom-local', label: 'Local Server', baseUrl: 'http://local.fixture:8000/v1', runtimeApi: 'openai-completions',
          apiKey: 'optional', models: 'typed', modelIds: ['local-model'],
          modelContexts: { 'local-model': 524288 }, reasoning: true, images: 'yes',
          enabled: true, parallel: true, maxParallel: 2,
        },
        {
          id: 'custom-local-anthropic', label: 'Local Anthropic', baseUrl: 'http://local.fixture:8000', runtimeApi: 'anthropic-messages',
          apiKey: 'optional', models: 'typed', modelIds: ['local-model'],
          enabled: true, parallel: true, maxParallel: 2,
        },
      ],
      proxyAgents: { ...current.proxyAgents, research: { ...current.proxyAgents.research, provider: 'custom-local', model: 'local-model' } },
    }
  }, async () => [])
  for (const apiKey of [null, 'private-fixture-key']) {
    const result = await buildProxyConfig({ documents: () => engine.snapshot('global'), browser: () => ({ baseUrl: 'http://browser.fixture', token: '' }),
      access: async (id) => id === 'custom-local-anthropic'
        ? { baseUrl: 'http://local.fixture:8000', api: 'anthropic-messages', enabled: true }
        : { baseUrl: `http://${id}.fixture:8000/v1`, api: 'openai-completions', enabled: true },
      credential: async () => ({ ok: true, apiKey }) })
    const parsed = parseConfig(result)
    const openai = parsed.providers.find((provider) => provider.id === 'custom-local')!
    assert(openai.enabled && openai.api === 'openai-completions' && openai.apiKey === apiKey && openai.plugin === undefined, `apiKey ${apiKey}`)
    const anthropic = parsed.providers.find((provider) => provider.id === 'custom-local-anthropic')!
    assert(anthropic.enabled && anthropic.api === 'anthropic-messages' && anthropic.baseUrl === 'http://local.fixture:8000' && anthropic.apiKey === apiKey)
    assert(parsed.agents.research.model?.provider === 'custom-local' && parsed.agents.research.model.model === 'local-model')
  }
}))

test('an enabled decision provider is pushed with api systemone and its key; a disabled one is left disabled', () => withSettingsFixture(async ({ engine }) => {
  const settings = (await engine.list('global')).find((document) => document.id === 'app/settings')!
  const definition = TEST_CATALOG.decisionProviders[0]
  for (const enabled of [true, false]) {
    await engine.updateGlobalWithFiles(settings.id, (await engine.snapshot('global')).find((document) => document.id === settings.id)!.source, (value) => {
      const current = parseAppSettings(value, TEST_CATALOG, TEST_POLICIES)
      return { ...current, judges: { ...current.judges, [definition.id]: { ...current.judges![definition.id], enabled, baseUrl: 'http://jev.fixture/v1/systemone' } } }
    }, async () => [])
    const result = await buildProxyConfig({ documents: () => engine.snapshot('global'), browser: () => ({ baseUrl: 'http://browser.fixture', token: '' }),
      access: async (id) => ({ baseUrl: `https://${id}.fixture/v1`, api: 'openai-completions', enabled: true }),
      credential: async () => ({ ok: true, apiKey: 'private-fixture-key' }),
      secret: async (id) => id === definition.secretId ? 'jev-fixture-key' : undefined })
    const judge = result.providers.find((provider) => provider.id === definition.id)!
    assert(judge.api === 'systemone' && judge.baseUrl === 'http://jev.fixture/v1', 'the address loses its /systemone tail; the relay adds the path')
    assert(judge.enabled === enabled)
    assert(judge.apiKey === (enabled ? 'jev-fixture-key' : null))
    assert(parseConfig(result).providers.some((provider) => provider.id === definition.id && provider.api === 'systemone'), 'Conductor accepts the projection.')
  }
}))

test('the OpenAI Decisions judge is pushed with api openai-decisions, its own key and its address without a /decisions tail', () => withSettingsFixture(async ({ engine }) => {
  const settings = (await engine.list('global')).find((document) => document.id === 'app/settings')!
  const definition = TEST_CATALOG.decisionProviders.find((judge) => judge.runtimeApi === 'openai-decisions')!
  assert(definition && definition.fallbackModelIds[0] === 'gpt-6-luna' && !definition.primitives.includes('box'), 'the catalog ships the Luna judge')
  await engine.updateGlobalWithFiles(settings.id, settings.source, (value) => {
    const current = parseAppSettings(value, TEST_CATALOG, TEST_POLICIES)
    return { ...current, judges: { ...current.judges, [definition.id]: { ...current.judges![definition.id], enabled: true, baseUrl: 'https://api.openai.fixture/v1/decisions' } } }
  }, async () => [])
  const result = await buildProxyConfig({ documents: () => engine.snapshot('global'), browser: () => ({ baseUrl: 'http://browser.fixture', token: '' }),
    access: async (id) => ({ baseUrl: `https://${id}.fixture/v1`, api: 'openai-completions', enabled: true }),
    credential: async () => ({ ok: true, apiKey: 'private-fixture-key' }),
    secret: async (id) => id === definition.secretId ? 'luna-fixture-key' : undefined })
  const judge = parseConfig(result).providers.find((provider) => provider.id === definition.id)!
  assert(judge.api === 'openai-decisions' && judge.baseUrl === 'https://api.openai.fixture/v1' && judge.enabled && judge.apiKey === 'luna-fixture-key', JSON.stringify({ ...judge, apiKey: '…' }))
}))
