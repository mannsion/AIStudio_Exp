import { test } from 'bun:test'
import { runtimeConfig } from './test-helpers.ts'
import { ConfigError, parseConfig, toPublicConfig } from '../server/config.ts'
import { assert, assertEquals, rejects } from './test-helpers.ts'

function provider(overrides: Partial<Record<string, unknown>> = {}) {
  return {
    id: 'openai',
    label: 'OpenAI',
    baseUrl: 'https://api.openai.com/v1',
    apiKey: 'sk-test',
    api: 'openai-completions',
    parallel: true,
    maxParallel: 4,
    enabled: true,
    ...overrides,
  }
}

function config(overrides: Partial<Record<string, unknown>> = {}) {
  return { ...runtimeConfig(), revision: 'rev-1', providers: [provider()], agents: {}, ...overrides }
}

test('parseConfig accepts a well-formed config and strips keys for the public view', () => {
  const parsed = parseConfig(config())
  assert(parsed.revision === 'rev-1')
  assert(parsed.providers[0].apiKey === 'sk-test')
  const pub = toPublicConfig(parsed)
  assert(pub.providers[0].hasKey === true)
  assert(!('apiKey' in pub.providers[0]))

  const noKey = parseConfig(config({ providers: [provider({ apiKey: null })] }))
  assert(toPublicConfig(noKey).providers[0].hasKey === false)
})

test('parseConfig rejects a bad provider id', async () => {
  await rejects(() => parseConfig(config({ providers: [provider({ id: 'Open AI' })] })), 'providers[0].id')
  await rejects(() => parseConfig(config({ providers: [provider({ id: '-openai' })] })), 'providers[0].id')
  assert(parseConfig(config({ providers: [provider({ id: 'openai-2' })] })).providers[0].id === 'openai-2')
})

test('parseConfig rejects non-http(s) base URLs', async () => {
  await rejects(() => parseConfig(config({ providers: [provider({ baseUrl: 'file:///etc/passwd' })] })), 'baseUrl')
  await rejects(() => parseConfig(config({ providers: [provider({ baseUrl: 'not a url' })] })), 'baseUrl')
})

test('parseConfig rejects invalid maxParallel', async () => {
  await rejects(() => parseConfig(config({ providers: [provider({ maxParallel: 0 })] })), 'maxParallel')
  assert(parseConfig(config({ providers: [provider({ maxParallel: 33 })] })).providers[0].maxParallel === 33)
  await rejects(() => parseConfig(config({ providers: [provider({ maxParallel: 1.5 })] })), 'maxParallel')
})

test('parseConfig rejects duplicate provider ids and an unknown api', async () => {
  await rejects(() => parseConfig(config({ providers: [provider(), provider()] })), 'Duplicate')
  await rejects(() => parseConfig(config({ providers: [provider({ api: 'anthropic' })] })), 'api')
  assert(parseConfig(config({ providers: [provider({ id: 'custom-local', api: 'anthropic-messages', baseUrl: 'http://local.fixture:8000' })] })).providers[0].api === 'anthropic-messages')
})

test('parseConfig validates agents entries', async () => {
  const parsed = parseConfig(config({ agents: { helper: { model: { provider: 'openai', model: 'gpt-4o-mini' }, toolsets: ['browser'] }, idle: { model: null, toolsets: [] } } }))
  assertEquals(parsed.agents, { helper: { model: { provider: 'openai', model: 'gpt-4o-mini' }, toolsets: ['browser'] }, idle: { model: null, toolsets: [] } })
  await rejects(() => parseConfig(config({ agents: { helper: { model: null } } })), 'toolsets')
  await rejects(() => parseConfig(config({ agents: { helper: null } })), 'agents.helper')
})

test('the browser service address is validated and its token never shown', async () => {
  assert(parseConfig(config()).browser === null, 'no browser service when the app sends none')
  const parsed = parseConfig(config({ browser: { baseUrl: 'http://127.0.0.1:8792', token: 'browser-secret' } }))
  assertEquals(parsed.browser, { baseUrl: 'http://127.0.0.1:8792', token: 'browser-secret' })
  const shown = toPublicConfig(parsed)
  assertEquals(shown.browser, { baseUrl: 'http://127.0.0.1:8792', hasToken: true })
  assert(!JSON.stringify(shown).includes('browser-secret'))
  await rejects(() => parseConfig(config({ browser: { baseUrl: 'file:///etc', token: 't' } })), 'browser.baseUrl')
  await rejects(() => parseConfig(config({ browser: { baseUrl: 'http://127.0.0.1:8792', token: '' } })), 'browser.token')
})

test('parseConfig rejects a bad body shape entirely', async () => {
  await rejects(() => parseConfig(null), 'body')
  await rejects(() => parseConfig('nope'), 'body')
  await rejects(() => parseConfig({ revision: '', providers: [] }), 'revision')
  await rejects(() => parseConfig({ revision: 'r', providers: 'nope' }), 'providers')
})

test('ConfigError carries a plain message for the 400 mapping', () => {
  try {
    parseConfig({})
  } catch (error) {
    assert(error instanceof ConfigError)
    return
  }
  throw new Error('expected parseConfig to throw')
})

test('Conductor requires the complete runtime policy and rejects unknown executable toolsets', async () => {
  await rejects(() => parseConfig(config({ policy: undefined })), 'policy')
  await rejects(() => parseConfig(config({ toolsets: { imaginary: { tools: {} } } })), 'Unknown executable')
  const snapshot = runtimeConfig()
  snapshot.policy.queue.maxFinished = 2
  snapshot.policy.agents.definitions.archivist = { instructions: 'Use source documents.', contextHeading: 'Context:' }
  assert(parseConfig(config(snapshot)).policy.queue.maxFinished === 2)
})
