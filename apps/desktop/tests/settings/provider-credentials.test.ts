import { test } from 'bun:test'
import { createProviderCredentialResolver } from '../../src/server/api-keys.ts'
import { validateSecretValue } from '../../src/lib/secrets/validation.ts'
import { TEST_APP_SETTINGS, TEST_CATALOG } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

test('provider credentials ignore environment variables and use only explicit vault or account sources', async () => {
  const previous = process.env['OPENAI_API_KEY']
  process.env['OPENAI_API_KEY'] = 'environment-fixture-must-not-be-used'
  try {
    const settings = structuredClone(TEST_APP_SETTINGS)
    const secrets: Record<string, string> = {}
    const resolver = createProviderCredentialResolver({
      configuration: async () => ({ catalog: TEST_CATALOG, settings }),
      secret: async (id) => secrets[id], signIn: async () => 'account-fixture-token',
    })
    assert(!(await resolver('openai')).ok, 'An environment key cannot configure the provider')
    secrets['providers.openai.apiKey'] = 'vault-fixture-key'
    const stored = await resolver('openai')
    assert(stored.ok && stored.apiKey === 'vault-fixture-key')
    settings.providers.openai.auth = 'sign-in'
    const signedIn = await resolver('openai')
    assert(signedIn.ok && signedIn.apiKey === 'account-fixture-token')
  } finally {
    if (previous === undefined) delete process.env['OPENAI_API_KEY']
    else process.env['OPENAI_API_KEY'] = previous
  }
})

test('an optional-key custom provider passes the saved key and resolves no key when none is saved', async () => {
  const seen: string[] = []
  const secrets: Record<string, string> = {}
  const settings = structuredClone(TEST_APP_SETTINGS)
  settings.customProviders = [{
    id: 'custom-local', label: 'Local Server', baseUrl: 'http://local.fixture:8000/v1',
    runtimeApi: 'openai-completions', apiKey: 'optional', models: 'typed',
    modelIds: ['local-model'], enabled: true, parallel: true, maxParallel: 2,
  }]
  const resolver = createProviderCredentialResolver({
    configuration: async () => ({ catalog: TEST_CATALOG, settings }),
    secret: async (id) => { seen.push(id); return secrets[id] },
    signIn: async () => { throw new Error('Unexpected account flow') },
  })
  const keyless = await resolver('custom-local')
  assert(keyless.ok && keyless.apiKey === null)
  secrets['providers.custom-local.apiKey'] = 'local-fixture-key'
  const keyed = await resolver('custom-local')
  assert(keyed.ok && keyed.apiKey === 'local-fixture-key')
  assert(seen.every((id) => id === 'providers.custom-local.apiKey'))
})

test('a provider whose key is required fails without a saved key', async () => {
  const resolver = createProviderCredentialResolver({
    configuration: async () => ({ catalog: TEST_CATALOG, settings: TEST_APP_SETTINGS }),
    secret: async () => undefined, signIn: async () => { throw new Error('Unexpected account flow') },
  })
  const result = await resolver('openai')
  assert(!result.ok)
})

test('credential storage rejects environment expressions instead of resolving them', () => {
  for (const value of ['$OPENAI_API_KEY', '${OPENAI_API_KEY}', ' ${CUSTOM_KEY} ']) {
    let rejected = false
    try { validateSecretValue(value) } catch { rejected = true }
    assert(rejected)
  }
  assert(validateSecretValue('literal-fixture-key') === 'literal-fixture-key')
})
