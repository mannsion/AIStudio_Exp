import { test } from 'bun:test'
import { providerAuthorizationEvidence } from '../../src/server/providers/authorization-evidence.ts'
import { evaluateSetupState } from '../../src/server/setup/service.ts'
import { evaluatePluginSetup } from '../../src/server/plugins/evidence.ts'
import { imageEditManifest } from '../../src/plugins/image-edit/contracts/manifest.ts'

/** The Image plugin with only its edit agent, whose sign-in or key the test changes. */
const editPlugin = { ...imageEditManifest, agents: imageEditManifest.agents.filter((agent) => agent.id === 'image-edit'), conductor: { contractVersion: 1 as const, agents: ['image-edit'], toolsets: [] }, requirements: { ...imageEditManifest.requirements, proxyAgents: [] } }
import type { AppSettings } from '../../src/lib/app-settings.ts'
import type { ServiceSettings } from '../../src/lib/services/config.ts'
import { withSettingsFixture } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
const jwt = (claims: Record<string, unknown>) => `header.${btoa(JSON.stringify(claims)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')}.signature`
const credential = (claims: Record<string, unknown>, refresh = 'fixture-refresh', expires = 100) => JSON.stringify({ type: 'oauth', access: jwt(claims), refresh, expires })
const account = { sub: 'fixture-user', iss: 'https://identity.fixture', 'https://api.openai.com/auth': { chatgpt_account_id: 'fixture-account' } }
const proof = (raw: string | undefined, signedIn = true) => JSON.stringify(providerAuthorizationEvidence(raw, signedIn).proof)

test('authorization proof ignores normal OAuth token rotation but changes for identifiable accounts and sign-out', () => {
  const original = proof(credential({ ...account, exp: 100, iat: 1, jti: 'old-token' }))
  assert(proof(credential({ ...account, exp: 200, iat: 2, jti: 'new-token' }, 'rotated-refresh', 200)) === original)
  for (const changed of [{ ...account, sub: 'other-user' }, { ...account, iss: 'https://other-issuer.fixture' }, { ...account, 'https://api.openai.com/auth': { chatgpt_account_id: 'other-account' } }]) assert(proof(credential(changed)) !== original)
  assert(proof(undefined) !== original && !providerAuthorizationEvidence(undefined, true).valid)
  assert(proof('fixture-key-one', false) !== proof('fixture-key-two', false), 'API-key rotation must change authorization proof')
  for (const malformed of ['null', '{}', '{"access":"a"}', '{"access":2,"refresh":"r"}', 'not-json']) assert(!providerAuthorizationEvidence(malformed, true).valid)
})

test('opaque OAuth credentials preserve unknown account semantics without pretending token bytes identify an account', () => {
  const opaque = (access: string, refresh: string, accountId?: string) => JSON.stringify({ access, refresh, ...(accountId ? { accountId } : {}) })
  assert(proof(opaque('first-access', 'first-refresh')) === proof(opaque('second-access', 'second-refresh')))
  assert(proof(opaque('first-access', 'first-refresh', 'one')) === proof(opaque('second-access', 'second-refresh', 'one')))
  assert(proof(opaque('first-access', 'first-refresh', 'one')) !== proof(opaque('second-access', 'second-refresh', 'two')))
  assert(proof(opaque('first-access', 'first-refresh')) !== proof(undefined))
})

test('a plugin needs only a valid sign-in or key and follows token refresh, sign-out and key rotation; runtime setup ignores providers', () => withSettingsFixture(async ({ engine }) => {
  const documents = await engine.snapshot('global')
  const settings = documents.find((document) => document.id === 'app/settings')!.value as unknown as AppSettings
  settings.providers.openai = { ...settings.providers.openai, enabled: true, auth: 'sign-in' }
  settings.agents['image-edit'] = { ...settings.agents['image-edit'], provider: 'openai', model: 'fixture-model', toolsets: Object.fromEntries(Object.keys(settings.agents['image-edit'].toolsets).map((id) => [id, false])) }
  const services = documents.find((document) => document.id === 'app/services')!.value as unknown as ServiceSettings
  services.connections.weightroom.configuration.home = '/fixture/library'
  services.connections.comfyui.device = { kind: 'nvidia', id: 'GPU-11111111-1111-1111-1111-111111111111' }
  const credentials: Record<string, string> = { 'services.weightroom.hfToken': 'fixture-hf', 'services.weightroom.civitaiToken': 'fixture-civitai', 'providers.openai.oauth': credential({ ...account, exp: 100 }) }
  const runtime = await evaluateSetupState({ documents, credentials, receipt: null })
  const plugin = await evaluatePluginSetup(editPlugin, { documents, credentials })
  assert(!runtime.issues.length && plugin.configured)
  const runtimeReceipt = { fingerprint: runtime.fingerprint, completedAt: 'fixture' }
  const read = async () => ({ runtime: await evaluateSetupState({ documents, credentials, receipt: runtimeReceipt }), plugin: await evaluatePluginSetup(editPlugin, { documents, credentials }) })
  credentials['providers.openai.oauth'] = credential({ ...account, exp: 200, jti: 'renewed' }, 'refreshed-credential', 200)
  const refreshed = await read()
  assert(refreshed.runtime.complete && refreshed.plugin.configured, 'Normal refresh must preserve the runtime receipt')
  credentials['providers.openai.oauth'] = credential({ ...account, sub: 'replacement-user' })
  const replaced = await read()
  assert(replaced.runtime.complete && replaced.plugin.configured, 'another signed-in account needs no new plugin setup and never touches the runtime receipt')
  delete credentials['providers.openai.oauth']
  const signedOut = await read()
  assert(signedOut.runtime.complete && !signedOut.runtime.issues.length, 'Runtime setup does not depend on any AI provider')
  assert(!signedOut.plugin.configured && signedOut.plugin.issues.some((issue) => issue.id === 'credential:openai' && issue.action === 'Sign in'))
  settings.providers.openai.auth = 'api-key'
  credentials['providers.openai.apiKey'] = 'fixture-api-key-one'
  const keyed = await read()
  credentials['providers.openai.apiKey'] = 'fixture-api-key-two'
  const rotated = await read()
  assert(keyed.runtime.fingerprint === rotated.runtime.fingerprint && keyed.plugin.configured && rotated.plugin.configured)
}))
