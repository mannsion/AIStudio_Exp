import { test } from 'bun:test'
import { TEST_POLICIES, TEST_CATALOG, TEST_APP_SETTINGS } from '../support/settings.ts'
import type { OAuthCredential } from '@earendil-works/pi-ai'
import { type AppSettings } from '../../src/lib/app-settings.ts'
import { getProvider } from '../../src/lib/providers/index.ts'
import type { AiProxyClient } from '../../src/server/ai-proxy/client.ts'
import { providerModels } from '../../src/server/providers/models.ts'
import { createSignIns, type CredentialStore, type SignInFlow } from '../../src/server/providers/sign-in.ts'

/**
 * Account sign-in without the network: a fake device-code flow stands in for
 * pi-ai's xAI/OpenAI flows, and credentials live in memory.
 */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function deferred<T = void>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((done) => { resolve = done })
  return { promise, resolve }
}

async function settled(check: () => Promise<boolean>, timeoutMs = 3000) {
  const until = Date.now() + timeoutMs
  while (Date.now() < until) {
    if (await check()) return
    await new Promise((done) => setTimeout(done, 10))
  }
  throw new Error('Timed out.')
}

/** A JWT-shaped token whose payload carries an e-mail claim (signature not checked anywhere). */
function token(email: string, n = 1): string {
  const encode = (value: unknown) => btoa(JSON.stringify(value)).replace(/=+$/, '').replace(/\+/g, '-').replace(/\//g, '_')
  return `${encode({ alg: 'none' })}.${encode({ email, n })}.sig`
}

function memoryCredentials(): CredentialStore & { saved: Map<string, OAuthCredential> } {
  const saved = new Map<string, OAuthCredential>()
  return {
    saved,
    read: async (provider) => saved.get(provider) ?? null,
    write: async (provider, credential) => { saved.set(provider, credential) },
    clear: async (provider) => { saved.delete(provider) },
  }
}

test('xAI and OpenAI offer an account sign-in next to the API key', () => {
  const xai = getProvider('xai', TEST_CATALOG)
  assert(xai?.signIn?.flow === 'xai' && xai.defaultBaseUrl === 'https://api.x.ai/v1' && !('envVars' in xai))
  const openai = getProvider('openai', TEST_CATALOG)
  assert(openai?.signIn?.flow === 'openai-codex' && openai.signIn.runtimeApi === 'openai-codex-responses' && openai.signIn.baseUrl === 'https://chatgpt.com/backend-api')
  assert(!getProvider('venice', TEST_CATALOG)?.signIn)
})

test('a device-code sign-in shows the code, then stores the account credential', async () => {
  const approve = deferred()
  const prompts: string[] = []
  const flow: SignInFlow = {
    login: async (interaction) => {
      // OpenAI first asks how to sign in; the headless choice must be picked.
      prompts.push(await interaction.prompt({ type: 'select', message: 'How?', options: [{ id: 'browser', label: 'Browser login (default)' }, { id: 'device_code', label: 'Device code login (headless)' }] }))
      interaction.notify({ type: 'device_code', userCode: 'ABCD-1234', verificationUri: 'https://auth.example/device', expiresInSeconds: 900 })
      await approve.promise
      return { type: 'oauth', access: token('ryan@example.com'), refresh: 'r1', expires: Date.now() + 3600_000 }
    },
    refresh: () => { throw new Error('not expected') },
  }
  const credentials = memoryCredentials()
  const announced: string[] = []
  const signIns = createSignIns({ flow: async () => flow, credentials, catalog: async () => TEST_CATALOG, policies: async () => TEST_POLICIES, changed: (provider) => announced.push(provider) })

  await signIns.start('openai')
  await settled(async () => (await signIns.status('openai')).login?.phase === 'waiting')
  const waiting = await signIns.status('openai')
  assert(waiting.login?.userCode === 'ABCD-1234' && waiting.login.verificationUri === 'https://auth.example/device' && !waiting.signedIn)
  assert(waiting.login.expiresAt! > Date.now() + 800_000, 'the code\'s expiry is shown')
  assert(announced.join() === 'openai', 'showing the code is announced, so the UI follows without polling')
  assert(prompts.join() === 'device_code', 'the headless option was chosen')
  assert((await signIns.start('openai')).login?.startedAt === waiting.login.startedAt, 'starting again joins the running sign-in')

  approve.resolve()
  await settled(async () => (await signIns.status('openai')).login?.phase === 'done')
  const done = await signIns.status('openai')
  assert(done.signedIn && done.account === 'ryan@example.com', JSON.stringify(done))
  assert(announced.join() === 'openai,openai', 'finishing is announced')
  assert(JSON.stringify(done).indexOf('r1') === -1 && !JSON.stringify(done).includes(credentials.saved.get('openai')!.access), 'the status never carries tokens')
  assert(await signIns.accessToken('openai') === credentials.saved.get('openai')!.access)
})

test('cancelling a sign-in stores nothing; signing out forgets the account', async () => {
  const flow: SignInFlow = {
    login: (interaction) => new Promise((_, reject) => {
      interaction.notify({ type: 'device_code', userCode: 'WXYZ', verificationUri: 'https://auth.example/device' })
      interaction.signal.addEventListener('abort', () => reject(new Error('Login cancelled')))
    }),
    refresh: () => { throw new Error('not expected') },
  }
  const credentials = memoryCredentials()
  const signIns = createSignIns({ flow: async () => flow, credentials, catalog: async () => TEST_CATALOG, policies: async () => TEST_POLICIES })
  await signIns.start('xai')
  await settled(async () => (await signIns.status('xai')).login?.phase === 'waiting')
  signIns.cancel('xai')
  await settled(async () => (await signIns.status('xai')).login?.phase === 'cancelled')
  assert(!credentials.saved.has('xai'))

  credentials.saved.set('xai', { type: 'oauth', access: 'a', refresh: 'r', expires: Date.now() + 3600_000 })
  await signIns.signOut('xai')
  assert(!(await signIns.status('xai')).signedIn && !credentials.saved.has('xai'))
  let failed = ''
  await signIns.accessToken('xai').catch((error) => { failed = error.message })
  assert(failed.includes('Sign in to xAI'), failed)
})

test('an expiring token is renewed once, however many requests need it at the same time', async () => {
  let refreshes = 0
  const flow: SignInFlow = {
    login: () => { throw new Error('not expected') },
    refresh: async (credential) => {
      refreshes++
      await new Promise((done) => setTimeout(done, 30))
      return { ...credential, type: 'oauth', access: 'fresh-access', refresh: 'r2', expires: Date.now() + 3600_000 }
    },
  }
  const credentials = memoryCredentials()
  credentials.saved.set('xai', { type: 'oauth', access: 'old-access', refresh: 'r1', expires: Date.now() + 10_000 })
  const signIns = createSignIns({ flow: async () => flow, credentials, catalog: async () => TEST_CATALOG, policies: async () => TEST_POLICIES })
  const tokens = await Promise.all([1, 2, 3].map(() => signIns.accessToken('xai')))
  assert(tokens.every((value) => value === 'fresh-access') && refreshes === 1, `${refreshes} refreshes`)
  assert(credentials.saved.get('xai')?.refresh === 'r2', 'the rotated refresh token is kept')

  const failing = createSignIns({ flow: async () => ({ ...flow, refresh: async () => { throw new Error('invalid_grant') } }), credentials, catalog: async () => TEST_CATALOG, policies: async () => TEST_POLICIES })
  credentials.saved.set('xai', { type: 'oauth', access: 'x', refresh: 'r', expires: Date.now() - 1 })
  let message = ''
  await failing.accessToken('xai').catch((error) => { message = error.message })
  assert(message.includes('invalid_grant') && message.includes('Sign in again'), message)
})

test('signed in to ChatGPT, models come from the catalog; otherwise from the provider listing', async () => {
  const listed: string[] = []
  const proxy = { listModels: async (provider: string) => { listed.push(provider); return [{ id: 'listed-model' }] } } as unknown as AiProxyClient
  const settings = (auth: 'api-key' | 'sign-in'): AppSettings => {
    const value = structuredClone(TEST_APP_SETTINGS)
    value.providers.openai.auth = auth
    value.providers.xai.auth = auth
    return value
  }
  const catalog = await providerModels('openai', { catalog: async () => TEST_CATALOG, settings: async () => settings('sign-in'), proxy })
  assert(catalog.length > 0 && catalog.every((model) => model.id && (model.context_length ?? 0) > 0) && listed.length === 0, JSON.stringify(catalog.slice(0, 2)))
  assert((await providerModels('openai', { catalog: async () => TEST_CATALOG, settings: async () => settings('api-key'), proxy }))[0].id === 'listed-model')
  assert((await providerModels('xai', { catalog: async () => TEST_CATALOG, settings: async () => settings('sign-in'), proxy }))[0].id === 'listed-model', 'xAI lists its models with the signed-in token')
})
