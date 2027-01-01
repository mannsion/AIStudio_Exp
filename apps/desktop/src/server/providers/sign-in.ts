import type { OAuthAuth, OAuthCredential } from '@earendil-works/pi-ai'
import { getProvider, type ProviderDefinition } from '../../lib/providers'
import type { SignInLogin, SignInStatus } from '../../lib/providers/types'
import { processSingleton } from '../process-singleton'
import { publish } from '../events/bus'
import type { AppCatalog } from '../../lib/catalog/schema'
import type { AppPolicies } from '../../lib/policies/schema'
import { readCatalog } from '../catalog/store'
import { readPolicies } from '../policies/store'

/**
 * Signing in to a provider with its account instead of an API key (xAI:
 * SuperGrok / X Premium; OpenAI: ChatGPT Plus/Pro). The flows come from pi-ai
 * and run as device-code logins, so they work headless: the user opens a link
 * on any device and enters the code shown in Settings › AI Providers. The
 * credential (access + refresh token) is kept in the global private secrets next to
 * the API keys and refreshed shortly before it expires; the UI never sees it.
 */
export type SignInFlow = Pick<OAuthAuth, 'login' | 'refresh'>
export type CredentialStore = {
  read(provider: string): Promise<OAuthCredential | null>
  write(provider: string, credential: OAuthCredential): Promise<void>
  clear(provider: string): Promise<void>
}

type Login = {
  state: SignInLogin
  controller: AbortController
}

/** Refresh this long before the reported expiry (the flows already subtract a margin). */

export function signInSecretId(providerId: string): string {
  return `providers.${providerId}.oauth`
}

/** The account a token belongs to, when its claims say (OpenAI puts the e-mail in a profile claim). */
function accountOf(access: string): string | null {
  try {
    const payload = JSON.parse(atob(access.split('.')[1].replace(/-/g, '+').replace(/_/g, '/'))) as Record<string, unknown>
    const profile = payload['https://api.openai.com/profile'] as { email?: unknown } | undefined
    const email = payload.email ?? profile?.email
    return typeof email === 'string' && email ? email : null
  } catch {
    return null
  }
}

/** The device-code option of a flow that asks how to sign in (OpenAI offers browser or device code). */
function headlessChoice(options: readonly { id: string; label: string }[]): string {
  const choice = options.find((option) => /device|headless/i.test(`${option.id} ${option.label}`))
  if (!choice) throw new Error('This provider has no sign-in that works without a local browser.')
  return choice.id
}

/** Sign-ins in progress and refreshes running; kept per process so a hot reload does not lose a login. */
export type SignInState = { logins: Map<string, Login>; refreshing: Map<string, Promise<OAuthCredential>> }

export function createSignIns(
  deps: {
    flow: (definition: ProviderDefinition) => Promise<SignInFlow>; credentials: CredentialStore; catalog: () => Promise<AppCatalog>; policies: () => Promise<AppPolicies>
    /** A provider's sign-in changed: its login moved on, or its credential was stored or cleared. */
    changed?: (providerId: string) => void
  },
  { logins, refreshing }: SignInState = { logins: new Map(), refreshing: new Map() },
) {
  async function definitionOf(providerId: string): Promise<ProviderDefinition> {
    const definition = getProvider(providerId, await deps.catalog())
    if (!definition?.signIn) throw new Error(`${definition?.label ?? providerId} has no account sign-in.`)
    return definition
  }

  async function status(providerId: string): Promise<SignInStatus> {
    await definitionOf(providerId)
    const credential = await deps.credentials.read(providerId)
    return {
      signedIn: Boolean(credential),
      account: credential ? accountOf(credential.access) : null,
      expiresAt: credential?.expires ?? null,
      login: logins.get(providerId)?.state ?? null,
    }
  }

  const changed = (providerId: string) => deps.changed?.(providerId)

  /** Start a device-code sign-in (or return the one running); every step of it is announced through `changed`. */
  async function start(providerId: string): Promise<SignInStatus> {
    const definition = await definitionOf(providerId)
    const running = logins.get(providerId)
    if (running && (running.state.phase === 'starting' || running.state.phase === 'waiting')) return await status(providerId)
    const login: Login = { state: { phase: 'starting', userCode: null, verificationUri: null, expiresAt: null, message: null, error: null, startedAt: Date.now() }, controller: new AbortController() }
    logins.set(providerId, login)
    const signal = login.controller.signal
    void (async () => {
      try {
        const flow = await deps.flow(definition)
        const credential = await flow.login({
          signal,
          prompt: async (prompt) => {
            if (prompt.type === 'select') return headlessChoice(prompt.options)
            throw new Error('This sign-in needs a step AIStudio cannot show here.')
          },
          notify: (event) => {
            if (event.type === 'device_code') {
              login.state = {
                ...login.state, phase: 'waiting', userCode: event.userCode, verificationUri: event.verificationUri,
                expiresAt: event.expiresInSeconds ? Date.now() + event.expiresInSeconds * 1000 : null,
              }
            } else if (event.type === 'progress' || event.type === 'info') {
              login.state = { ...login.state, message: event.message }
            }
            changed(providerId)
          },
        })
        signal.throwIfAborted()
        await deps.credentials.write(providerId, credential)
        login.state = { ...login.state, phase: 'done', message: null }
      } catch (error) {
        login.state = signal.aborted
          ? { ...login.state, phase: 'cancelled' }
          : { ...login.state, phase: 'failed', error: error instanceof Error ? error.message : String(error) }
      }
      changed(providerId)
    })()
    return await status(providerId)
  }

  function cancel(providerId: string) {
    logins.get(providerId)?.controller.abort()
  }

  async function signOut(providerId: string) {
    await definitionOf(providerId)
    cancel(providerId)
    logins.delete(providerId)
    await deps.credentials.clear(providerId)
    changed(providerId)
  }

  /**
   * A valid access token for requests, refreshed when it is about to expire.
   * Concurrent callers share one refresh: refresh tokens may rotate, so two
   * refreshes at once would sign the user out.
   */
  async function accessToken(providerId: string): Promise<string> {
    const definition = await definitionOf(providerId)
    const policies = await deps.policies()
    const credential = await deps.credentials.read(providerId)
    if (!credential) throw new Error(`Sign in to ${definition.label} in Settings › AI Providers, or switch it to an API key.`)
    if (credential.expires - policies.requests.providerRefreshEarlyMs > Date.now()) return credential.access
    let pending = refreshing.get(providerId)
    if (!pending) {
      pending = (async () => {
        try {
          const flow = await deps.flow(definition)
          const next = await flow.refresh(credential, AbortSignal.timeout(policies.requests.providerRefreshMs))
          await deps.credentials.write(providerId, next)
          changed(providerId)
          return next
        } catch (error) {
          throw new Error(`${definition.label} sign-in expired and could not be renewed (${error instanceof Error ? error.message : String(error)}). Sign in again in Settings › AI Providers.`)
        } finally {
          refreshing.delete(providerId)
        }
      })()
      refreshing.set(providerId, pending)
    }
    return (await pending).access
  }

  return { status, start, cancel, signOut, accessToken }
}

export type SignIns = ReturnType<typeof createSignIns>

/** pi-ai's account sign-in flow for a provider (loaded on first use). */
async function piFlow(definition: ProviderDefinition): Promise<SignInFlow> {
  const flow = definition.signIn!.flow
  const provider = flow === 'xai'
    ? (await import('@earendil-works/pi-ai/providers/xai')).xaiProvider()
    : (await import('@earendil-works/pi-ai/providers/openai-codex')).openaiCodexProvider()
  if (!provider.auth.oauth) throw new Error(`${definition.label} sign-in is not available.`)
  return provider.auth.oauth
}

/** Credentials as JSON strings in the global private secrets document. */
const secretCredentials: CredentialStore = {
  async read(provider) {
    const { readStore } = await import('../../lib/secrets-store')
    const raw = (await readStore()).secrets[signInSecretId(provider)]
    if (!raw) return null
    try {
      const value = JSON.parse(raw) as OAuthCredential
      return typeof value.access === 'string' && typeof value.refresh === 'string' && typeof value.expires === 'number' ? value : null
    } catch {
      return null
    }
  },
  async write(provider, credential) {
    const { updateStore } = await import('../../lib/secrets-store')
    await updateStore((store) => ({ ...store, secrets: { ...store.secrets, [signInSecretId(provider)]: JSON.stringify(credential) } }))
  },
  async clear(provider) {
    const { updateStore } = await import('../../lib/secrets-store')
    await updateStore((store) => {
      const secrets = { ...store.secrets }
      delete secrets[signInSecretId(provider)]
      return { ...store, secrets }
    })
  },
}

export const signIns = createSignIns({ flow: piFlow, credentials: secretCredentials, catalog: readCatalog, policies: readPolicies, changed: (providerId) => publish('global', 'signin.changed', { providerId }) }, processSingleton('provider-sign-ins', (): SignInState => ({ logins: new Map(), refreshing: new Map() })))
