import type { AiLogin } from './contract.ts'

/**
 * Account sign-in for an AI provider instead of an API key: OpenAI (ChatGPT Plus/Pro) and xAI (SuperGrok / X Premium),
 * both as device-code logins (RFC 8628), so they work headless: the user opens a link on any device and enters the code
 * the UI shows. The endpoints and client ids are those of the vendors' own command-line sign-ins (the same flows
 * AIStudio's providers use through pi-ai), implemented here so Weightroom needs no host app. The credential (access and
 * refresh token) is kept by the caller's store (`state/ai-secrets.json`, mode 0600), refreshed shortly before it expires
 * and never sent to the UI.
 */
export type OAuthCredential = { access: string; refresh: string; expires: number; accountId?: string }

export type SignInKind = 'openai' | 'xai'

type Device = {
  userCode: string
  verificationUri: string
  intervalSeconds?: number | undefined
  expiresInSeconds?: number | undefined
  /** waits for the user to approve, then returns the credential (none when stopped) */
  finish(signal: AbortSignal): Promise<OAuthCredential | undefined>
}

type Flow = {
  start(fetchImpl: typeof fetch, signal: AbortSignal): Promise<Device>
  refresh(fetchImpl: typeof fetch, credential: OAuthCredential, signal: AbortSignal): Promise<OAuthCredential>
}

const CANCELLED = 'Login cancelled'
const MINIMUM_INTERVAL_MS = 1000
const DEFAULT_INTERVAL_SECONDS = 5

function sleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) return reject(new Error(CANCELLED))
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    const onAbort = () => {
      clearTimeout(timer)
      reject(new Error(CANCELLED))
    }
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

type PollResult<T> = { status: 'complete'; value: T } | { status: 'pending' } | { status: 'slow_down'; intervalSeconds?: number } | { status: 'failed'; message: string }

/** Polls until approved, denied or expired; `slow_down` raises the interval (RFC 8628 §3.5). */
async function poll<T>(options: { intervalSeconds?: number; expiresInSeconds?: number; waitFirst?: boolean; signal: AbortSignal; step(): Promise<PollResult<T>> }): Promise<T> {
  const deadline = options.expiresInSeconds ? Date.now() + options.expiresInSeconds * 1000 : Number.POSITIVE_INFINITY
  let intervalMs = Math.max(MINIMUM_INTERVAL_MS, Math.floor((options.intervalSeconds ?? DEFAULT_INTERVAL_SECONDS) * 1000))
  if (options.waitFirst) await sleep(Math.min(intervalMs, Math.max(0, deadline - Date.now())), options.signal)
  while (Date.now() < deadline) {
    if (options.signal.aborted) throw new Error(CANCELLED)
    const result = await options.step()
    if (result.status === 'complete') return result.value
    if (result.status === 'failed') throw new Error(result.message)
    if (result.status === 'slow_down') {
      intervalMs = result.intervalSeconds && result.intervalSeconds > 0 ? Math.max(MINIMUM_INTERVAL_MS, Math.floor(result.intervalSeconds * 1000)) : intervalMs + 5000
    }
    const remaining = deadline - Date.now()
    if (remaining <= 0) break
    await sleep(Math.min(intervalMs, remaining), options.signal)
  }
  throw new Error('The sign-in code expired before it was approved.')
}

const isRecord = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)

async function jsonOf(response: Response): Promise<Record<string, unknown>> {
  const body = await response.json().catch(() => null)
  return isRecord(body) ? body : {}
}

function text(body: Record<string, unknown>, field: string): string {
  const value = body[field]
  if (typeof value !== 'string' || !value) throw new Error(`Unexpected sign-in response: ${field} is missing.`)
  return value
}

/** Only an https verification link is trusted: it is shown to the user to open. */
function httpsUri(raw: string): string {
  const url = new URL(raw)
  if (url.protocol !== 'https:') throw new Error('Untrusted verification link in the sign-in response.')
  return url.href
}

async function send(fetchImpl: typeof fetch, url: string, init: RequestInit, signal: AbortSignal): Promise<Response> {
  try {
    return await fetchImpl(url, { ...init, signal })
  } catch (error) {
    throw signal.aborted ? new Error(CANCELLED) : error
  }
}

const form = (fields: Record<string, string>) => ({ headers: { accept: 'application/json', 'content-type': 'application/x-www-form-urlencoded' }, body: new URLSearchParams(fields) })

// --- xAI ---------------------------------------------------------------------------------------------

const XAI_CLIENT_ID = 'b1a00492-073a-47ea-816f-4c329264a828'
const XAI_SCOPE = 'openid profile email offline_access grok-cli:access api:access'
const XAI_DEVICE_URL = 'https://auth.x.ai/oauth2/device/code'
const XAI_TOKEN_URL = 'https://auth.x.ai/oauth2/token'
/** Refresh this long before the reported expiry. */
const XAI_SKEW_MS = 5 * 60 * 1000

function xaiCredential(body: Record<string, unknown>, previousRefresh?: string): OAuthCredential {
  const refresh = body.refresh_token === undefined && previousRefresh ? previousRefresh : text(body, 'refresh_token')
  const lifetime = typeof body.expires_in === 'number' && body.expires_in > 0 ? body.expires_in : 3600
  return { access: text(body, 'access_token'), refresh, expires: Date.now() + lifetime * 1000 - XAI_SKEW_MS }
}

function failure(provider: string, action: string, status: number, body: Record<string, unknown>): Error {
  const detail = [body.error, body.error_description].filter((part) => typeof part === 'string' && part).join(': ')
  return new Error(`${provider} ${action} failed (HTTP ${status})${detail ? `: ${detail}` : ''}`)
}

const xai: Flow = {
  async start(fetchImpl, signal) {
    // `referrer` names the client to xAI's consent page, as the vendor's own sign-in sends it
    const response = await send(fetchImpl, XAI_DEVICE_URL, { method: 'POST', ...form({ client_id: XAI_CLIENT_ID, scope: XAI_SCOPE, referrer: 'pi' }) }, signal)
    const body = await jsonOf(response)
    if (!response.ok) throw failure('xAI', 'device authorization', response.status, body)
    const deviceCode = text(body, 'device_code')
    const complete = typeof body.verification_uri_complete === 'string' && body.verification_uri_complete ? httpsUri(body.verification_uri_complete) : undefined
    const intervalSeconds = typeof body.interval === 'number' && body.interval > 0 ? body.interval : undefined
    const expiresInSeconds = typeof body.expires_in === 'number' && body.expires_in > 0 ? body.expires_in : 900
    return {
      userCode: text(body, 'user_code'),
      verificationUri: complete ?? httpsUri(text(body, 'verification_uri')),
      intervalSeconds,
      expiresInSeconds,
      finish: (stop) =>
        poll({
          intervalSeconds, expiresInSeconds, waitFirst: true, signal: stop,
          async step() {
            const reply = await send(fetchImpl, XAI_TOKEN_URL, { method: 'POST', ...form({ grant_type: 'urn:ietf:params:oauth:grant-type:device_code', client_id: XAI_CLIENT_ID, device_code: deviceCode }) }, stop)
            const answer = await jsonOf(reply)
            if (reply.ok) return { status: 'complete', value: xaiCredential(answer) }
            if (answer.error === 'authorization_pending') return { status: 'pending' }
            if (answer.error === 'slow_down') return { status: 'slow_down', intervalSeconds: typeof answer.interval === 'number' ? answer.interval : undefined }
            if (answer.error === 'access_denied' || answer.error === 'authorization_denied') return { status: 'failed', message: 'xAI sign-in was denied.' }
            if (answer.error === 'expired_token') return { status: 'failed', message: 'The xAI sign-in code expired.' }
            return { status: 'failed', message: failure('xAI', 'sign-in', reply.status, answer).message }
          },
        }),
    }
  },
  async refresh(fetchImpl, credential, signal) {
    const response = await send(fetchImpl, XAI_TOKEN_URL, { method: 'POST', ...form({ grant_type: 'refresh_token', client_id: XAI_CLIENT_ID, refresh_token: credential.refresh }) }, signal)
    const body = await jsonOf(response)
    if (!response.ok) throw failure('xAI', 'token refresh', response.status, body)
    return xaiCredential(body, credential.refresh)
  },
}

// --- OpenAI (ChatGPT account) ------------------------------------------------------------------------

const OPENAI_CLIENT_ID = 'app_EMoamEEZ73f0CkXaXp7hrann'
const OPENAI_AUTH = 'https://auth.openai.com'
const OPENAI_TOKEN_URL = `${OPENAI_AUTH}/oauth/token`
const OPENAI_USERCODE_URL = `${OPENAI_AUTH}/api/accounts/deviceauth/usercode`
const OPENAI_DEVICE_TOKEN_URL = `${OPENAI_AUTH}/api/accounts/deviceauth/token`
const OPENAI_VERIFICATION_URI = `${OPENAI_AUTH}/codex/device`
const OPENAI_DEVICE_REDIRECT = `${OPENAI_AUTH}/deviceauth/callback`
const OPENAI_CODE_SECONDS = 15 * 60

/** The claims of a JWT access token, `{}` when it is not one. */
export function claimsOf(token: string): Record<string, unknown> {
  try {
    const payload = token.split('.')[1]
    return JSON.parse(atob(payload.replace(/-/g, '+').replace(/_/g, '/'))) as Record<string, unknown>
  } catch {
    return {}
  }
}

/** The account a token belongs to, when its claims say (OpenAI puts the e-mail in a profile claim). */
export function accountOf(access: string): string | null {
  const claims = claimsOf(access)
  const profile = claims['https://api.openai.com/profile']
  const email = claims.email ?? (isRecord(profile) ? profile.email : undefined)
  return typeof email === 'string' && email ? email : null
}

function openaiCredential(body: Record<string, unknown>): OAuthCredential {
  if (typeof body.access_token !== 'string' || typeof body.refresh_token !== 'string' || typeof body.expires_in !== 'number') {
    throw new Error('Unexpected OpenAI token response.')
  }
  const auth = claimsOf(body.access_token)['https://api.openai.com/auth']
  const accountId = isRecord(auth) && typeof auth.chatgpt_account_id === 'string' ? auth.chatgpt_account_id : undefined
  if (!accountId) throw new Error('The OpenAI token carries no ChatGPT account.')
  return { access: body.access_token, refresh: body.refresh_token, expires: Date.now() + body.expires_in * 1000, accountId }
}

const openai: Flow = {
  async start(fetchImpl, signal) {
    const response = await send(fetchImpl, OPENAI_USERCODE_URL, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ client_id: OPENAI_CLIENT_ID }) }, signal)
    if (!response.ok) {
      if (response.status === 404) throw new Error('OpenAI device-code sign-in is not enabled for this account or server.')
      throw new Error(`OpenAI device-code request failed (HTTP ${response.status}).`)
    }
    const body = await jsonOf(response)
    const interval = typeof body.interval === 'string' ? Number(body.interval.trim()) : body.interval
    if (typeof body.device_auth_id !== 'string' || typeof body.user_code !== 'string' || typeof interval !== 'number' || !Number.isFinite(interval) || interval < 0) {
      throw new Error('Unexpected OpenAI device-code response.')
    }
    const deviceAuthId = body.device_auth_id
    const userCode = body.user_code
    return {
      userCode,
      verificationUri: OPENAI_VERIFICATION_URI,
      intervalSeconds: interval,
      expiresInSeconds: OPENAI_CODE_SECONDS,
      async finish(stop) {
        const approved = await poll({
          intervalSeconds: interval, expiresInSeconds: OPENAI_CODE_SECONDS, signal: stop,
          async step() {
            const reply = await send(fetchImpl, OPENAI_DEVICE_TOKEN_URL, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ device_auth_id: deviceAuthId, user_code: userCode }) }, stop)
            if (reply.ok) {
              const answer = await jsonOf(reply)
              if (typeof answer.authorization_code !== 'string' || typeof answer.code_verifier !== 'string') return { status: 'failed', message: 'Unexpected OpenAI device-token response.' }
              return { status: 'complete', value: { code: answer.authorization_code, verifier: answer.code_verifier } }
            }
            if (reply.status === 403 || reply.status === 404) {
              await reply.body?.cancel().catch(() => {})
              return { status: 'pending' }
            }
            const raw = await reply.text().catch(() => '')
            let code: unknown
            try {
              const error = (JSON.parse(raw) as { error?: unknown }).error
              code = isRecord(error) ? error.code : error
            } catch { /* not JSON */ }
            if (code === 'deviceauth_authorization_pending') return { status: 'pending' }
            if (code === 'slow_down') return { status: 'slow_down' }
            return { status: 'failed', message: `OpenAI sign-in failed (HTTP ${reply.status}).` }
          },
        })
        if (!approved) return undefined
        const response = await send(fetchImpl, OPENAI_TOKEN_URL, {
          method: 'POST',
          ...form({ grant_type: 'authorization_code', client_id: OPENAI_CLIENT_ID, code: approved.code, code_verifier: approved.verifier, redirect_uri: OPENAI_DEVICE_REDIRECT }),
        }, stop)
        const body = await jsonOf(response)
        if (!response.ok) throw failure('OpenAI', 'token exchange', response.status, body)
        return openaiCredential(body)
      },
    }
  },
  async refresh(fetchImpl, credential, signal) {
    const response = await send(fetchImpl, OPENAI_TOKEN_URL, { method: 'POST', ...form({ grant_type: 'refresh_token', refresh_token: credential.refresh, client_id: OPENAI_CLIENT_ID }) }, signal)
    const body = await jsonOf(response)
    if (!response.ok) throw failure('OpenAI', 'token refresh', response.status, body)
    return openaiCredential(body)
  },
}

const FLOWS: Record<SignInKind, Flow> = { openai, xai }

export function hasSignIn(kind: string): kind is SignInKind {
  return kind === 'openai' || kind === 'xai'
}

// --- Sign-ins in progress -----------------------------------------------------------------------------

export type CredentialStore = {
  read(providerId: string): OAuthCredential | null
  write(providerId: string, credential: OAuthCredential): Promise<void>
  clear(providerId: string): Promise<void>
}

type Login = { state: AiLogin; controller: AbortController }

const REFRESH_EARLY_MS = 60_000

/** Device-code logins and token refreshes for the providers that have an account sign-in; every change is announced through `changed`. */
export function createSignIns(deps: { credentials: CredentialStore; fetch?: typeof fetch; changed: () => void }) {
  const logins = new Map<string, Login>()
  const refreshing = new Map<string, Promise<OAuthCredential>>()
  const fetchImpl: typeof fetch = deps.fetch ?? ((input, init) => globalThis.fetch(input, init))

  /** The latest login of a provider, null when none was started this run. */
  const loginOf = (providerId: string): AiLogin | null => logins.get(providerId)?.state ?? null

  /** Starts a sign-in (or returns the one running). */
  function start(providerId: string, kind: SignInKind): void {
    const running = logins.get(providerId)
    if (running && (running.state.phase === 'starting' || running.state.phase === 'waiting')) return
    const login: Login = { state: { phase: 'starting', userCode: null, verificationUri: null, expiresAt: null, message: null, error: null }, controller: new AbortController() }
    logins.set(providerId, login)
    const signal = login.controller.signal
    void (async () => {
      try {
        const device = await FLOWS[kind].start(fetchImpl, signal)
        login.state = {
          ...login.state, phase: 'waiting', userCode: device.userCode, verificationUri: device.verificationUri,
          expiresAt: device.expiresInSeconds ? Date.now() + device.expiresInSeconds * 1000 : null,
        }
        deps.changed()
        const credential = await device.finish(signal)
        signal.throwIfAborted()
        if (!credential) return
        await deps.credentials.write(providerId, credential)
        login.state = { ...login.state, phase: 'done', message: null }
      } catch (error) {
        login.state = signal.aborted
          ? { ...login.state, phase: 'cancelled' }
          : { ...login.state, phase: 'failed', error: error instanceof Error ? error.message : String(error) }
      }
      deps.changed()
    })()
    deps.changed()
  }

  /** Cancels a running sign-in; true when there was one. */
  function cancel(providerId: string): boolean {
    const login = logins.get(providerId)
    if (!login || (login.state.phase !== 'starting' && login.state.phase !== 'waiting')) return false
    login.controller.abort()
    return true
  }

  async function signOut(providerId: string): Promise<void> {
    cancel(providerId)
    logins.delete(providerId)
    await deps.credentials.clear(providerId)
    deps.changed()
  }

  /** Forgets everything about a removed provider. */
  async function forget(providerId: string): Promise<void> {
    cancel(providerId)
    logins.delete(providerId)
    refreshing.delete(providerId)
    await deps.credentials.clear(providerId)
  }

  /**
   * A valid access token for requests, refreshed when it is about to expire. Concurrent callers share one refresh:
   * refresh tokens may rotate, so two refreshes at once would sign the user out.
   */
  async function accessToken(providerId: string, kind: SignInKind): Promise<string> {
    const credential = deps.credentials.read(providerId)
    if (!credential) throw new Error('Not signed in. Sign in in Settings › AI providers, or switch the provider to an API key.')
    if (credential.expires - REFRESH_EARLY_MS > Date.now()) return credential.access
    let pending = refreshing.get(providerId)
    if (!pending) {
      pending = (async () => {
        try {
          const next = await FLOWS[kind].refresh(fetchImpl, credential, AbortSignal.timeout(30_000))
          await deps.credentials.write(providerId, next)
          deps.changed()
          return next
        } catch (error) {
          throw new Error(`The sign-in expired and could not be renewed (${error instanceof Error ? error.message : String(error)}). Sign in again in Settings › AI providers.`)
        } finally {
          refreshing.delete(providerId)
        }
      })()
      refreshing.set(providerId, pending)
    }
    return (await pending).access
  }

  return { loginOf, start, cancel, signOut, forget, accessToken }
}

export type SignIns = ReturnType<typeof createSignIns>
