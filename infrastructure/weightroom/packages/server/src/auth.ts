import { mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { timingSafeEqual } from 'node:crypto'
import { loginCode } from './access.ts'

/**
 * Access to the API: a bearer token (`<home>/state/api.token`, created on first
 * start, mode 0600) for programs, and a session cookie holding the same token
 * for the browser UI (set by `/auth?token=…`, HttpOnly, SameSite=Strict).
 * Two guards against a web page in the user's browser driving the API:
 * the Host must be a loopback name (or an allowed name, e.g. the service's name
 * on a compose network), and cookie-authenticated writes need a same-origin Origin.
 */
export const SESSION_COOKIE = 'weightroom_session'

export async function ensureToken(stateDir: string): Promise<string> {
  const path = `${stateDir}/api.token`
  try {
    return (await readFile(path, 'utf8')).trim()
  } catch (error) {
    if (!((error as NodeJS.ErrnoException)?.code === 'ENOENT')) throw error
  }
  await mkdir(stateDir, { recursive: true, mode: 0o700 })
  const bytes = crypto.getRandomValues(new Uint8Array(32))
  const token = btoa(String.fromCharCode(...bytes)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
  const temporary = `${path}.${crypto.randomUUID()}.tmp`
  await writeFile(temporary, `${token}\n`, { encoding: 'utf8',  mode: 0o600  })
  await rename(temporary, path)
  return token
}

export function tokensEqual(given: string | null | undefined, token: string): boolean {
  if (!given) return false
  const a = new TextEncoder().encode(given)
  const b = new TextEncoder().encode(token)
  return a.length === b.length && timingSafeEqual(a, b)
}

const LOOPBACK = new Set(['localhost', '127.0.0.1', '[::1]', '::1'])

/** Loopback names, `*.localhost` (always this machine, RFC 6761 — e.g. `aistudio.localhost` behind Traefik), or allowed names. */
export function hostAllowed(hostHeader: string | null, extra: string[]): boolean {
  if (!hostHeader) return false
  const host = (hostHeader.startsWith('[') ? hostHeader.slice(0, hostHeader.indexOf(']') + 1) : hostHeader.split(':')[0]).toLowerCase()
  return LOOPBACK.has(host) || host.endsWith('.localhost') || extra.includes(host)
}

/**
 * The path prefix a reverse proxy serves us under (Traefik's StripPrefix sets X-Forwarded-Prefix,
 * e.g. `/weightroom`), validated; '' when served at the root. Used for the session cookie's path
 * and nothing that grants access.
 */
export function forwardedPrefix(header: string | null | undefined): string {
  const value = header?.trim() ?? ''
  return /^(\/(?!\.{1,2}(\/|$))[A-Za-z0-9._~-]+)+$/.test(value) ? value : ''
}

/** For cookie-authenticated writes: the Origin must be this server (same host header) or explicitly allowed. */
export function originAllowed(origin: string | null, hostHeader: string | null, allowed: string[]): boolean {
  if (!origin) return false
  if (allowed.includes(origin)) return true
  try {
    return new URL(origin).host === hostHeader
  } catch {
    return false
  }
}

/**
 * Single-use browser login codes: `<issued-at ms>.<hmac(token, issued-at)>`, valid for five
 * minutes and once. `weightroom ui` prints a link with one, so the long-lived token never lands
 * in browser history or a URL bar.
 */
export const LOGIN_CODE_TTL_MS = 5 * 60 * 1000

export { loginCode }

export function createLoginCodes(token: string) {
  const used = new Map<string, number>()
  return {
    redeem(code: string | null | undefined, now = Date.now()): boolean {
      if (!code) return false
      for (const [key, at] of used) if (now - at > LOGIN_CODE_TTL_MS) used.delete(key)
      const issuedAt = Number(code.split('.')[0])
      if (!Number.isFinite(issuedAt) || issuedAt > now + 30_000 || now - issuedAt > LOGIN_CODE_TTL_MS) return false
      if (!tokensEqual(code, loginCode(token, issuedAt)) || used.has(code)) return false
      used.set(code, issuedAt)
      return true
    },
  }
}
