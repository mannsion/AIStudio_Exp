import { processSingleton } from '../process-singleton'
import { createFiles, type FileStore } from '../storage/file-store'

/**
 * A workspace's optional password. It is a gate, nothing is encrypted: the salted PBKDF2 hash lives in the workspace folder
 * as `aistudio.password`, and deleting that file removes the password. Opening a workspace that has one takes the password and
 * gives the browser an unlock cookie holding a JWT (HS256) for that workspace, signed with a key made from the stored hash,
 * so a changed or deleted password ends every unlock at once. The cookie lasts until the user locks the workspace, leaves
 * it or switches to another one (session.ts); without it a tab cannot open the workspace or reach it through AIStudio's API.
 */

export const PASSWORD_FILE = 'aistudio.password'
export const PASSWORD_MIN_CHARS = 4
const FILE_BYTES = 4096
const ITERATIONS = 600_000
/** A workspace's password file is read again after this long, so one deleted or added by hand counts without a restart. */
const RECHECK_MS = 2000

export type PasswordRecord = { algorithm: 'PBKDF2-SHA256'; iterations: number; salt: string; hash: string }
/** `damaged`: the file is there but cannot be read as a password, so nothing opens the workspace until it is deleted. */
export type PasswordState = { kind: 'none' } | { kind: 'set'; record: PasswordRecord } | { kind: 'damaged' }

const encoder = new TextEncoder()

function encode(bytes: Uint8Array): string {
  let binary = ''
  for (const byte of bytes) binary += String.fromCharCode(byte)
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
}

function decode(text: string): Uint8Array {
  const base64 = text.replace(/-/g, '+').replace(/_/g, '/')
  return Uint8Array.from(atob(base64 + '='.repeat((4 - base64.length % 4) % 4)), (char) => char.charCodeAt(0))
}

async function derive(password: string, salt: Uint8Array, iterations: number): Promise<Uint8Array> {
  const key = await crypto.subtle.importKey('raw', encoder.encode(password), 'PBKDF2', false, ['deriveBits'])
  return new Uint8Array(await crypto.subtle.deriveBits({ name: 'PBKDF2', hash: 'SHA-256', salt: salt as BufferSource, iterations }, key, 256))
}

function sameBytes(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false
  let difference = 0
  for (let index = 0; index < a.length; index++) difference |= a[index]! ^ b[index]!
  return difference === 0
}

function recordOf(value: unknown): PasswordRecord | null {
  if (!value || typeof value !== 'object') return null
  const { algorithm, iterations, salt, hash } = value as Record<string, unknown>
  if (algorithm !== 'PBKDF2-SHA256' || typeof iterations !== 'number' || !Number.isInteger(iterations) || iterations < 1) return null
  if (typeof salt !== 'string' || typeof hash !== 'string' || !/^[\w-]{16,}$/.test(salt) || !/^[\w-]{40,}$/.test(hash)) return null
  return { algorithm, iterations, salt, hash }
}

export async function readPassword(store: FileStore): Promise<PasswordState> {
  let value: unknown
  try { value = await createFiles(store).readJson(PASSWORD_FILE, FILE_BYTES) } catch { return { kind: 'damaged' } }
  if (value === null) return { kind: 'none' }
  const record = recordOf(value)
  return record ? { kind: 'set', record } : { kind: 'damaged' }
}

/** Writes a new password's hash (replacing any), and returns it. */
export async function writePassword(store: FileStore, password: string): Promise<PasswordRecord> {
  if (password.length < PASSWORD_MIN_CHARS) throw new Error(`A workspace password needs at least ${PASSWORD_MIN_CHARS} characters.`)
  const salt = crypto.getRandomValues(new Uint8Array(16))
  const record: PasswordRecord = { algorithm: 'PBKDF2-SHA256', iterations: ITERATIONS, salt: encode(salt), hash: encode(await derive(password, salt, ITERATIONS)) }
  await createFiles(store).writeJson(PASSWORD_FILE, record, FILE_BYTES)
  return record
}

export async function deletePassword(store: FileStore): Promise<void> {
  await createFiles(store).remove(PASSWORD_FILE)
}

export async function passwordMatches(record: PasswordRecord, password: string): Promise<boolean> {
  return sameBytes(await derive(password, decode(record.salt), record.iterations), decode(record.hash))
}

const cache = processSingleton('workspaces.passwords', () => new Map<string, { state: PasswordState; at: number }>())

/** A workspace's password as its file says, read again once `RECHECK_MS` old. */
export async function passwordOf(storeId: string, store: () => FileStore): Promise<PasswordState> {
  const cached = cache.get(storeId)
  if (cached && Date.now() - cached.at < RECHECK_MS) return cached.state
  const state = await readPassword(store())
  cache.set(storeId, { state, at: Date.now() })
  return state
}

/** After the app changed a workspace's password file: the next look reads it again. */
export function forgetPassword(storeId: string) {
  cache.delete(storeId)
}

// --- unlock tokens -----------------------------------------------------------------------------------------------------

const HEADER = encode(encoder.encode(JSON.stringify({ alg: 'HS256', typ: 'JWT' })))

/** The HMAC key of a workspace's unlock tokens: made from its stored hash, so a new or removed password ends every token. */
async function signingKey(record: PasswordRecord): Promise<CryptoKey> {
  const material = await crypto.subtle.digest('SHA-256', encoder.encode(`aistudio-unlock.${record.salt}.${record.hash}`))
  return await crypto.subtle.importKey('raw', material, { name: 'HMAC', hash: 'SHA-256' }, false, ['sign', 'verify'])
}

/** A JWT that unlocks `workspaceId` (no expiry: it lasts until the cookie holding it goes). */
export async function unlockToken(workspaceId: string, record: PasswordRecord): Promise<string> {
  const body = `${HEADER}.${encode(encoder.encode(JSON.stringify({ ws: workspaceId, iat: Math.floor(Date.now() / 1000) })))}`
  const signature = new Uint8Array(await crypto.subtle.sign('HMAC', await signingKey(record), encoder.encode(body)))
  return `${body}.${encode(signature)}`
}

export async function tokenUnlocks(token: string | null | undefined, workspaceId: string, record: PasswordRecord): Promise<boolean> {
  const parts = token?.split('.') ?? []
  if (parts.length !== 3 || parts[0] !== HEADER) return false
  try {
    const claims = JSON.parse(new TextDecoder().decode(decode(parts[1]!))) as { ws?: unknown }
    if (claims.ws !== workspaceId) return false
    return await crypto.subtle.verify('HMAC', await signingKey(record), decode(parts[2]!) as BufferSource, encoder.encode(`${parts[0]}.${parts[1]}`))
  } catch {
    return false
  }
}

/** The name of the cookie that holds a workspace's unlock token. */
export const unlockCookie = (workspaceId: string) => `aistudio_unlock_${workspaceId}`

/** A cookie's value from a request's `cookie` header. */
export function cookieValue(header: string | null, name: string): string | undefined {
  for (const part of (header ?? '').split(';')) {
    const at = part.indexOf('=')
    if (at > 0 && part.slice(0, at).trim() === name) {
      try { return decodeURIComponent(part.slice(at + 1).trim()) } catch { return undefined }
    }
  }
  return undefined
}
