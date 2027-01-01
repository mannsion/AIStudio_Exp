import { validateSecretId, validateSecretValue } from './secrets/validation'
import { createFiles, type FileChange, type FileStore } from '../server/storage/file-store'
import { storage } from '../server/storage/service'
import { desktopBootstrap } from './policies/bootstrap'

export const SECRETS_FILE = 'private/secrets.json'

export type SecretFile = {
  $schema: 'aistudio.secrets/v1'
  version: number
  secrets: Record<string, string>
}

const MAX_SECRETS_BYTES = desktopBootstrap.secrets.bytes

function parseStore(value: unknown): SecretFile {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Invalid secrets file.')
  const parsed = value as Partial<SecretFile>
  if (parsed.$schema !== 'aistudio.secrets/v1' || parsed.version !== 1 || !parsed.secrets || typeof parsed.secrets !== 'object' || Array.isArray(parsed.secrets)) {
    throw new Error('Invalid secrets file.')
  }
  const entries = Object.entries(parsed.secrets)
  if (entries.length > desktopBootstrap.secrets.entries) throw new Error('The secrets file exceeds its entry limit.')
  const secrets = Object.fromEntries(entries.map(([id, secret]) => [validateSecretId(id), validateSecretValue(secret)]))
  return { $schema: 'aistudio.secrets/v1', version: 1, secrets }
}

export async function readSecretFile(store: Pick<FileStore, 'read'>): Promise<SecretFile> {
    const bytes = await store.read(SECRETS_FILE, MAX_SECRETS_BYTES)
    if (!bytes) return { $schema: 'aistudio.secrets/v1', version: 1, secrets: {} }
    try {
      return parseStore(JSON.parse(new TextDecoder().decode(bytes)))
    } catch {
      // JSON parser diagnostics may contain key material. Never expose them.
      throw new Error('Cannot read the secrets file. Repair or restore it before updating credentials.')
    }
}

/** Prepare a private-file change for an atomic settings + credential transaction. */
export async function prepareSecretChanges(store: Pick<FileStore, 'read'>, changes: Readonly<Record<string, string | null>>): Promise<FileChange> {
  const next = await readSecretFile(store)
  for (const [id, value] of Object.entries(changes)) {
    validateSecretId(id)
    if (value === null || !value.trim()) delete next.secrets[id]
    else next.secrets[id] = validateSecretValue(value).trim()
  }
  const bytes = new TextEncoder().encode(`${JSON.stringify(parseStore(next), null, 2)}\n`)
  if (bytes.byteLength > MAX_SECRETS_BYTES) throw new Error('The credential store exceeds its configured size limit.')
  return { path: SECRETS_FILE, bytes, type: 'application/json', maxBytes: MAX_SECRETS_BYTES }
}

export async function prepareSecretChange(store: Pick<FileStore, 'read'>, id: string, value: string | null): Promise<FileChange> {
  return prepareSecretChanges(store, { [id]: value })
}

export function createSecretStore(source: FileStore | (() => FileStore)) {
  const files = () => createFiles(typeof source === 'function' ? source() : source)

  return {
    read: () => { const store = files(); return store.serial(() => readSecretFile(store.store)) },
    update: (mutate: (store: SecretFile) => SecretFile | Promise<SecretFile>) => {
      const store = files()
      return store.serial(async () => {
        const updated = parseStore(await mutate(await readSecretFile(store.store)))
        await store.writeJson(SECRETS_FILE, updated, MAX_SECRETS_BYTES)
        return updated
      })
    },
  }
}

const store = createSecretStore(() => storage.globalStore())
export const readStore = store.read
export const updateStore = store.update

export function maskSecret(value: string) {
  return value ? `••••••••${value.slice(-4)}` : ''
}

export async function readSecret(id: string): Promise<string | undefined> {
  validateSecretId(id)
  const store = await readStore()
  return store.secrets[id]
}
