import { tmpdir } from 'node:os'
import { test } from 'bun:test'
import { join } from 'node:path'
import { mkdir, mkdtemp, readFile, readdir, rm, stat, symlink, writeFile } from 'node:fs/promises'
import { createSecretStore, SECRETS_FILE } from '../../src/lib/secrets-store.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
async function rejects(operation: () => Promise<unknown>): Promise<Error> {
  try { await operation() } catch (error) {
    assert(error instanceof Error)
    return error
  }
  throw new Error('Expected operation to reject')
}
async function fixture(run: (store: ReturnType<typeof createSecretStore>, file: string, root: string) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-secrets-test-'))
  const file = join(root, SECRETS_FILE)
  await mkdir(join(root, 'private'))
  try { await run(createSecretStore(createDiskFileStore(root)), file, root) } finally { await rm(root, { recursive: true, force: true }) }
}

test('concurrent credential mutations preserve independent keys across store instances', () => fixture(async (store, file, root) => {
  const other = createSecretStore(createDiskFileStore(root))
  await Promise.all([
    store.update((current) => { current.secrets['providers.first.apiKey'] = 'fixture-first'; return current }),
    other.update((current) => { current.secrets['providers.second.apiKey'] = 'fixture-second'; return current }),
  ])
  const saved = await store.read()
  assert(saved.secrets['providers.first.apiKey'] === 'fixture-first')
  assert(saved.secrets['providers.second.apiKey'] === 'fixture-second')
  await store.update((current) => { delete current.secrets['providers.first.apiKey']; return current })
  assert((await other.read()).secrets['providers.second.apiKey'] === 'fixture-second')
  assert((await readdir(join(root, 'private'))).length === 1, 'Atomic temporary files must be removed')
  if ((process.platform === 'win32' ? 'windows' : process.platform) !== 'windows') assert(((await stat(file)).mode & 0o777) === 0o600)
}))

test('corrupt secrets fail visibly without disclosing or overwriting key material', () => fixture(async (store, file) => {
  const damaged = '{"version":1,"secrets":{"provider":"fixture-sensitive-key"}'
  await writeFile(file, damaged)
  const readError = await rejects(() => store.read())
  const saveError = await rejects(() => store.update((current) => current))
  assert(!readError.message.includes('fixture-sensitive-key') && !saveError.message.includes('fixture-sensitive-key'))
  assert(await readFile(file, 'utf8') === damaged)
}))

test('invalid secret schema and reserved identifiers cannot replace a valid store', () => fixture(async (store, file) => {
  await store.update((current) => { current.secrets['provider.apiKey'] = 'fixture-key'; return current })
  const saved = await readFile(file, 'utf8')
  await rejects(() => store.update((current) => ({ ...current, version: 2 })))
  await rejects(() => store.update((current) => ({ ...current, secrets: JSON.parse('{"__proto__":"fixture-key"}') })))
  await rejects(() => store.update((current) => ({ ...current, secrets: { 'provider.apiKey': 'x'.repeat(16385) } })))
  assert(await readFile(file, 'utf8') === saved)
}))

test.skipIf((process.platform === 'win32' ? 'windows' : process.platform) === 'windows')('a symlinked secrets file cannot read or replace an external credential store', () => fixture(async (store, file, root) => {
    const target = join(root, 'external.json')
    const original = '{"version":1,"secrets":{"provider.apiKey":"fixture-key"}}'
    await writeFile(target, original)
    await symlink(target, file)
    await rejects(() => store.read())
    await rejects(() => store.update((current) => current))
    assert(await readFile(target, 'utf8') === original)
  }))
