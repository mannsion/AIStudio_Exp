import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import {
  cookieValue, deletePassword, PASSWORD_FILE, passwordMatches, readPassword, tokenUnlocks, unlockCookie, unlockToken, writePassword,
} from '../../src/server/workspaces/password.ts'

/** A workspace's optional password: the hash file in its folder, and the unlock tokens made from it. */

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function assertEquals(actual: unknown, expected: unknown) {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) throw new Error(`Expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`)
}

async function workspaceFolder() {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-password-'))
  return { root, store: createDiskFileStore(root), [Symbol.asyncDispose]: () => rm(root, { recursive: true, force: true }) }
}

test('a password is a hash file in the workspace folder; deleting the file removes it', async () => {
  await using folder = await workspaceFolder()
  assertEquals(await readPassword(folder.store), { kind: 'none' })
  const record = await writePassword(folder.store, 'open sesame')
  const text = await readFile(`${folder.root}/${PASSWORD_FILE}`, 'utf8')
  assert(!text.includes('open sesame'), 'only the hash is stored')
  const read = await readPassword(folder.store)
  assert(read.kind === 'set' && read.record.hash === record.hash)
  assert(await passwordMatches(record, 'open sesame'))
  assert(!await passwordMatches(record, 'open sesame!'))
  await deletePassword(folder.store)
  assertEquals(await readPassword(folder.store), { kind: 'none' })
})

test('a damaged password file keeps the workspace locked; a short password is refused', async () => {
  await using folder = await workspaceFolder()
  await writeFile(`${folder.root}/${PASSWORD_FILE}`, '{"algorithm":"none"}', 'utf8')
  assertEquals(await readPassword(folder.store), { kind: 'damaged' })
  let refused = false
  try { await writePassword(folder.store, 'abc') } catch { refused = true }
  assert(refused, 'a password of fewer than four characters is refused')
})

test('an unlock token opens its own workspace only, and a new password ends it', async () => {
  await using folder = await workspaceFolder()
  const record = await writePassword(folder.store, 'first password')
  const token = await unlockToken('ws-1', record)
  assert(await tokenUnlocks(token, 'ws-1', record))
  assert(!await tokenUnlocks(token, 'ws-2', record), 'another workspace')
  assert(!await tokenUnlocks(`${token.slice(0, -2)}xx`, 'ws-1', record), 'a changed signature')
  assert(!await tokenUnlocks(undefined, 'ws-1', record) && !await tokenUnlocks('', 'ws-1', record))
  const changed = await writePassword(folder.store, 'second password')
  assert(!await tokenUnlocks(token, 'ws-1', changed), 'tokens made before the password changed no longer unlock')
})

test('the unlock cookie is read from the request header by its workspace name', () => {
  const name = unlockCookie('01a13c46-c2ec-7726-bcf4-1f0adc9c2ebf')
  assertEquals(cookieValue(`a=1; ${name}=abc.def.ghi; b=2`, name), 'abc.def.ghi')
  assertEquals(cookieValue('a=1', name), undefined)
  assertEquals(cookieValue(null, name), undefined)
})
