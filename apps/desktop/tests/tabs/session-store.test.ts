import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { createWorkspaceTabsStore } from '../../src/server/tabs/store.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { attachSession, resetSessions } from '../../src/server/workspaces/sessions.ts'
import { TEST_POLICIES } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

async function withStore(run: (store: ReturnType<typeof createDiskFileStore>, dir: string) => Promise<void>) {
  const dir = await mkdtemp(join(tmpdir(), 'aistudio-tabs-'))
  try { await run(createDiskFileStore(dir), dir) } finally { await rm(dir, { recursive: true, force: true }) }
}

const policies = async () => TEST_POLICIES
const TABS = [{ path: '/characters', usedAt: 1 }, { path: '/images', usedAt: 2 }]

test('each tab session keeps its own tab list inside the workspace store', () => withStore(async (fileStore) => {
  resetSessions()
  let id = 'tab-a'
  const store = createWorkspaceTabsStore(fileStore, policies, () => id)
  await store.write(TABS)
  assert((await store.read()).length === 2)

  id = 'tab-b'
  assert((await store.read()).length === 0, 'a different, unattached session must not see tab-a\'s tabs')
}))

test('a session mirroring an open workspace starts from a copy of a sibling session\'s tabs', () => withStore(async (fileStore) => {
  resetSessions()
  attachSession('tab-a', 'store-1')
  attachSession('tab-b', 'store-1') // mirror of the same workspace

  let id = 'tab-a'
  const store = createWorkspaceTabsStore(fileStore, policies, () => id)
  await store.write(TABS)

  id = 'tab-b'
  const mirrored = await store.read()
  assert(mirrored.length === 2 && mirrored[0].path === '/characters', 'the mirror must start from tab-a\'s current tabs')

  // The copy is read-only until the mirror saves its own: tab-a's file is untouched.
  id = 'tab-a'
  assert((await store.read()).length === 2)
}))

test('saving in a mirror never overwrites the source session\'s own tabs', () => withStore(async (fileStore) => {
  resetSessions()
  attachSession('tab-a', 'store-1')
  attachSession('tab-b', 'store-1')
  let id = 'tab-a'
  const store = createWorkspaceTabsStore(fileStore, policies, () => id)
  await store.write(TABS)

  id = 'tab-b'
  await store.write([{ path: '/models', usedAt: 3 }])

  id = 'tab-a'
  const source = await store.read()
  assert(source.length === 2 && source[0].path === '/characters', 'tab-a keeps its own saved tabs after the mirror saves its own')
}))
