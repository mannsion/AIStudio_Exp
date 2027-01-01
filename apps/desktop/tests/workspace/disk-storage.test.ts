import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm, stat } from 'node:fs/promises'
import { test } from 'bun:test'
import { testWorkspaceConfiguration } from '../support/settings.ts'
import { QWEN_ENGINE } from '../support/agent-docs.ts'
import { createImageSessionStore } from '../../src/plugins/image-edit/make/server/session-store.ts'
import { createDiskFileStore, createFiles } from '../../src/server/storage/file-store.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

/** A disk FileStore on a temporary workspace folder. */
async function withWorkspace(run: (store: ReturnType<typeof createDiskFileStore>, dir: string) => Promise<void>) {
  const dir = await mkdtemp(join(tmpdir(), 'aistudio-workspace-'))
  try { await run(createDiskFileStore(dir), dir) } finally { await rm(dir, { recursive: true, force: true }) }
}

test('Make sessions live as plain files in a workspace folder and delete with their directory', () => withWorkspace(async (store, dir) => {
  const sessions = createImageSessionStore(store, () => {}, testWorkspaceConfiguration)
  const session = await sessions.create({ name: 'Mira', engine: QWEN_ENGINE })
  assert((await stat(`${dir}/scratch/images/${session.id}/session.json`)).isFile(), 'the session document is a plain file in the layout')

  const reopened = createImageSessionStore(createDiskFileStore(dir), () => {}, testWorkspaceConfiguration)
  assert((await reopened.get(session.id))?.name === 'Mira', 'a fresh store on the same folder sees the session')

  assert(await createFiles(store).remove(`scratch/images/${session.id}`, true) >= 1)
  assert(!(await createImageSessionStore(createDiskFileStore(dir), () => {}, testWorkspaceConfiguration).get(session.id)), 'it is gone with its directory')
}))
