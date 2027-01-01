import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { equal, ok, rejects, throws } from 'node:assert/strict'
import { isTestMain, storage } from '../../src/server/storage/service.ts'

test('a test file is told apart from an app entry by its main module', () => {
  ok(isTestMain('file:///repo/apps/desktop/tests/agents/sessions.test.ts'))
  ok(isTestMain('file:///repo/apps/desktop/tests/ui/panel.test.tsx'))
  ok(isTestMain('file:///repo/infrastructure/conductor/tests/queue_test.ts'))
  ok(isTestMain('file:///repo/tests/a.test.ts?worker=1'))
  equal(isTestMain('npm:vite'), false)
  equal(isTestMain('file:///opt/aistudio/server/main.ts'), false)
  equal(isTestMain('file:///repo/apps/desktop/src/lib/contest.ts'), false)
  equal(isTestMain(undefined), false)
})

test('the app\'s own storage does not open in a test process', async () => {
  // this file is the main module of a test process: the service refuses unless the test names a root of its own
  const named = process.env['AISTUDIO_STORAGE_ROOT']
  delete process.env['AISTUDIO_STORAGE_ROOT']
  try {
    throws(() => storage.globalStore(), /A test reached the app's own storage/)
    await rejects(() => storage.check(), /A test reached the app's own storage/)
    await rejects(() => storage.paths(), /A test reached the app's own storage/)
  } finally {
    if (named !== undefined) (process.env['AISTUDIO_STORAGE_ROOT'] = named)
  }
})

test('a test that names a temporary root gets the service on it', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-guard-'))
  const named = process.env['AISTUDIO_STORAGE_ROOT']
  process.env['AISTUDIO_STORAGE_ROOT'] = root
  try {
    const paths = await storage.paths()
    equal(paths.root, root)
    equal(paths.rootSource, 'env')
  } finally {
    if (named === undefined) delete process.env['AISTUDIO_STORAGE_ROOT']
    else process.env['AISTUDIO_STORAGE_ROOT'] = named
    await rm(root, { recursive: true, force: true })
  }
})
