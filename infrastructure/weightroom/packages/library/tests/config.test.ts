import { tmpdir } from 'node:os'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import { loadOrCreateConfig, saveConfig } from '../src/config.ts'

test('config: the host uses live beside weightroom.json, which stays small; a host without uses leaves none', async () => {
  const home = await mkdtemp(join(tmpdir(), 'weightroom-config-'))
  try {
    const config = await loadOrCreateConfig(home, true)
    const uses = Array.from({ length: 2000 }, (_, index) => ({ by: `AIStudio · stage ${index}`, pinned: true, sha256: index.toString(16).padStart(64, '0') }))
    await saveConfig(home, { ...config, hostConfiguration: { by: 'AIStudio', uses } })
    const marker = await readFile(join(home, 'weightroom.json'), 'utf8')
    assertEquals(marker.includes('stage 1999'), false)
    assertEquals(marker.length < 65536, true, `weightroom.json is ${marker.length} bytes`)
    const loaded = await loadOrCreateConfig(home, false)
    assertEquals(loaded.hostConfiguration?.uses?.length, 2000)
    assertEquals(loaded.hostConfiguration?.by, 'AIStudio')
    await saveConfig(home, { ...loaded, hostConfiguration: { by: 'AIStudio' } })
    assertEquals((await loadOrCreateConfig(home, false)).hostConfiguration?.uses, undefined)
  } finally {
    await rm(home, { recursive: true, force: true })
  }
})
