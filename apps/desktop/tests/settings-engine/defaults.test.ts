import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { defaultSettingsDirectory, readDefaultSettings } from '../../src/server/settings-engine/defaults.ts'

test('shipped settings can be located when the app starts outside its repository working directory', async () => {
  const previousDirectory = process.cwd()
  const configured = process.env['AISTUDIO_DEFAULT_SETTINGS_DIR']
  const temporary = await mkdtemp(join(tmpdir(), 'aistudio-defaults-location-'))
  try {
    delete process.env['AISTUDIO_DEFAULT_SETTINGS_DIR']
    process.chdir(temporary)
    const documents = await readDefaultSettings(defaultSettingsDirectory())
    if (!documents['app/settings.json'] || !documents['agents/session.md']) throw new Error('Bundled settings were not located independently of the working directory.')
  } finally {
    process.chdir(previousDirectory)
    if (configured === undefined) delete process.env['AISTUDIO_DEFAULT_SETTINGS_DIR']
    else process.env['AISTUDIO_DEFAULT_SETTINGS_DIR'] = configured
    await rm(temporary, { recursive: true, force: true })
  }
})
