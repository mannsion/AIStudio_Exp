import { tmpdir } from 'node:os'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { join } from 'node:path'
import { createLocations } from '../../src/server/storage/locations.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const env = (values: Record<string, string>) => (name: string) => values[name]

test('locations: OS defaults for data and config folders', () => {
  const linux = createLocations({ os: 'linux', home: '/home/u', env: env({}) })
  assert(linux.defaultRoot === '/home/u/.local/share/aistudio' && linux.configDir === '/home/u/.config/aistudio')
  const xdg = createLocations({ os: 'linux', home: '/home/u', env: env({ XDG_DATA_HOME: '/x/data', XDG_CONFIG_HOME: '/x/cfg' }) })
  assert(xdg.defaultRoot === '/x/data/aistudio' && xdg.pointerFile === '/x/cfg/aistudio/storage.json')
  const mac = createLocations({ os: 'darwin', home: '/Users/u', env: env({}) })
  assert(mac.defaultRoot === '/Users/u/Library/Application Support/AIStudio' && mac.configDir === '/Users/u/Library/Application Support/AIStudio/config')
  const win = createLocations({ os: 'windows', home: 'C:\\Users\\u', env: env({ LOCALAPPDATA: 'C:\\Users\\u\\AppData\\Local', APPDATA: 'C:\\Users\\u\\AppData\\Roaming' }) })
  assert(win.defaultRoot === 'C:\\Users\\u\\AppData\\Local\\AIStudio' && win.configDir === 'C:\\Users\\u\\AppData\\Roaming\\AIStudio')
  assert(createLocations({ os: 'linux', home: '/h', env: env({ AISTUDIO_CONFIG_DIR: '/etc/pb' }) }).configDir === '/etc/pb')
})

test('locations: env beats the pointer file beats the default; the running root is captured once', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'aistudio-locations-'))
  try {
    const base = { os: 'linux' as const, home: '/home/u' }
    const config = join(dir, 'cfg')
    const fresh = (extra: Record<string, string> = {}) => createLocations({ ...base, env: env({ AISTUDIO_CONFIG_DIR: config, ...extra }) })
    const first = fresh()
    let paths = first.paths()
    assert(paths.root === '/home/u/.local/share/aistudio' && paths.rootSource === 'default' && paths.pendingRoot === null)
    assert(paths.global === '/home/u/.local/share/aistudio/global' && paths.workspaces.endsWith('/workspaces') && paths.images === null)
    first.setRoot('/data/aistudio')
    paths = first.paths()
    assert(paths.root === '/home/u/.local/share/aistudio' && paths.pendingRoot === '/data/aistudio', 'a changed root waits for a restart')
    assert(fresh().paths().root === '/data/aistudio' && fresh().paths().rootSource === 'pointer')
    assert(fresh({ AISTUDIO_STORAGE_ROOT: '/env/root' }).paths().root === '/env/root')
    assert(fresh({ AISTUDIO_STORAGE_ROOT: '/env/root' }).paths().rootSource === 'env')
    const settings = first.updateSettings({ images: '/media/images', workspaces: '/data/ws' })
    assert(settings.images === '/media/images' && settings.videos === null)
    assert(fresh().paths().workspaces === '/data/ws' && fresh().paths().root === '/data/aistudio', 'settings keep the root in the pointer')
    first.updateSettings({ images: null })
    assert(first.settings().images === null)
    first.setRoot(null)
    assert(first.paths().pendingRoot === first.defaultRoot || first.paths().pendingRoot === null)
    let relative = false
    try { first.updateSettings({ videos: 'relative/path' }) } catch { relative = true }
    assert(relative)
    assert(first.absolute('/a/b/../c/') === '/a/c')
  } finally { await rm(dir, { recursive: true, force: true }) }
})

test('locations: a host prefix maps every fs path but not the paths shown', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'aistudio-locations-'))
  try {
    const locations = createLocations({ os: 'linux', home: '/home/u', hostPrefix: dir, env: env({ AISTUDIO_CONFIG_DIR: '/cfg' }) })
    assert(locations.real('/data/aistudio') === join(dir, 'data/aistudio'))
    locations.setRoot('/data/aistudio')
    assert((await readFile(join(dir, 'cfg', 'storage.json'), 'utf8')).includes('"/data/aistudio"'), 'the pointer holds the host path')
    assert(locations.paths().pendingRoot === '/data/aistudio')
  } finally { await rm(dir, { recursive: true, force: true }) }
})

test('locations: a root change records the root it leaves; a removed former root is forgotten', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'aistudio-locations-'))
  try {
    const locations = createLocations({ os: 'linux', home: '/home/u', env: env({ AISTUDIO_CONFIG_DIR: join(dir, 'cfg') }) })
    assert(locations.formerRoots().length === 0)
    locations.setRoot('/data/aistudio')
    assert(JSON.stringify(locations.formerRoots()) === JSON.stringify(['/home/u/.local/share/aistudio']))
    locations.setRoot('/data/other')
    assert(locations.formerRoots().length === 1, 'the running root is recorded once')
    locations.setRoot(null)
    assert(locations.formerRoots().length === 0, 'going back to the running root is no former root')
    locations.setRoot('/data/aistudio')
    locations.updateSettings({ images: '/media/images' })
    assert(locations.formerRoots().length === 1, 'settings keep the record')
    locations.forgetFormerRoot('/home/u/.local/share/aistudio')
    assert(locations.formerRoots().length === 0)
  } finally { await rm(dir, { recursive: true, force: true }) }
})
