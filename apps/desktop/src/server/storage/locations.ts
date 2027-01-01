import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { posix, win32 } from 'node:path'
import type { StoragePaths, StorageRootSource, StorageSettings } from '../../lib/storage/types'

/**
 * Where AIStudio keeps its files: the OS data folder by default, the root overridable by
 * `AISTUDIO_STORAGE_ROOT` or the pointer file `<config dir>/storage.json`. The pointer also holds the machine-local
 * StorageSettings (never the settings engine). Everything is an absolute host path; in a container (`AISTUDIO_HOST_PREFIX`)
 * only the fs calls map a host path P to `<prefix>/P`, so paths shown and stored stay host paths.
 */
export type LocationOptions = {
  os?: 'linux' | 'darwin' | 'windows'
  /** Environment lookup (tests inject one). */
  env?: (name: string) => string | undefined
  /** The user's home folder; defaults to HOME / USERPROFILE. */
  home?: string
  /** Container mount of the host filesystem; defaults to AISTUDIO_HOST_PREFIX. */
  hostPrefix?: string
}

/**
 * The pointer file: the root for the next start and the machine-local storage settings. `formerRoots`: roots this machine used
 * before (each root change records the one it leaves), so Settings › Disk use can find what is left of them, renamed or not.
 */
export type StoragePointer = { version: 1; root?: string; workspaces?: string; images?: string; videos?: string; formerRoots?: string[] }

export function createLocations(options: LocationOptions = {}) {
  const os = options.os ?? (process.platform === 'win32' ? 'windows' : process.platform === 'darwin' ? 'darwin' : 'linux')
  const env = options.env ?? ((name: string) => process.env[name])
  const path = os === 'windows' ? win32 : posix
  const home = options.home ?? env('HOME') ?? env('USERPROFILE') ?? (os === 'windows' ? 'C:\\' : '/')
  const hostPrefix = (options.hostPrefix ?? env('AISTUDIO_HOST_PREFIX') ?? '').trim() || null

  /** Absolute, normalized, without a trailing separator; throws on anything else. */
  function absolute(value: string): string {
    const text = value.trim()
    if (!text || /[\u0000-\u001f]/.test(text) || !path.isAbsolute(text)) throw new Error(`Not an absolute path: ${value}`)
    const normal = path.normalize(text)
    return normal.length > path.parse(normal).root.length ? normal.replace(/[\\/]+$/, '') : normal
  }
  /** The fs path of a host path (identity outside a container). */
  const real = (hostPath: string) => hostPrefix ? posix.join(hostPrefix, hostPath.replaceAll('\\', '/')) : hostPath

  const defaultRoot = os === 'windows'
    ? path.join(env('LOCALAPPDATA') || path.join(home, 'AppData', 'Local'), 'AIStudio')
    : os === 'darwin' ? path.join(home, 'Library', 'Application Support', 'AIStudio')
    : path.join(env('XDG_DATA_HOME') || path.join(home, '.local', 'share'), 'aistudio')
  const configDir = (() => {
    const override = env('AISTUDIO_CONFIG_DIR')
    if (override) return absolute(override)
    if (os === 'windows') return path.join(env('APPDATA') || path.join(home, 'AppData', 'Roaming'), 'AIStudio')
    if (os === 'darwin') return path.join(home, 'Library', 'Application Support', 'AIStudio', 'config')
    return path.join(env('XDG_CONFIG_HOME') || path.join(home, '.config'), 'aistudio')
  })()
  const pointerFile = path.join(configDir, 'storage.json')

  function optional(value: unknown): string | undefined {
    if (typeof value !== 'string' || !value.trim()) return undefined
    try { return absolute(value) } catch { return undefined }
  }
  function readPointer(): StoragePointer {
    try {
      const json = JSON.parse(readFileSync(real(pointerFile), 'utf8')) as Record<string, unknown>
      const formerRoots = Array.isArray(json.formerRoots) ? json.formerRoots.map(optional).filter((value): value is string => Boolean(value)) : []
      return { version: 1, root: optional(json.root), workspaces: optional(json.workspaces), images: optional(json.images), videos: optional(json.videos), ...(formerRoots.length ? { formerRoots } : {}) }
    } catch { return { version: 1 } }
  }
  function writePointer(pointer: StoragePointer) {
    const file = real(pointerFile)
    const clean: StoragePointer = { version: 1 }
    for (const key of ['root', 'workspaces', 'images', 'videos'] as const) if (pointer[key]) clean[key] = pointer[key]
    if (pointer.formerRoots?.length) clean.formerRoots = [...new Set(pointer.formerRoots)]
    mkdirSync(real(configDir), { recursive: true })
    const temporary = `${file}.${crypto.randomUUID()}.tmp`
    try {
      writeFileSync(temporary, `${JSON.stringify(clean, null, 2)}\n`)
      renameSync(temporary, file)
    } finally { rmSync(temporary, { force: true }) }
  }

  /** The root the next start would use, and where it comes from. */
  function desiredRoot(): { root: string; source: StorageRootSource } {
    const fromEnv = env('AISTUDIO_STORAGE_ROOT')?.trim()
    if (fromEnv) return { root: absolute(fromEnv), source: 'env' }
    const pointer = readPointer().root
    return pointer ? { root: pointer, source: 'pointer' } : { root: defaultRoot, source: 'default' }
  }
  /** Captured once per process: a root changed while running only becomes `pendingRoot` until restart. */
  const running = desiredRoot()

  function settings(): StorageSettings {
    const pointer = readPointer()
    return { workspaces: pointer.workspaces ?? null, images: pointer.images ?? null, videos: pointer.videos ?? null }
  }
  function updateSettings(patch: Partial<StorageSettings>): StorageSettings {
    const pointer = readPointer()
    for (const key of ['workspaces', 'images', 'videos'] as const) {
      if (patch[key] === undefined) continue
      pointer[key] = patch[key] === null ? undefined : absolute(patch[key])
    }
    writePointer(pointer)
    return settings()
  }
  /** Save the root for the next start (null: the OS default); nothing moves. The root running now is recorded as a former root. */
  function setRoot(root: string | null) {
    const pointer = readPointer()
    pointer.root = root === null ? undefined : absolute(root)
    const next = pointer.root ?? defaultRoot
    if (next !== running.root) pointer.formerRoots = [...(pointer.formerRoots ?? []), running.root]
    pointer.formerRoots = pointer.formerRoots?.filter((former) => former !== next)
    writePointer(pointer)
  }
  /** Roots this machine used before, as recorded by root changes. */
  const formerRoots = (): string[] => readPointer().formerRoots ?? []
  /** Forgets a former root once nothing of it is left on disk. */
  function forgetFormerRoot(root: string) {
    const pointer = readPointer()
    if (!pointer.formerRoots?.includes(root)) return
    pointer.formerRoots = pointer.formerRoots.filter((former) => former !== root)
    writePointer(pointer)
  }
  function paths(): StoragePaths {
    const current = settings()
    const next = desiredRoot().root
    return {
      root: running.root,
      rootSource: running.source,
      defaultRoot,
      pointerFile,
      pendingRoot: next === running.root ? null : next,
      global: path.join(running.root, 'global'),
      workspaces: current.workspaces ?? path.join(running.root, 'workspaces'),
      images: current.images,
      videos: current.videos,
    }
  }

  return { os, path, hostPrefix, absolute, real, defaultRoot, configDir, pointerFile, readPointer, settings, updateSettings, setRoot, formerRoots, forgetFormerRoot, paths }
}

export type Locations = ReturnType<typeof createLocations>
