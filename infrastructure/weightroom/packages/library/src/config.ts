import type { WeightroomConfig } from '../../core/mod.ts'
import { readJson, writeJsonAtomic } from './atomic.ts'
import { LAYOUT } from './paths.ts'
import { join } from 'node:path'

/**
 * A brand-new home defaults both views to **hardlink** (docs/design.md §5): views are mounted
 * alone into containers (ComfyUI gets `views/comfyui`, Strata `views/llm/<folder>`) while the
 * store they'd need to resolve through sits elsewhere in the same home, so a relative symlink
 * would dangle unless the whole home is mounted too. A hard link needs no second mount and
 * survives the view being the only thing bind-mounted in. An *existing* home's saved
 * `weightroom.json` is never touched by this default — `loadOrCreateConfig` only calls this when
 * there is no config file yet to load.
 */
export function defaultConfig(): WeightroomConfig {
  return {
    schema: 1,
    id: crypto.randomUUID(),
    views: { comfyui: { mode: 'hardlink' }, llm: { mode: 'hardlink' } },
    familyDirs: {},
    page: { galleryImages: 100 },
  }
}

export function configPath(home: string): string {
  return join(home, LAYOUT.config)
}

/**
 * Where the host's `uses` live: not in `weightroom.json`, which is the library's marker and stays small (a host's setup
 * checks a library by reading it within a size limit; AIStudio's thousand-odd uses once pushed it to 318 KB).
 */
export function hostUsesPath(home: string): string {
  return join(home, LAYOUT.state, 'host-uses.json')
}

/** Loads `weightroom.json`, creating it with defaults when `create` is true and it is missing. */
export async function loadOrCreateConfig(home: string, create: boolean): Promise<WeightroomConfig> {
  const path = configPath(home)
  const existing = await readJson<WeightroomConfig>(path)
  if (existing) {
    const uses = await readJson<NonNullable<WeightroomConfig['hostConfiguration']>['uses']>(hostUsesPath(home))
    if (uses?.length && existing.hostConfiguration) return { ...existing, hostConfiguration: { ...existing.hostConfiguration, uses } }
    return existing
  }
  if (!create) throw new Error(`weightroom home not found or not initialized: ${home}`)
  const config = defaultConfig()
  await writeJsonAtomic(path, config)
  return config
}

export async function saveConfig(home: string, config: WeightroomConfig): Promise<void> {
  const host = config.hostConfiguration
  if (host) {
    // written every time, so a host that stops sending uses leaves none behind
    const { uses, ...rest } = host
    await writeJsonAtomic(hostUsesPath(home), uses ?? [])
    await writeJsonAtomic(configPath(home), { ...config, hostConfiguration: rest })
    return
  }
  await writeJsonAtomic(configPath(home), config)
}
