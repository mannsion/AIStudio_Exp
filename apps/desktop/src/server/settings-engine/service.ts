import { migrateRuntimeSettings } from './migrations'
import { createSettingsEngine, type SettingsEngineDependencies } from './engine'
import { defaultSettingsDirectory, readDefaultSettings } from './defaults'
import { validateSetting, validateSettingsSet } from './validate'
import { processSingleton } from '../process-singleton'
import { activeFileStore } from '../workspaces/session'
import { storage } from '../storage/service'

// The engine keeps its caches across hot reloads, but reads its dependencies from this shared
// object, refreshed on every module load, so edited validators and migrations take effect.
const dependencies = processSingleton('settings-engine.dependencies', () => ({}) as SettingsEngineDependencies)
Object.assign(dependencies, {
  global: async () => {
    const store = storage.globalStore()
    return { ...store, incarnation: store.incarnation ?? store.key }
  },
  workspace: () => {
    try { return activeFileStore() } catch { return null }
  },
  defaults: () => readDefaultSettings(defaultSettingsDirectory()),
  migrateGlobal: migrateRuntimeSettings,
  validate: validateSetting,
  validateSet: validateSettingsSet,
} satisfies SettingsEngineDependencies)

/** The one runtime settings authority. Disk is an import source, never the active settings store. */
export const settingsEngine = processSingleton('settings-engine', () => createSettingsEngine(dependencies))

export type SettingsEngine = ReturnType<typeof createSettingsEngine>
