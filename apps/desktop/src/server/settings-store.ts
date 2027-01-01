import { type AppSettings, parseAppSettings } from '../lib/app-settings'
import { mergeSettingsChanges } from '../lib/settings-engine/changes'
import { settingsEngine, type SettingsEngine } from './settings-engine/service'
import { catalogFromDocuments } from '../lib/catalog/schema'
import { policiesFromDocuments } from '../lib/policies/schema'

/** App-only configuration always belongs to the global store. */
export function createSettingsStore(engine: Pick<SettingsEngine, 'snapshot' | 'update'>) {
  async function configuration() {
    const documents = await engine.snapshot('global')
    return { documents, catalog: catalogFromDocuments(documents), policies: policiesFromDocuments(documents) }
  }
  return {
    async read(): Promise<AppSettings> {
      const { documents, catalog, policies } = await configuration()
      return parseAppSettings(documents.find((document) => document.id === 'app/settings')?.value, catalog, policies)
    },
    async write(settings: AppSettings, baseline?: AppSettings): Promise<AppSettings> {
      const { catalog, policies } = await configuration()
      const next = parseAppSettings(settings, catalog, policies)
      const document = await engine.update('global', 'app/settings', (value) => {
        const current = parseAppSettings(value, catalog, policies)
        return baseline ? mergeSettingsChanges(current, baseline, next) : next
      })
      return document.value as unknown as AppSettings
    },
    async update(mutate: (current: AppSettings) => AppSettings | Promise<AppSettings>): Promise<AppSettings> {
      const { catalog, policies } = await configuration()
      const document = await engine.update('global', 'app/settings', async (value) => parseAppSettings(await mutate(parseAppSettings(value, catalog, policies)), catalog, policies))
      return document.value as unknown as AppSettings
    },
  }
}

const store = createSettingsStore(settingsEngine)
export const readSettings = store.read
export const writeSettings = store.write
export const updateSettings = store.update
