import { createServerFn } from '@tanstack/react-start'
import type { UiState } from '../ui-state'
import type { AppCatalog } from '../catalog/schema'
import type { AppPolicies } from '../policies/schema'

export type GlobalSettingsBootstrap = { ui: UiState; catalog: AppCatalog; policies: AppPolicies }
export const restoreGlobalSettingsDefaults = createServerFn({ method: 'POST' }).handler(async () => {
  const { settingsEngine } = await import('~/server/settings-engine/service')
  await settingsEngine.restore('global')
})

export const prepareGlobalSettings = createServerFn({ method: 'POST' }).handler(async (): Promise<GlobalSettingsBootstrap> => {
  const { settingsEngine } = await import('~/server/settings-engine/service')
  const { readUiState } = await import('~/server/settings-engine/ui-state')
  await settingsEngine.synchronizeGlobal()
  const documents = await settingsEngine.snapshot('global')
  const [{ catalogFromDocuments }, { policiesFromDocuments }] = await Promise.all([import('../catalog/schema'), import('../policies/schema')])
  const ui = await readUiState()
  return { ui, catalog: catalogFromDocuments(documents), policies: policiesFromDocuments(documents) }
})
