import { catalogFromDocuments, type AppCatalog } from '../../lib/catalog/schema'
import { policiesFromDocuments, type AppPolicies } from '../../lib/policies/schema'
import { parseCreationSettings, type CreationSettings } from '../../lib/workspace-settings/creation'
import type { SettingsEngine } from '../../lib/settings-engine/types'
import { settingsEngine } from '../settings-engine/service'

export type RuntimeConfiguration = { catalog: AppCatalog; policies: AppPolicies }
export type WorkspaceConfiguration = RuntimeConfiguration & { creation: CreationSettings }

export function createRuntimeConfigurationReader(engine: Pick<SettingsEngine, 'snapshot'>) {
  return async (): Promise<RuntimeConfiguration> => {
    const documents = await engine.snapshot('global')
    return { catalog: catalogFromDocuments(documents), policies: policiesFromDocuments(documents) }
  }
}
export const readRuntimeConfiguration = createRuntimeConfigurationReader(settingsEngine)

export function createWorkspaceConfigurationReader(engine: Pick<SettingsEngine, 'snapshot'>) {
  return async (): Promise<WorkspaceConfiguration> => {
    const documents = await engine.snapshot('workspace')
    const catalog = catalogFromDocuments(documents)
    const policies = policiesFromDocuments(documents)
    const document = documents.find((item) => item.id === 'workspace/creation')
    if (!document) throw new Error('Workspace creation settings are missing.')
    return { catalog, policies, creation: parseCreationSettings(document.value, catalog, policies) }
  }
}

/** Capture before taking the asset store queue; the engine captures its own workspace synchronously. */
export const readWorkspaceConfiguration = createWorkspaceConfigurationReader(settingsEngine)
