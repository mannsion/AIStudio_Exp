import { type ImageInferenceConfig, parseImageInferenceConfig } from '../../lib/image-inference/config'
import type { WorkspaceSettings } from '../../lib/workspace'
import { settingsEngine, type SettingsEngine } from '../settings-engine/service'
import { activeWorkspace } from '../workspaces/session'
import { canonicalSettingsJson } from '../../lib/settings-engine/documents'
import { catalogFromDocuments } from '../../lib/catalog/schema'
import { policiesFromDocuments } from '../../lib/policies/schema'

type WorkspaceIdentity = { storeId: string } | null

/** Image choices inherit from the global workspace defaults and override only in the workspace. */
export function createImageInferenceStore(engine: Pick<SettingsEngine, 'snapshot' | 'update'>, identity?: () => WorkspaceIdentity) {
  function capture(expectedStoreId?: string) {
    const workspace = identity?.()
    if (expectedStoreId !== undefined && (!workspace || workspace.storeId !== expectedStoreId)) throw new Error('The workspace changed. Reopen image settings before saving.')
    return workspace
  }
  function unchanged(workspace: WorkspaceIdentity | undefined) {
    if (identity && identity() !== workspace) throw new Error('The workspace changed. Reopen image settings.')
  }
  return {
    async get(profileId: string, expectedStoreId?: string): Promise<ImageInferenceConfig> {
      const workspace = capture(expectedStoreId)
      const snapshot = await engine.snapshot('workspace')
      const settings = snapshot.find((document) => document.id === 'workspace/settings')?.value as WorkspaceSettings
      unchanged(workspace)
      const config = settings.agents?.[profileId]?.imageInference
      if (!config) throw new Error(`No image settings are registered for ${profileId}.`)
      return parseImageInferenceConfig(config, catalogFromDocuments(snapshot), policiesFromDocuments(snapshot))
    },
    async set(profileId: string, config: ImageInferenceConfig, options?: { storeId: string; baseline: ImageInferenceConfig }): Promise<ImageInferenceConfig> {
      const workspace = capture(options?.storeId)
      const snapshot = await engine.snapshot('workspace')
      const catalog = catalogFromDocuments(snapshot)
      const policies = policiesFromDocuments(snapshot)
      unchanged(workspace)
      const next = parseImageInferenceConfig(config, catalog, policies)
      const baseline = options ? parseImageInferenceConfig(options.baseline, catalog, policies) : null
      await engine.update('workspace', 'workspace/settings', (value) => {
        unchanged(workspace)
        const settings = value as WorkspaceSettings
        if (!settings.agents?.[profileId]) throw new Error(`No image settings are registered for ${profileId}.`)
        if (baseline && canonicalSettingsJson(parseImageInferenceConfig(settings.agents[profileId].imageInference, catalog, policies)) !== canonicalSettingsJson(baseline)) {
          throw new Error('Image settings changed after this dialog opened. Reopen it before saving.')
        }
        return { ...settings, agents: { ...settings.agents, [profileId]: { ...settings.agents[profileId], imageInference: next } } }
      })
      unchanged(workspace)
      return next
    },
  }
}

export type ImageInferenceStore = ReturnType<typeof createImageInferenceStore>
export const imageInferenceStore = createImageInferenceStore(settingsEngine, activeWorkspace)
