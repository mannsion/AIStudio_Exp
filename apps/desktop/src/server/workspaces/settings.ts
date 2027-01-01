import type { WorkspaceSettingsPatch } from '../../lib/workspace-settings/api'
import type { WorkspaceSettings } from '../../lib/workspace'
import { decodeSettingsDocument } from '../../lib/settings-engine/documents'
import { settingsEngine, type SettingsEngine } from '../settings-engine/service'

export function createWorkspaceSettingsStore(engine: Pick<SettingsEngine, 'read' | 'update'>) {
  return {
    async read(): Promise<WorkspaceSettings> {
      return (await engine.read('workspace', 'workspace/settings')).value as WorkspaceSettings
    },
    async patch(patch: WorkspaceSettingsPatch): Promise<void> {
      await engine.update('workspace', 'workspace/settings', (value, detail) => {
        const parent = decodeSettingsDocument(detail.path, detail.defaultSource).value as WorkspaceSettings
        const settings = { ...(value as WorkspaceSettings) }
        for (const [key, next] of Object.entries(patch)) {
          if (next === undefined) continue
          const field = key as keyof WorkspaceSettings
          if (next === null || (typeof next === 'object' && !Object.keys(next).length)) {
            if (parent[field] === undefined) delete settings[field]
            else Object.assign(settings, { [field]: structuredClone(parent[field]) })
          } else Object.assign(settings, { [field]: next })
        }
        return settings
      })
    },
  }
}

export const workspaceSettingsStore = createWorkspaceSettingsStore(settingsEngine)
