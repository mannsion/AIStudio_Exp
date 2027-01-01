import { resources } from '~/lib/events/resources'
import type { TabSettingsOverride } from './tabs/settings'
import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import type { TreeNode } from '~/components/tree/types'
import type { ImageInferenceConfig } from '~/lib/image-inference/config'
import type { WorkspaceTypography } from '~/lib/typography'
import type { PictureSetup } from './picture-setup/types'

export type WorkspaceItemKind = 'note' | 'scene' | 'group'

export type WorkspaceItem = {
  id: string
  name: string
  kind?: WorkspaceItemKind
  children?: WorkspaceItem[]
}

export type WorkspaceFolder = {
  id: string
  name: string
  path?: string
  items: WorkspaceItem[]
}

export type WorkspaceTreeSettings = {
  /** indent per level, in monospace characters */
  indent?: number
  /** gap between the control and the label, in px */
  gap?: number
  /** control button size, in px */
  control?: number
}

/** What one agent profile keeps per workspace. */
export type WorkspaceAgentSettings = {
  /** How it makes images (src/lib/image-inference/config.ts). */
  imageInference?: ImageInferenceConfig
}

export type WorkspaceSettings = {
  tree?: WorkspaceTreeSettings
  typography?: WorkspaceTypography
  /** keyed by agent profile id */
  agents?: Record<string, WorkspaceAgentSettings>
  /** overrides of the app's tab settings for this workspace */
  tabs?: TabSettingsOverride
  /** NSFW content and its controls (weightroom's "Show NSFW" included) are offered only when allowed */
  nsfw?: boolean
  /** picture defaults: every engine (`all`), and each image engine's own (`engines`, by engine id) */
  pictures?: { all: PictureSetup; engines: Record<string, PictureSetup> }
}

export type WorkspaceFile = {
  version: number
  /** The workspace's id in the storage registry. */
  id: string
  name: string
  settings: WorkspaceSettings
  folders: WorkspaceFolder[]
  /** Installed plugins left out of this workspace (every other one is in it; required plugins always are). */
  disabledPlugins?: string[]
}

export const WORKSPACE_DIR = 'workspace'
export const WORKSPACE_FILE = 'aistudio.workspace.json'
export const NO_WORKSPACE_TITLE = '--no workspace--'

/** The open workspace's definition (in its folder), or null when none is open. */
export const getWorkspace = createServerFn({ method: 'GET' }).handler(
  async (): Promise<WorkspaceFile | null> => {
    try {
      const { activeFileStore, activeWorkspace } = await import('~/server/workspaces/session')
      const { createFiles } = await import('~/server/storage/file-store')
      const { workspaceSettingsStore } = await import('~/server/workspaces/settings')
      const { readPolicies } = await import('~/server/policies/store')
      const store = activeFileStore()
      const identity = activeWorkspace()
      const policies = await readPolicies()
      const parsed = await createFiles(store).readJson(WORKSPACE_FILE, policies.storage.workspaceDefinitionBytes) as WorkspaceFile | null
      if (!parsed || parsed.version !== 1 || typeof parsed.name !== 'string' || !Array.isArray(parsed.folders)) throw new Error('The workspace definition is invalid.')
      const settings = await workspaceSettingsStore.read()
      if (activeWorkspace() !== identity || activeFileStore().key !== store.key) return null
      return { ...parsed, id: identity?.storeId ?? parsed.id, settings }
    } catch (error) {
      const { StorageLockedError } = await import('~/server/storage/file-store')
      if (error instanceof StorageLockedError) return null
      const { WorkspaceUnavailableError } = await import('~/server/storage/contract')
      if (error instanceof WorkspaceUnavailableError) return null
      throw error
    }
  },
)

/** Whether a plugin is part of the workspace: installed, and required or not left out. */
export function workspaceHasPlugin(workspace: Pick<WorkspaceFile, 'disabledPlugins'> | null | undefined, pluginId: string): boolean {
  return !workspace?.disabledPlugins?.includes(pluginId)
}

/** Choose which optional plugins this workspace leaves out (kept in its definition, in its folder). */
export const setWorkspacePlugins = createServerFn({ method: 'POST' })
  .validator(async (data: { disabledPlugins: string[] }) => {
    const v = await import('valibot')
    const { pluginManifests } = await import('~/plugins/registry/manifests')
    const optional = pluginManifests.filter((plugin) => !plugin.required).map((plugin) => plugin.id)
    return v.parse(v.strictObject({ disabledPlugins: v.pipe(v.array(v.picklist(optional)), v.maxLength(optional.length)) }), data)
  })
  .handler(async ({ data }) => {
    const { writeDisabledPlugins } = await import('~/server/workspaces/definition')
    const { activeFileStore } = await import('~/server/workspaces/session')
    const { activeWorkspace } = await import('~/server/workspaces/session')
    const active = activeWorkspace()
    if (!active) throw new Error('No workspace is open.')
    await writeDisabledPlugins(activeFileStore(), { id: active.storeId, name: active.name }, data.disabledPlugins)
    return { ok: true as const }
  })

export const workspaceQuery = queryOptions({
  queryKey: ['workspace'],
  queryFn: () => getWorkspace(),
  meta: { reads: [resources.files('workspace', 'aistudio.workspace.json'), ...resources.effectiveSettings('workspace/settings')] },
})

function itemToNode(folderId: string, item: WorkspaceItem): TreeNode {
  return {
    id: `item:${folderId}:${item.id}`,
    label: item.name,
    icon: item.kind === 'group' ? 'folder' : 'item',
    children: item.children?.map((child) => itemToNode(folderId, child)),
  }
}

export function buildWorkspaceTree(workspace: WorkspaceFile): TreeNode[] {
  return workspace.folders.map((folder) => ({
    id: `folder:${folder.id}`,
    label: folder.name,
    icon: 'folder',
    children: folder.items.map((item) => itemToNode(folder.id, item)),
  }))
}
