import { WORKSPACE_FILE, type WorkspaceFile } from '../../lib/workspace'
import { readPolicies } from '../policies/store'
import { createFiles, type FileStore } from '../storage/file-store'

type Definition = Omit<WorkspaceFile, 'settings'>

/** The workspace definition (`aistudio.workspace.json` in its folder): created when missing, edited in place, always carrying its id. */
export async function updateDefinition(store: FileStore, identity: { id: string; name: string }, change: (definition: Definition) => Definition) {
  const files = createFiles(store)
  const bytes = (await readPolicies()).storage.workspaceDefinitionBytes
  await files.serial(async () => {
    const current = await files.readJson(WORKSPACE_FILE, bytes) as Definition | null
    await files.writeJson(WORKSPACE_FILE, { ...change(current ?? { version: 1, id: identity.id, name: identity.name, folders: [] }), id: identity.id }, bytes)
  })
}

/** Which optional plugins the workspace leaves out (none: every installed plugin is in it). */
export async function writeDisabledPlugins(store: FileStore, identity: { id: string; name: string }, disabledPlugins: string[]) {
  await updateDefinition(store, identity, (definition) => {
    const { disabledPlugins: _previous, ...rest } = definition
    return disabledPlugins.length ? { ...rest, disabledPlugins: [...new Set(disabledPlugins)].sort() } : rest
  })
}
