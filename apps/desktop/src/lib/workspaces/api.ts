import { resources } from '~/lib/events/resources'
import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { APP_SCOPE } from '~/lib/query-scope'
import type { CreateWorkspaceInput, WorkspaceEntry, WorkspacePaths, WorkspacePathsPreview } from '~/lib/storage/types'

/** Shapes mirrored from src/server/workspaces/session.ts (kept free of server imports). */
export type WorkspaceSummary = WorkspaceEntry
export type ActiveWorkspace = { storeId: string; name: string }
/** `locks`: the workspaces that have a password (a `aistudio.password` file in their folder), and whether this browser has unlocked each. */
export type WorkspaceSessionState = { workspaces: WorkspaceEntry[]; active: ActiveWorkspace | null; locks: Record<string, 'locked' | 'unlocked'> }

const NAME_CHARS = 80
const id = v.pipe(v.string(), v.uuid())
const name = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(NAME_CHARS))
const folder = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(1024), v.check((path) => /^([a-zA-Z]:[\\/]|\/|\\\\)/.test(path), 'Folders are absolute paths.'))
const area = v.nullable(folder)
const password = v.pipe(v.string(), v.minLength(1), v.maxLength(1024))
const paths = v.strictObject({ folder: v.optional(folder), images: v.optional(area), videos: v.optional(area) })

const createInput = async (value: CreateWorkspaceInput) => {
  const { pluginManifests } = await import('~/plugins/registry/manifests')
  const optional = pluginManifests.filter((plugin) => !plugin.required).map((plugin) => plugin.id)
  return v.parse(v.strictObject({
    name, paths: v.optional(paths),
    disabledPlugins: v.optional(v.pipe(v.array(v.picklist(optional)), v.maxLength(optional.length))),
  }), value) as CreateWorkspaceInput
}

export const getWorkspaceSession = createServerFn({ method: 'GET' }).handler(async (): Promise<WorkspaceSessionState> => {
  const { sessionState } = await import('~/server/workspaces/session')
  return sessionState()
})

/** `preferred`: the workspace this tab had before the server forgot it (a restart); see tab-session.ts. */
export const autoOpenWorkspace = createServerFn({ method: 'POST' })
  .validator((value: { preferred?: string | null }) => v.parse(v.strictObject({ preferred: v.optional(v.nullable(id)) }), value))
  .handler(async ({ data }): Promise<ActiveWorkspace | null> => {
    const { autoOpen } = await import('~/server/workspaces/session')
    return autoOpen(data.preferred ?? null)
  })

export const openWorkspace = createServerFn({ method: 'POST' })
  .validator((value: { id: string }) => v.parse(v.strictObject({ id }), value))
  .handler(async ({ data }): Promise<ActiveWorkspace> => {
    const { openWorkspace } = await import('~/server/workspaces/session')
    return openWorkspace(data.id)
  })

/** Open a workspace with its password; the right one unlocks it in this browser until it is locked, left or switched away from. */
export const unlockWorkspace = createServerFn({ method: 'POST' })
  .validator((value: { id: string; password: string }) => v.parse(v.strictObject({ id, password }), value))
  .handler(async ({ data }): Promise<ActiveWorkspace> => {
    const { unlockWorkspace } = await import('~/server/workspaces/session')
    return unlockWorkspace(data.id, data.password)
  })

/** Lock the open workspace again: this browser forgets its unlock and the tab returns to the workspace list. */
export const lockWorkspace = createServerFn({ method: 'POST' }).handler(async () => {
  const { lockWorkspace } = await import('~/server/workspaces/session')
  await lockWorkspace()
  return { ok: true as const }
})

/** Set or change the open workspace's password (its hash is saved as `aistudio.password` in the workspace folder). */
export const setWorkspacePassword = createServerFn({ method: 'POST' })
  .validator((value: { password: string }) => v.parse(v.strictObject({ password }), value))
  .handler(async ({ data }) => {
    const { setWorkspacePassword } = await import('~/server/workspaces/session')
    await setWorkspacePassword(data.password)
    return { ok: true as const }
  })

/** Remove the open workspace's password. */
export const removeWorkspacePassword = createServerFn({ method: 'POST' }).handler(async () => {
  const { removeWorkspacePassword } = await import('~/server/workspaces/session')
  await removeWorkspacePassword()
  return { ok: true as const }
})

export const createWorkspace = createServerFn({ method: 'POST' })
  .validator(createInput)
  .handler(async ({ data }): Promise<ActiveWorkspace> => {
    const { createWorkspace } = await import('~/server/workspaces/session')
    return createWorkspace(data)
  })

/** The folders a new workspace would get and why they cannot be used; creates nothing. */
export const previewWorkspacePaths = createServerFn({ method: 'POST' })
  .validator(createInput)
  .handler(async ({ data }): Promise<WorkspacePathsPreview> => {
    const { storage } = await import('~/server/storage/service')
    return storage.workspaces.preview(data)
  })

/** Register an existing workspace folder (one holding aistudio.workspace.json); it is not opened. */
export const addExistingWorkspace = createServerFn({ method: 'POST' })
  .validator((value: { folder: string }) => v.parse(v.strictObject({ folder }), value))
  .handler(async ({ data }): Promise<WorkspaceEntry> => {
    const { addExistingWorkspace } = await import('~/server/workspaces/session')
    return addExistingWorkspace(data.folder)
  })

/** Probe a workspace again (after a drive was mounted). */
export const refreshWorkspace = createServerFn({ method: 'POST' })
  .validator((value: { id: string }) => v.parse(v.strictObject({ id }), value))
  .handler(async ({ data }): Promise<WorkspaceEntry> => {
    const { refreshWorkspace } = await import('~/server/workspaces/session')
    return refreshWorkspace(data.id)
  })

/** Re-point a workspace at other folders; moves nothing. Tabs on it return to the list. */
export const relocateWorkspace = createServerFn({ method: 'POST' })
  .validator((value: { id: string; paths: Partial<WorkspacePaths> }) => v.parse(v.strictObject({ id, paths }), value))
  .handler(async ({ data }): Promise<WorkspaceEntry> => {
    const { relocateWorkspace } = await import('~/server/workspaces/session')
    return relocateWorkspace(data.id, data.paths as Partial<WorkspacePaths>)
  })

export const renameWorkspace = createServerFn({ method: 'POST' })
  .validator((value: { id: string; name: string }) => v.parse(v.strictObject({ id, name }), value))
  .handler(async ({ data }): Promise<WorkspaceEntry> => {
    const { renameWorkspace } = await import('~/server/workspaces/session')
    return renameWorkspace(data.id, data.name)
  })

/** Remove from the list; its files stay where they are. */
export const forgetWorkspace = createServerFn({ method: 'POST' })
  .validator((value: { id: string }) => v.parse(v.strictObject({ id }), value))
  .handler(async ({ data }) => {
    const { forgetWorkspace } = await import('~/server/workspaces/session')
    await forgetWorkspace(data.id)
    return { ok: true as const }
  })

/** Delete a workspace for good, with its name typed. Every tab on it returns to the workspace list. */
export const deleteWorkspace = createServerFn({ method: 'POST' })
  .validator((value: { id: string; name: string }) => v.parse(v.strictObject({ id, name: v.pipe(v.string(), v.maxLength(NAME_CHARS * 2)) }), value))
  .handler(async ({ data }) => {
    const { deleteWorkspace } = await import('~/server/workspaces/session')
    return deleteWorkspace({ id: data.id, name: data.name })
  })

export const closeWorkspace = createServerFn({ method: 'POST' }).handler(async () => {
  const { closeWorkspace } = await import('~/server/workspaces/session')
  await closeWorkspace()
  return { ok: true as const }
})

/** Attach this tab to a workspace another tab already has open. */
export const mirrorWorkspace = createServerFn({ method: 'POST' })
  .validator((value: { id: string }) => v.parse(v.strictObject({ id }), value))
  .handler(async ({ data }): Promise<ActiveWorkspace> => {
    const { mirrorWorkspace } = await import('~/server/workspaces/session')
    return mirrorWorkspace(data.id)
  })

/** Workspaces already open in this app (in another tab, or this one), offered for mirroring. */
export const getMirrorableWorkspaces = createServerFn({ method: 'GET' }).handler(async (): Promise<ActiveWorkspace[]> => {
  const { mirrorableWorkspaces } = await import('~/server/workspaces/session')
  return mirrorableWorkspaces()
})

/** Stops every open workspace's work and asks Conductor to stop the AIStudio stack. */
export const shutdownAIStudio = createServerFn({ method: 'POST' }).handler(async () => {
  const { shutdownAIStudio } = await import('~/server/workspaces/session')
  await shutdownAIStudio()
  return { ok: true as const }
})

export const workspaceSessionQuery = queryOptions({
  queryKey: ['workspace-session'], meta: { ...APP_SCOPE, reads: [resources.session, resources.files('global', 'registry/'), resources.files('workspace', 'aistudio.workspace.json')] },
  queryFn: () => getWorkspaceSession(),
  refetchOnWindowFocus: true,
})
