import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useCallback } from 'react'
import { NewFolderDialog as CreateFolderDialog, RenameFolderDialog as EditFolderDialog, type FolderDescribe, type FolderValues } from '~/components/library/folder-dialogs'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { plural } from '~/lib/format'
import { usePluginHost, usePluginHostSelector } from '~/lib/plugins/host/context'
import { createImageFolder, deleteImageFolder, imageSessionsQuery, updateImageFolder } from '~/plugins/image-edit/make/client/api'
import type { ImageFolder } from '~/plugins/image-edit/make/contracts/types'
import { folderPath } from '~/plugins/image-edit/make/domain/scopes'
import { refreshLibrary, useImageLibrary } from './hooks'
import { scopeHref } from './tree'
import { MAKE_HOME } from '~/plugins/image-edit/contracts/paths'

/** The description field of the new-folder dialog. */
const DESCRIBE: FolderDescribe = { placeholder: 'What goes in it, optional' }

/** Creates a folder, or a subfolder (`parent`); opens the new folder's page. */
export function NewFolderDialog({ open, onOpenChange, parent = null }: { open: boolean; onOpenChange: (open: boolean) => void; parent?: string | null }) {
  const host = usePluginHost()
  const queryClient = useQueryClient()
  const library = useImageLibrary()
  const where = (library.data ? folderPath(library.data, parent).map((folder) => folder.name) : []).join(' › ')
  const create = useCallback(async ({ name, description }: FolderValues) => {
    const folder = await createImageFolder({ data: { name, parent, description } })
    refreshLibrary(queryClient)
    await host.navigation.open(scopeHref({ kind: 'folder', id: folder.id }))
  }, [host, queryClient, parent])
  return <CreateFolderDialog open={open} onOpenChange={onOpenChange} title={parent ? 'New subfolder' : 'New folder'} intro="Its sessions and subfolders share its setup and rules."
    describe={DESCRIBE} namePlaceholder="e.g. Rangers" where={where} create={create} />
}

/** Edits a folder's name and description (its place and contents stay). */
export function RenameFolderDialog({ open, onOpenChange, folder }: { open: boolean; onOpenChange: (open: boolean) => void; folder: ImageFolder }) {
  const queryClient = useQueryClient()
  const save = useCallback(async ({ name, description }: FolderValues) => {
    await updateImageFolder({ data: { folderId: folder.id, name, description } })
    refreshLibrary(queryClient)
  }, [queryClient, folder.id])
  return <EditFolderDialog open={open} onOpenChange={onOpenChange} title="Edit folder" intro="Its name and description." describe={true} folder={folder} save={save} />
}

/**
 * Confirms deleting a folder. Only the folder goes: its sessions and subfolders move to its parent folder, or to the root. When its own page is open, the page moves to where the folder was; its tab closes.
 */
export function DeleteFolderDialog({ folderId, onClose }: { folderId: string | null; onClose: () => void }) {
  const library = useImageLibrary()
  const sessions = useQuery(imageSessionsQuery)
  const queryClient = useQueryClient()
  const host = usePluginHost()
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const folders = library.data?.folders ?? []
  const folder = folders.find((item) => item.id === folderId)
  const parent = folder?.parent ? folders.find((item) => item.id === folder.parent) : undefined
  const held = folder ? (sessions.data ?? []).filter((session) => session.folder === folder.id).length : 0
  const inside = folder ? folders.filter((item) => item.parent === folder.id).length : 0
  const destination = parent ? `"${parent.name}"` : 'the root'
  const parentHref = parent ? scopeHref({ kind: 'folder', id: parent.id }) : MAKE_HOME

  async function remove(id: string) {
    const page = scopeHref({ kind: 'folder', id })
    await deleteImageFolder({ data: { folderId: id } })
    refreshLibrary(queryClient)
    if (pathname === page) await host.navigation.open(parentHref)
    host.tabs.closeUnder(page)
  }

  return <ConfirmDialog
    open={Boolean(folderId)}
    onOpenChange={(open) => { if (!open) onClose() }}
    destructive
    title={`Delete ${folder?.name ?? 'this folder'}?`}
    description={folder
      ? <>It holds {plural(held, 'session')} and {plural(inside, 'subfolder')}. They move to {destination}. Nothing else is deleted.</>
      : 'This folder no longer exists.'}
    confirmLabel="Delete folder"
    onConfirm={() => folderId ? remove(folderId) : undefined}
  />
}
