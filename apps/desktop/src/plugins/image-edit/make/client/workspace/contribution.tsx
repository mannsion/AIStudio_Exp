import { useQuery, useQueryClient } from '@tanstack/react-query'
import { FolderPlus, Pencil, Plus, Trash2 } from 'lucide-react'
import { type ReactNode, useMemo, useState } from 'react'
import { Button } from '~/components/ui/button'
import { Modal } from '~/components/ui/modal'
import { errorMessage } from '~/lib/format'
import { closedBy, useImmediateAction, useMenuDialog } from '~/components/tree/menu-dialog'
import type { TreeMenuItem, TreeNode } from '~/components/tree/types'
import type { PluginHost } from '~/lib/plugins/host/contracts'
import { usePluginHost, usePluginHostSelector } from '~/lib/plugins/host/context'
import { imageLibraryCapability } from '~/lib/plugins/capabilities/image-library'
import type { DraggedPicture } from '~/lib/pictures/types'
import { fromElsewhere } from '~/lib/pictures/drag'
import { MAKE_HOME, makeSessionPage } from '~/plugins/image-edit/contracts/paths'
import { deleteImageFolder, deleteImageSession, imageSessionsQuery, moveImageItem } from '../api'
import { SessionGallery } from '../gallery/session-gallery'
import { useImageSession } from '../state/session-context'
import { SessionLibrary } from './session-library'
import { NewSessionDialog } from './new-session'
import { NewFolderDialog, RenameFolderDialog } from '../library/folder-dialogs'
import { FolderScopePage } from '../library/scope-page'
import { refreshLibrary, useImageLibrary } from '../library/hooks'
import { itemHref, libraryTree, pageItem, parseTreeItem, scopeHref, treeItemId } from '../library/tree'
import { ScratchImagePicker } from '../picker/scratch-image-picker'
import { AttachedImages } from '../picker/attached-images'
import { clearViewer } from '../viewer/viewer-store'
import { addPicturesToSession } from '../pictures'
import { scratchImageAttachmentContract } from '../../contracts/attachments'

/**
 * Image › Make's part of the Image plugin's workspace tree, routes and capability. The plugin module (client/module.tsx) puts
 * Make's items under its Make node and hands Make's item ids (`folder:`, `session:`) back here.
 */

/** Why a drag in the tree did nothing (a session that is working, a folder into itself, a picture that is gone). */
function ProblemDialog({ problem, onClose }: { problem: { title: string; text: string } | null; onClose: () => void }) {
  return <Modal open={problem !== null} onOpenChange={(open) => { if (!open) onClose() }} title={problem?.title ?? ''} description={problem?.text ?? ''} width="sm"
    footer={<Button size="sm" onClick={onClose}>OK</Button>} />
}

/** What Make gives the Image plugin's tree contribution; every handler answers false for an item that is not Make's. */
export type MakeTree = {
  /** Make's items (folders and sessions), once the library and sessions are read. */
  items: TreeNode[]
  /** Make's item for the page in front (a folder or the open session), else null. */
  selected: string | null
  href(itemId: string): string | null
  /** Make's node (`null`) or one of its items: its menu; null for an item that is not Make's. */
  menu(itemId: string | null): TreeMenuItem[] | null
  move(itemId: string, targetId: string): boolean
  dropPictures(itemId: string, pictures: DraggedPicture[]): boolean
  /** Where a failed move or picture drop is explained, and the dialogs its menu opens; render it once. */
  dialog: ReactNode
}

export function useMakeTree(enabled: boolean): MakeTree {
  const queryClient = useQueryClient()
  const host = usePluginHost()
  const [problem, setProblem] = useState<{ title: string; text: string } | null>(null)
  const dialogs = useMenuDialog()
  const immediate = useImmediateAction(dialogs.show)
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const current = useImageSession()
  const library = useImageLibrary()
  const sessions = useQuery({ ...imageSessionsQuery, enabled })
  // A tree delete takes effect at once: no confirmation dialog, the same cleanup the old dialog did.
  async function deleteSessionNow(id: string) {
    await deleteImageSession({ data: { sessionId: id } })
    const page = makeSessionPage(id)
    if (pathname === page) await host.navigation.open(MAKE_HOME)
    host.tabs.closeUnder(page)
    for (const key of [['image-session', id], ['scratch-images', id], ['scratch-image-metadata', id]]) queryClient.removeQueries({ queryKey: key })
    await queryClient.invalidateQueries({ queryKey: ['image-sessions'] })
    void queryClient.invalidateQueries({ queryKey: ['scratch-images', 'all'] })
  }
  async function deleteFolderNow(id: string) {
    const folders = library.data?.folders ?? []
    const folder = folders.find((entry) => entry.id === id)
    const parent = folder?.parent ? folders.find((entry) => entry.id === folder.parent) : undefined
    const page = scopeHref({ kind: 'folder', id })
    await deleteImageFolder({ data: { folderId: id } })
    refreshLibrary(queryClient)
    if (pathname === page) await host.navigation.open(parent ? scopeHref({ kind: 'folder', id: parent.id }) : MAKE_HOME)
    host.tabs.closeUnder(page)
  }
  // The tree is built once its two sources are read (else sessions would sit at the root while the folders load).
  const tree = useMemo(() => library.data && sessions.data
    ? libraryTree({ library: library.data, sessions: sessions.data })
    : [], [library.data, sessions.data])
  // Only what the tree shows decides when it is published again: a session's file changes all through an agent loop (its
  // updatedAt, its image count), and republishing on each would redraw the tree. Glyphs are functions, which JSON drops.
  const shown = JSON.stringify(tree, (key, value) => key === 'glyph' ? undefined : value)
  // eslint-disable-next-line react-hooks/exhaustive-deps -- `shown` decides; the tree it stands for is the one to publish
  const items = useMemo(() => tree, [shown])

  // a folder or session dropped onto a folder or the root
  async function move(item: { kind: 'session' | 'folder'; id: string }, into: string | null) {
    const now = item.kind === 'session' ? sessions.data?.find((session) => session.id === item.id) : library.data?.folders.find((folder) => folder.id === item.id)
    const place = now && ('parent' in now ? now.parent : now.folder)
    if (now && (place ?? null) === into) return
    try {
      await moveImageItem({ data: { item, folder: into } })
    } catch (error) {
      setProblem({ title: 'Nothing was moved', text: errorMessage(error) })
    } finally {
      refreshLibrary(queryClient)
      if (item.kind === 'session') void queryClient.invalidateQueries({ queryKey: ['image-session', item.id] })
      else void queryClient.invalidateQueries({ queryKey: ['image-session'] })
    }
  }

  const selected = pageItem(pathname) ?? (current.sessionId ? treeItemId.session(current.sessionId) : null)
  return useMemo<MakeTree>(() => ({
    items, selected,
    href: (itemId) => { const item = parseTreeItem(itemId); return item ? itemHref(item) : null },
    menu: (itemId) => {
      const newSession = (folder?: string): TreeMenuItem => ({ label: folder ? 'New session here' : 'New session', icon: Plus, quick: true,
        onSelect: () => dialogs.show((close) => <NewSessionDialog open onOpenChange={closedBy(close)} folder={folder} />) })
      const newFolder = (parent: string | null = null): TreeMenuItem => ({ label: parent ? 'New subfolder' : 'New folder', icon: FolderPlus, quick: true,
        onSelect: () => dialogs.show((close) => <NewFolderDialog open onOpenChange={closedBy(close)} parent={parent} />) })
      if (itemId === null) return [newSession(), newFolder()]
      const item = parseTreeItem(itemId)
      switch (item?.kind) {
        case 'folder': {
          const folder = library.data?.folders.find((entry) => entry.id === item.id)
          return [
            ...folder ? [newSession(folder.id), newFolder(folder.id),
              { label: 'Rename folder', icon: Pencil, onSelect: () => dialogs.show((close) => <RenameFolderDialog open onOpenChange={closedBy(close)} folder={folder} />) }] : [],
            { label: 'Delete folder', icon: Trash2, destructive: true, onSelect: () => immediate(() => deleteFolderNow(item.id)) },
          ]
        }
        case 'session': return [{ label: 'Delete session', icon: Trash2, destructive: true, onSelect: () => immediate(() => deleteSessionNow(item.id)) }]
        default: return null
      }
    },
    move: (itemId, targetId) => {
      const item = parseTreeItem(itemId)
      if (!item) return false
      // onto a folder: into it; onto anything else of Make's (a session, the Make node): the root
      const target = parseTreeItem(targetId)
      void move(item, target?.kind === 'folder' ? target.id : null)
      return true
    },
    // pictures dragged onto a session's row become images of it (copies, with their metadata)
    dropPictures: (itemId, pictures) => {
      const item = parseTreeItem(itemId)
      if (!item) return false
      if (item.kind !== 'session') return true
      // a picture dropped back onto its own session's row stays where it is
      const foreign = fromElsewhere(pictures, { sources: ['scratch-image'], container: item.id })
      if (foreign.length) addPicturesToSession(queryClient, item.id, foreign).then(
        (text) => { if (text) setProblem({ title: 'Pictures were not added', text }) },
        (error) => setProblem({ title: 'Pictures were not added', text: errorMessage(error) }),
      )
      return true
    },
    dialog: <>
      <ProblemDialog problem={problem} onClose={() => setProblem(null)} />
      {dialogs.dialog}
    </>,
  // eslint-disable-next-line react-hooks/exhaustive-deps -- `move` reads the newest library and sessions when it runs
  }), [queryClient, items, selected, problem, library.data, sessions.data, dialogs.show, dialogs.dialog, host, pathname, immediate])
}

/** Make provides the `image-library@1` picker and attachments UI; the viewer's windows close with the plugin. */
export function activateMake(host: PluginHost) {
  const remove = host.capabilities.provide(imageLibraryCapability, {
    Picker: (props) => host.views.render(<ScratchImagePicker {...props} onPick={(images) => props.onPick(images.map((image) => ({ ...image, attachment: scratchImageAttachmentContract.payload({ kind: 'scratch-image', sessionId: image.sessionId, imageId: image.imageId }) })))} />),
    Attachments: (props) => host.views.render(<AttachedImages {...props} />),
  })
  return () => { remove(); clearViewer() }
}

export const makeRoutes = [
  { path: MAKE_HOME, Component: SessionLibrary },
  { path: `${MAKE_HOME}/folders/$folderId`, Component: FolderScopePage },
  { path: `${MAKE_HOME}/$sessionId`, Component: SessionGallery },
]
