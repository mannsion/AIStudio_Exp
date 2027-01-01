import type { TreeNode } from '~/components/tree/types'
import type { ImageFolder, ImageLibrary, ImageSessionSummary, ScopeKey } from '~/plugins/image-edit/make/contracts/types'
import { MAKE_FOLDER_ROUTE, makeFolderPage, makeSessionPage } from '~/plugins/image-edit/contracts/paths'

/**
 * The workspace tree's items under Image › Make (pure). Folders nest and hold sessions; root folders and root sessions sit
 * directly under Make. Ranks order each group (folders, then sessions) and the explorer sorts alphabetically within a rank.
 * Folders drop onto folders and the root, sessions drag (`drag`/`drop`). Sessions take picture drags on their row
 * (`pictures`): the contribution's `dropPictures` copies them in.
 */

/** Item ids within the plugin: each kind has its prefix, so Make's items never meet Edit's or Import's. */
export const treeItemId = {
  folder: (folderId: string) => `folder:${folderId}`,
  session: (sessionId: string) => `session:${sessionId}`,
}

export type TreeItem = { kind: 'folder' | 'session'; id: string }

/** A Make item of the tree, or null for an id that is not one (an Edit or Import item). */
export function parseTreeItem(itemId: string): TreeItem | null {
  for (const kind of ['folder', 'session'] as const) if (itemId.startsWith(`${kind}:`)) return { kind, id: itemId.slice(kind.length + 1) }
  return null
}

export function scopeHref(scope: ScopeKey): string {
  return scope.kind === 'folder' ? makeFolderPage(scope.id) : makeSessionPage(scope.id)
}

/** Where a Make item opens: its page. */
export function itemHref(item: TreeItem): string {
  return scopeHref({ kind: item.kind, id: item.id })
}

/** The tree item of the folder page a path shows, else null (a session's page is selected by its own item). */
export function pageItem(pathname: string): string | null {
  const folder = MAKE_FOLDER_ROUTE.exec(pathname)?.[1]
  return folder ? treeItemId.folder(decodeURIComponent(folder)) : null
}

const RANK = { folder: 0, session: 1 }

function add<T>(map: Map<string, T[]>, key: string, item: T) {
  const list = map.get(key)
  if (list) list.push(item)
  else map.set(key, [item])
}

/**
 * The tree for the folders and sessions. A folder sits under its parent (else at the root), a session in its folder (else
 * at the root, also when its folder is gone).
 */
export function libraryTree({ library, sessions }: { library: ImageLibrary; sessions: readonly ImageSessionSummary[] }): TreeNode[] {
  const folders = new Map(library.folders.map((folder) => [folder.id, folder]))
  const roots: ImageFolder[] = []
  const subfolders = new Map<string, ImageFolder[]>() // by parent folder id
  for (const folder of folders.values()) {
    if (folder.parent && folders.has(folder.parent)) add(subfolders, folder.parent, folder)
    else roots.push(folder)
  }

  // Only folders a chain leads down to from the root are shown; folders in a loop of parents are not (their sessions then
  // sit at the root).
  const shown = new Set<string>()
  const reach = (folder: ImageFolder) => {
    shown.add(folder.id)
    for (const child of subfolders.get(folder.id) ?? []) reach(child)
  }
  for (const folder of roots) reach(folder)

  const placed = new Map<string, ImageSessionSummary[]>()
  const rootSessions: ImageSessionSummary[] = []
  for (const session of sessions) {
    if (session.folder && shown.has(session.folder)) add(placed, session.folder, session)
    else rootSessions.push(session)
  }

  const sessionNodes = (list: ImageSessionSummary[] = []): TreeNode[] => list.map((session) => ({
    id: treeItemId.session(session.id), label: session.name, icon: 'images', rank: RANK.session, drag: true, pictures: true,
    searchText: `${session.concept} ${session.description} ${session.tags.join(' ')}`,
  }))

  function folderNode(folder: ImageFolder): TreeNode {
    return {
      id: treeItemId.folder(folder.id), label: folder.name, icon: 'folder', rank: RANK.folder, searchText: folder.description, drag: true, drop: true,
      children: [...(subfolders.get(folder.id) ?? []).map(folderNode), ...sessionNodes(placed.get(folder.id))],
    }
  }

  return [...roots.map(folderNode), ...sessionNodes(rootSessions)]
}
