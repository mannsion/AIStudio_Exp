import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Images, ImagePlus, Layers, Palette, Plus, ScanSearch, Trash2, WandSparkles } from 'lucide-react'
import { useMemo } from 'react'
import { closedBy, useImmediateAction, useMenuDialog } from '~/components/tree/menu-dialog'
import type { TreeMenuItem } from '~/components/tree/types'
import type { TreeNode } from '~/components/tree/types'
import { JudgeSettingsSection } from '~/components/judging/judge-settings'
import { imageImportCapability } from '~/lib/plugins/capabilities/image-import'
import type { DraggedPicture } from '~/lib/pictures/types'
import type { PluginClientModule } from '~/lib/plugins/host/contracts'
import { usePluginDocks, usePluginHost, usePluginHostSelector, usePluginWorkspace } from '~/lib/plugins/host/context'
import { IMPORT_HOME } from '../contracts/import'
import { BULK_HOME, boardPage, DETAIL_HOME, detailPage, IMAGE_HOME, imagePlace, MAKE_HOME } from '../contracts/paths'
import { ImageSessionDock } from '../make/client/agent/image-agent-panel'
import { ImageSessionProvider } from '../make/client/state/session-context'
import { activateMake, makeRoutes, useMakeTree } from '../make/client/workspace/contribution'
import { deleteEditBoard, editBoardsQuery } from './api'
import { dropOnImageTree } from './tree-drops'
import { EditAgentDock } from './agent/edit-agent-panel'
import { BoardPage } from './board/board-page'
import { NewBoardDialog } from './boards/board-dialogs'
import { BoardsPage } from './boards/boards-page'
import { DetailAgentDock } from './detail/agent/detail-agent-panel'
import { DetailSessionPage } from './detail/session-page'
import { NewDetailSessionDialog } from './detail/session-dialogs'
import { DetailSessionsPage } from './detail/sessions-page'
import { deleteDetailSession, detailSessionsQuery } from './detail-api'
import { ImageHome } from './home'
import { ImportPage } from './import/import-page'
import { ImportPicker } from './import/picker'
import { SendToDetailHost } from './send-to-detail'
import { EditTabLabel } from './workspace/tab-label'

/**
 * The plugin's own items; a board is `board:<id>` under Bulk and a session `detail:<id>` under Detail. Make's items under its
 * node (`folder:`, `session:`) are Make's own (make/client/workspace/contribution.tsx).
 */
const MAKE = 'make'
const IMPORT = 'import'
const EDIT = 'edit'
const BULK = 'bulk'
const DETAIL = 'detail'
const BOARD_ITEM = 'board:'
const SESSION_ITEM = 'detail:'

/** The page an Import or Edit item of the tree opens (Make's own items open where Make says). */
function hrefOf(itemId: string | null): string {
  if (itemId === MAKE) return MAKE_HOME
  if (itemId === IMPORT) return IMPORT_HOME
  if (itemId === BULK) return BULK_HOME
  if (itemId === DETAIL) return DETAIL_HOME
  if (itemId?.startsWith(BOARD_ITEM)) return boardPage(itemId.slice(BOARD_ITEM.length))
  if (itemId?.startsWith(SESSION_ITEM)) return detailPage(itemId.slice(SESSION_ITEM.length))
  return IMAGE_HOME
}

/**
 * The right dock of the page in front: the image agent (in a session) or the sessions agent beside Make's pages, the Detail agent
 * beside Detail's, the edit agent beside Bulk's; Import and the home have none.
 */
function ImageDock({ part }: { part: 'make' | 'bulk' | 'detail' }) {
  return part === 'make' ? <ImageSessionDock /> : part === 'detail' ? <DetailAgentDock /> : <EditAgentDock />
}

/**
 * The plugin's place in the workspace tree: Import; Make with its folders and sessions; and Edit with
 * Bulk and its boards, and Detail and its sessions.
 */
function Contributions() {
  const host = usePluginHost()
  const workspace = usePluginHostSelector((state) => state.workspace)
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const boards = useQuery({ ...editBoardsQuery, enabled: Boolean(workspace) })
  const sessions = useQuery({ ...detailSessionsQuery, enabled: Boolean(workspace) })
  const make = useMakeTree(Boolean(workspace))
  const dialogs = useMenuDialog()
  const queryClient = useQueryClient()
  const immediate = useImmediateAction(dialogs.show)
  // A tree delete takes effect at once: no confirmation dialog, the same cleanup the old dialog did.
  async function deleteBoardNow(id: string) {
    await deleteEditBoard({ data: { boardId: id } })
    const page = boardPage(id)
    if (pathname === page) await host.navigation.open(BULK_HOME)
    host.tabs.closeUnder(page)
    for (const key of [['edit-board', id], ['edit-stack', id]]) queryClient.removeQueries({ queryKey: key })
    await queryClient.invalidateQueries({ queryKey: ['edit-boards'] })
  }
  async function deleteDetailNow(id: string) {
    await deleteDetailSession({ data: { sessionId: id } })
    const page = detailPage(id)
    if (pathname === page) await host.navigation.open(DETAIL_HOME)
    host.tabs.closeUnder(page)
    queryClient.removeQueries({ predicate: (query) => query.queryKey.includes(id) })
    await queryClient.invalidateQueries({ queryKey: detailSessionsQuery.queryKey })
  }
  // a primitive from the selector: the dock is published again only when the part changes, not on every navigation
  const dockPart = usePluginHostSelector((state) => { const part = imagePlace(state.location.pathname).part; return part === 'make' || part === 'bulk' || part === 'detail' ? part : null })
  usePluginDocks(useMemo(() => dockPart ? { right: <ImageDock part={dockPart} /> } : null, [dockPart]))
  // Only what the tree shows decides when it is published again: counts change all through a queue's work.
  const shownBoards = JSON.stringify(boards.data?.map((board) => [board.id, board.name]) ?? [])
  const shownSessions = JSON.stringify(sessions.data?.map((item) => [item.id, item.name]) ?? [])
  const items = useMemo<TreeNode[]>(() => [{
    id: IMPORT, label: 'Import', glyph: ImagePlus, rank: 0, searchText: 'import pictures files folders upload',
  }, {
    id: MAKE, label: 'Make', glyph: Palette, rank: 1, searchText: 'make generate sessions engines folders scratchpad',
    children: make.items,
  }, {
    id: EDIT, label: 'Edit', glyph: WandSparkles, rank: 2, searchText: 'edit bulk detail boards sessions pictures',
    children: [
      {
        id: BULK, label: 'Bulk', glyph: Layers, rank: 0, searchText: 'bulk boards stacks',
        children: (JSON.parse(shownBoards) as [string, string][]).map(([id, name]) => ({ id: `${BOARD_ITEM}${id}`, label: name, glyph: Images, pictures: true, searchText: name })),
      },
      {
        id: DETAIL, label: 'Detail', glyph: ScanSearch, rank: 1, searchText: 'detail sessions references',
        children: (JSON.parse(shownSessions) as [string, string][]).map(([id, name]) => ({ id: `${SESSION_ITEM}${id}`, label: name, glyph: ScanSearch, pictures: true, searchText: name })),
      },
    ],
  }], [make.items, shownBoards, shownSessions])
  const place = imagePlace(pathname)
  const selected = place.part === 'make' ? make.selected ?? MAKE
    : place.part === 'import' ? IMPORT
    : place.part === 'bulk' ? place.id ? `${BOARD_ITEM}${place.id}` : BULK
    : place.part === 'detail' ? place.id ? `${SESSION_ITEM}${place.id}` : DETAIL
    : null
  usePluginWorkspace(useMemo(() => ({
    items, selected,
    open: (itemId: string | null) => void host.navigation.open((itemId && make.href(itemId)) ?? hrefOf(itemId)),
    move: (itemId: string, targetId: string) => void make.move(itemId, targetId),
    dropPictures: (itemId: string | null, dropped: DraggedPicture[]) => itemId && make.dropPictures(itemId, dropped) ? undefined : dropOnImageTree(host, itemId, dropped),
    menu: (itemId: string | null): TreeMenuItem[] => {
      if (itemId === MAKE) return make.menu(null) ?? []
      const own = itemId ? make.menu(itemId) : null
      if (own) return own
      if (itemId === BULK) return [{ label: 'New board', icon: Plus, quick: true, onSelect: () => dialogs.show((close) => <NewBoardDialog open onOpenChange={closedBy(close)} />) }]
      if (itemId === DETAIL) return [{ label: 'New Detail session', icon: Plus, quick: true, onSelect: () => dialogs.show((close) => <NewDetailSessionDialog open onOpenChange={closedBy(close)} />) }]
      if (itemId?.startsWith(BOARD_ITEM)) {
        const boardId = itemId.slice(BOARD_ITEM.length)
        return [{ label: 'Delete board', icon: Trash2, destructive: true, onSelect: () => immediate(() => deleteBoardNow(boardId)) }]
      }
      if (itemId?.startsWith(SESSION_ITEM)) {
        const sessionId = itemId.slice(SESSION_ITEM.length)
        return [{ label: 'Delete Detail session', icon: Trash2, destructive: true, onSelect: () => immediate(() => deleteDetailNow(sessionId)) }]
      }
      return []
    },
  }), [host, items, selected, make, dialogs.show, pathname, queryClient, immediate]))
  return <>
    <SendToDetailHost />
    {make.dialog}
    {dialogs.dialog}
  </>
}

export const imageEditPlugin: PluginClientModule = {
  id: 'image-edit', icon: WandSparkles, TabLabel: EditTabLabel, Provider: ImageSessionProvider, Contributions,
  Settings: JudgeSettingsSection,
  activate: (host) => {
    const removeImport = host.capabilities.provide(imageImportCapability, {
      Picker: (props) => host.views.render(<ImportPicker {...props} />), importPage: IMPORT_HOME,
    })
    const removeMake = activateMake(host)
    return () => { removeImport(); removeMake() }
  },
  routes: [
    { path: IMAGE_HOME, Component: ImageHome },
    ...makeRoutes,
    { path: IMPORT_HOME, Component: ImportPage },
    { path: BULK_HOME, Component: BoardsPage },
    { path: DETAIL_HOME, Component: DetailSessionsPage },
    { path: `${BULK_HOME}/$boardId`, Component: BoardPage },
    { path: `${DETAIL_HOME}/$sessionId`, Component: DetailSessionPage },
  ],
}
