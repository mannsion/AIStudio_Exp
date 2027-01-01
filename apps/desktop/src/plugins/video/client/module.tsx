import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Clapperboard, FileText, FlaskConical, Library, Pencil, Plus, ScrollText, Trash2, Video, Zap } from 'lucide-react'
import { useMemo } from 'react'
import { closedBy, useImmediateAction, useMenuDialog } from '~/components/tree/menu-dialog'
import type { TreeNode } from '~/components/tree/types'
import type { DraggedPicture } from '~/lib/pictures/types'
import type { PluginClientModule } from '~/lib/plugins/host/contracts'
import { defineTabLabel } from '~/lib/plugins/tab-label'
import { usePluginDocks, usePluginHost, usePluginHostSelector, usePluginWorkspace } from '~/lib/plugins/host/context'
import { H3TEST_HOME, h3testPage, LIBRARY_PAGE, SCRATCH_HOME, scratchPage, SCRIPTS_HOME, scriptsPage, VIDEO_HOME, videoPlace } from '../contracts/paths'
import { H3TestHome, NewH3TestDialog, RenameH3TestDialog } from '../h3test/client/home/h3test-home'
import { H3TestPage } from '../h3test/client/page/h3test-page'
import { ScriptsAgentDock } from '../scripts/client/agent/scripts-agent-dock'
import { scriptsCalls } from '../scripts/client/calls'
import { ScriptsHome } from '../scripts/client/home/scripts-home'
import { ScriptsPage } from '../scripts/client/page/scripts-page'
import { scriptsListQuery } from '../scripts/client/queries'
import { NewScriptsDialog } from '../scripts/client/workspace/dialogs'
import { useScriptsName } from '../scripts/client/workspace/tab-label'
import { VideoAgentDock } from '../scratch/client/agent'
import { scratchListQuery } from '../scratch/client/api'
import { scratchCalls } from '../scratch/client/calls'
import { ScratchHome } from '../scratch/client/home/scratch-home'
import { ScratchPage } from '../scratch/client/page/scratch-page'
import { NewScratchDialog } from '../scratch/client/workspace/dialogs'
import { LibraryPage } from './library-page'
import { SendToH3TestHost } from './send-to-h3test'
import { VideoHome } from './video-home'
import { fromElsewhere } from '~/lib/pictures/drag'
import { ErrorBoundary } from '~/components/ui/error-boundary'

/** The Video node's own items; a session is `scratch:<id>` under Scratch, `h3t:<id>` under H3Test and `scr:<id>` under Scripts. */
const SCRATCH = 'scratch'
const H3TEST = 'h3test'
const SCRIPTS = 'scripts'
const LIBRARY = 'library'
const SESSION_ITEM = 'scratch:'
const TEST_ITEM = 'h3t:'
const SCRIPT_ITEM = 'scr:'

/** The page an item of the Video node opens. */
function hrefOf(itemId: string | null): string {
  if (itemId === SCRATCH) return SCRATCH_HOME
  if (itemId === H3TEST) return H3TEST_HOME
  if (itemId === SCRIPTS) return SCRIPTS_HOME
  if (itemId === LIBRARY) return LIBRARY_PAGE
  if (itemId?.startsWith(SESSION_ITEM)) return scratchPage(itemId.slice(SESSION_ITEM.length))
  if (itemId?.startsWith(TEST_ITEM)) return h3testPage(itemId.slice(TEST_ITEM.length))
  if (itemId?.startsWith(SCRIPT_ITEM)) return scriptsPage(itemId.slice(SCRIPT_ITEM.length))
  return VIDEO_HOME
}

/**
 * The right dock of the page in front: Scratch's (and H3Test's) Bit beside a scratch or H3Test session, Scripts' Bit beside a
 * script.
 */
function VideoDock() {
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const part = videoPlace(pathname).part
  return part === 'scripts' ? <ErrorBoundary label="Bit" variant="banner"><ScriptsAgentDock /></ErrorBoundary> : <VideoAgentDock />
}

/** Pictures dropped on a scratch row go into its bin (copied, keeping each picture's metadata). */
async function dropPictures(itemId: string | null, items: DraggedPicture[]) {
  // a picture dropped back onto its own session stays where it is
  if (itemId?.startsWith(SESSION_ITEM) || itemId?.startsWith(TEST_ITEM)) {
    const sessionId = itemId.slice(itemId.startsWith(TEST_ITEM) ? TEST_ITEM.length : SESSION_ITEM.length)
    const pictures = fromElsewhere(items, { sources: ['scratch-media'], container: sessionId }).map((item) => item.ref)
    if (pictures.length) await scratchCalls.importPictures(sessionId, pictures)
  }
}

/** The plugin's place in the workspace tree: Scratch and its sessions, H3Test and its sessions (which take pictures dropped on their row), Scripts and its scripts, and the Library. */
function Contributions() {
  const host = usePluginHost()
  const workspace = usePluginHostSelector((state) => state.workspace)
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const dialogs = useMenuDialog()
  const queryClient = useQueryClient()
  const immediate = useImmediateAction(dialogs.show)
  // A tree delete takes effect at once: no confirmation dialog, the same cleanup the old dialog did.
  async function deleteScratchNow(sessionId: string, page: string, home: string) {
    await scratchCalls.remove(sessionId)
    if (pathname === page) await host.navigation.open(home)
    host.tabs.closeUnder(page)
    queryClient.removeQueries({ predicate: (query) => query.queryKey.includes(sessionId) })
    await queryClient.invalidateQueries({ queryKey: scratchListQuery().queryKey })
  }
  async function deleteScriptNow(sessionId: string) {
    await scriptsCalls.remove(sessionId)
    const page = scriptsPage(sessionId)
    if (pathname === page) await host.navigation.open(SCRIPTS_HOME)
    host.tabs.closeUnder(page)
    queryClient.removeQueries({ predicate: (query) => query.queryKey.includes(sessionId) })
    await queryClient.invalidateQueries({ queryKey: scriptsListQuery().queryKey })
  }
  const sessions = useQuery({ ...scratchListQuery(), enabled: Boolean(workspace) })
  const scripts = useQuery({ ...scriptsListQuery(), enabled: Boolean(workspace) })
  // Bit's dock exists only beside a session: the home, the lists and the Library have no side panel (and so no toggle)
  const docked = Boolean(videoPlace(pathname).id)
  usePluginDocks(useMemo(() => ({ right: docked ? <VideoDock /> : false }), [docked]))
  // only what the tree shows decides when it is published again (a session's file changes all through a take)
  const shownSessions = JSON.stringify(sessions.data?.filter((item) => item.kind !== 'test').map((item) => [item.id, item.name]) ?? [])
  const shownTests = JSON.stringify(sessions.data?.filter((item) => item.kind === 'test').map((item) => [item.id, item.name]) ?? [])
  const shownScripts = JSON.stringify(scripts.data?.map((item) => [item.id, item.name]) ?? [])
  const items = useMemo<TreeNode[]>(() => [
    {
      id: SCRATCH, label: 'Scratch', glyph: FlaskConical, rank: 0, searchText: 'scratch clips takes h3',
      children: (JSON.parse(shownSessions) as [string, string][]).map(([id, name]) => ({ id: `${SESSION_ITEM}${id}`, label: name, glyph: Clapperboard, searchText: name, pictures: true })),
    },
    {
      id: H3TEST, label: 'H3Test', glyph: Zap, rank: 1, searchText: 'h3test h3 test shot fastest turbo quality',
      children: (JSON.parse(shownTests) as [string, string][]).map(([id, name]) => ({ id: `${TEST_ITEM}${id}`, label: name, glyph: Zap, searchText: name, pictures: true })),
    },
    {
      id: SCRIPTS, label: 'Scripts', glyph: ScrollText, rank: 2, searchText: 'scripts stories scenes shots world characters timeline',
      children: (JSON.parse(shownScripts) as [string, string][]).map(([id, name]) => ({ id: `${SCRIPT_ITEM}${id}`, label: name, glyph: FileText, searchText: name })),
    },
    { id: LIBRARY, label: 'Library', glyph: Library, rank: 4, searchText: 'library renders takes videos' },
  ], [shownSessions, shownTests, shownScripts])
  const place = videoPlace(pathname)
  const selected = place.part === 'scratch' ? place.id ? `${SESSION_ITEM}${place.id}` : SCRATCH
    : place.part === 'h3test' ? place.id ? `${TEST_ITEM}${place.id}` : H3TEST
    : place.part === 'scripts' ? place.id ? `${SCRIPT_ITEM}${place.id}` : SCRIPTS
    : place.part === 'library' ? LIBRARY : null
  usePluginWorkspace(useMemo(() => ({
    items, selected,
    open: (itemId: string | null) => void host.navigation.open(hrefOf(itemId)),
    dropPictures,
    menu: (itemId: string | null) => {
      if (itemId === SCRATCH) return [{ label: 'New scratch', icon: Plus, quick: true, onSelect: () => dialogs.show((close) => <NewScratchDialog open onOpenChange={closedBy(close)} />) }]
      if (itemId === H3TEST) return [{ label: 'New session', icon: Plus, quick: true, onSelect: () => dialogs.show((close) => <NewH3TestDialog open onOpenChange={closedBy(close)} />) }]
      if (itemId === SCRIPTS) return [{ label: 'New script', icon: Plus, quick: true, onSelect: () => dialogs.show((close) => <NewScriptsDialog open onOpenChange={closedBy(close)} />) }]
      if (itemId?.startsWith(SESSION_ITEM)) {
        const sessionId = itemId.slice(SESSION_ITEM.length)
        return [{ label: 'Delete scratch', icon: Trash2, destructive: true, onSelect: () => immediate(() => deleteScratchNow(sessionId, scratchPage(sessionId), SCRATCH_HOME)) }]
      }
      if (itemId?.startsWith(TEST_ITEM)) {
        const sessionId = itemId.slice(TEST_ITEM.length)
        const name = items.find((item) => item.id === H3TEST)?.children?.find((child) => child.id === itemId)?.label ?? ''
        return [
          { label: 'Rename session', icon: Pencil, onSelect: () => dialogs.show((close) => <RenameH3TestDialog sessionId={sessionId} name={name} onClose={close} />) },
          { label: 'Delete session', icon: Trash2, destructive: true, onSelect: () => immediate(() => deleteScratchNow(sessionId, h3testPage(sessionId), H3TEST_HOME)) },
        ]
      }
      if (itemId?.startsWith(SCRIPT_ITEM)) {
        const sessionId = itemId.slice(SCRIPT_ITEM.length)
        return [{ label: 'Delete script', icon: Trash2, destructive: true, onSelect: () => immediate(() => deleteScriptNow(sessionId)) }]
      }
      return []
    },
  }), [host, items, selected, dialogs.show, pathname, queryClient, immediate]))
  return <>{dialogs.dialog}<SendToH3TestHost /></>
}

/** A scratch session's name for its tab label (undefined while the list loads). */
function useScratchName(sessionId: string): string | undefined {
  return useQuery(scratchListQuery()).data?.find((item) => item.id === sessionId)?.name
}

/** An H3Test session's name for its tab label (undefined while the list loads). */
function useH3TestName(sessionId: string): string | undefined {
  return useQuery(scratchListQuery()).data?.find((item) => item.id === sessionId)?.name
}

type Part = ReturnType<typeof videoPlace>['part']

/** The id of the session a path shows when it is of this part, else null. */
const itemOf = (part: Part) => (path: string) => {
  const place = videoPlace(path)
  return place.part === part && place.id ? place.id : null
}

/** '' when a path is this part's own page (its list), else null. */
const placeOf = (part: Part) => (path: string) => videoPlace(path).part === part ? '' : null

/** A center tab's label: Video, Scratch, H3Test, a session's name, Scripts, a script's name, or Library. */
const VideoTabLabel = defineTabLabel([
  { match: itemOf('scratch'), useName: useScratchName, fallback: 'Scratch' },
  { match: itemOf('h3test'), useName: useH3TestName, fallback: 'H3Test' },
  { match: itemOf('scripts'), useName: useScriptsName, fallback: 'Script' },
  { match: placeOf('scratch'), fallback: 'Scratch' },
  { match: placeOf('h3test'), fallback: 'H3Test' },
  { match: placeOf('scripts'), fallback: 'Scripts' },
  { match: placeOf('library'), fallback: 'Library' },
], 'Video')

export const videoPlugin: PluginClientModule = {
  id: 'video', icon: Video, TabLabel: VideoTabLabel, Contributions,
  routes: [
    { path: VIDEO_HOME, Component: VideoHome },
    { path: SCRATCH_HOME, Component: ScratchHome },
    { path: H3TEST_HOME, Component: H3TestHome },
    { path: SCRIPTS_HOME, Component: ScriptsHome },
    { path: LIBRARY_PAGE, Component: LibraryPage },
    { path: `${SCRATCH_HOME}/$sessionId`, Component: ScratchPage },
    { path: `${H3TEST_HOME}/$sessionId`, Component: H3TestPage },
    { path: `${SCRIPTS_HOME}/$sessionId`, Component: ScriptsPage },
  ],
}
