import { useQueryClient } from '@tanstack/react-query'
import { useEngines } from '~/lib/catalog/context'
import { FlaskConical, FolderPlus, Pencil, Plus, Trash2 } from 'lucide-react'
import { useMemo, useState } from 'react'
import { closedBy, useImmediateAction, useMenuDialog } from '~/components/tree/menu-dialog'
import type { TreeMenuItem } from '~/components/tree/types'
import { Button } from '~/components/ui/button'
import { Modal } from '~/components/ui/modal'
import { errorMessage } from '~/lib/format'
import type { PluginClientModule } from '~/lib/plugins/host/contracts'
import { usePluginDocks, usePluginHost, usePluginHostSelector, usePluginWorkspace } from '~/lib/plugins/host/context'
import { deleteForgeFolder, deleteForgeSession, moveForgeItem } from './api'
import { ForgeAgentDock } from './agent/forge-agent-panel'
import { HomePage } from './home/home-page'
import { NewFolderDialog, NewSessionDialog, RenameFolderDialog } from './library/dialogs'
import { refreshForge, useForgeLibrary, useForgeLines, useForgeSessions } from './library/hooks'
import { FolderPage, LinePage } from './library/scope-pages'
import { MERGE_HREF, folderHref, forgeTree, itemHref, lineHref, mergeHref, pageItem, parseTreeItem, sessionHref } from './library/tree'
import type { MergeArchitectureId } from '~/plugins/model-studio/contracts/merge'
import { MergeAgentDock } from './merge/agent-dock'
import { NewExperimentDialog } from './merge/experiment-bar'
import { deleteMergeExperiment } from './merge/api'
import { refreshMerge, useMergeLibrary } from './merge/hooks'
import { MergePage } from './merge/page'
import { isMergePath } from './merge/state'
import { ForgeSessionPage } from './session/session-page'
import { useCurrentForgeSessionId } from './state/current-session'
import { StudioTabLabel } from './workspace/tab-label'

/** Why a drag in the tree did not move anything (a session that is working, a folder into itself). */
function MoveProblemDialog({ problem, onClose }: { problem: string | null; onClose: () => void }) {
  return <Modal open={problem !== null} onOpenChange={(open) => { if (!open) onClose() }} title="Nothing was moved" description={problem ?? ''} width="sm"
    footer={<Button size="sm" onClick={onClose}>OK</Button>} />
}

/** The plugin's place in the workspace tree: LoRA Forge (lines › folders › sessions) and Merge Exp. The right dock holds the Merge agent on Merge Exp pages, else the forge agent. */
function Contributions() {
  const host = usePluginHost()
  const queryClient = useQueryClient()
  const [problem, setProblem] = useState<string | null>(null)
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const current = useCurrentForgeSessionId()
  const { lines } = useForgeLines()
  const library = useForgeLibrary()
  const sessions = useForgeSessions()
  const merge = useMergeLibrary()
  const engines = useEngines()
  const onMerge = isMergePath(pathname)
  const dialogs = useMenuDialog()
  const immediate = useImmediateAction(dialogs.show)
  // A tree delete takes effect at once: no confirmation dialog, the same cleanup the old dialog did.
  async function deleteForgeSessionNow(id: string) {
    const session = sessions.data?.find((entry) => entry.id === id)
    await deleteForgeSession({ data: { sessionId: id } })
    const page = sessionHref(id)
    if (pathname === page) await host.navigation.open(session ? lineHref(session.line) : '/studio')
    host.tabs.closeUnder(page)
    for (const key of [['forge-session', id], ['forge-render', id]]) queryClient.removeQueries({ queryKey: key })
    refreshForge(queryClient)
  }
  async function deleteForgeFolderNow(id: string) {
    const folders = library.data?.folders ?? []
    const folder = folders.find((entry) => entry.id === id)
    const parent = folder?.parent ? folders.find((entry) => entry.id === folder.parent) : undefined
    const page = folderHref(id)
    await deleteForgeFolder({ data: { folderId: id } })
    refreshForge(queryClient)
    if (pathname === page) await host.navigation.open(parent ? folderHref(parent.id) : folder ? lineHref(folder.line) : '/studio')
    host.tabs.closeUnder(page)
  }
  async function deleteMergeNow(id: string) {
    const next = merge.data?.experiments.find((entry) => entry.id !== id)
    await deleteMergeExperiment({ data: { id } })
    refreshMerge(queryClient)
    const page = mergeHref(id)
    if (pathname === page) await host.navigation.open(next ? mergeHref(next.id) : MERGE_HREF)
    host.tabs.closeUnder(page)
  }
  usePluginDocks(useMemo(() => ({ right: onMerge ? <MergeAgentDock /> : <ForgeAgentDock /> }), [onMerge]))
  // The tree is built once its sources are read (else the lines would show empty while the sessions load).
  const tree = useMemo(() => library.data && sessions.data && lines.length ? forgeTree({ lines, library: library.data, sessions: sessions.data, merge: merge.data ?? null, engineShort: (id) => engines.get(id)?.short ?? id }) : [], [lines, library.data, sessions.data, merge.data, engines])
  // Only what the tree shows decides when it is published again: a session's file changes all through an agent loop (its
  // updatedAt, its render count), and republishing on each would redraw the tree. Glyphs are functions, which JSON drops.
  const shown = JSON.stringify(tree, (key, value) => key === 'glyph' ? undefined : value)
  // eslint-disable-next-line react-hooks/exhaustive-deps -- `shown` decides; the tree it stands for is the one to publish
  const items = useMemo(() => tree, [shown])

  // a folder or session dropped onto a line or a folder
  async function move(itemId: string, targetId: string) {
    const item = parseTreeItem(itemId)
    const target = parseTreeItem(targetId)
    if (item.kind !== 'session' && item.kind !== 'folder') return
    const into = target.kind === 'line' ? { line: target.id, folder: null }
      : target.kind === 'folder' ? { line: library.data?.folders.find((folder) => folder.id === target.id)?.line ?? null, folder: target.id }
      : null
    if (!into?.line) return
    const now = item.kind === 'session' ? sessions.data?.find((session) => session.id === item.id) : library.data?.folders.find((folder) => folder.id === item.id)
    const place = now && ('parent' in now ? { line: now.line, folder: now.parent } : { line: now.line, folder: now.folder })
    if (place && place.line === into.line && place.folder === into.folder) return
    try {
      await moveForgeItem({ data: { item: { kind: item.kind, id: item.id }, line: into.line, folder: into.folder } })
    } catch (error) {
      setProblem(errorMessage(error))
    } finally {
      refreshForge(queryClient)
      void queryClient.invalidateQueries({ queryKey: ['forge-session'] })
    }
  }

  usePluginWorkspace(useMemo(() => ({
    items,
    open: (itemId: string | null) => void host.navigation.open(itemHref(itemId)),
    selected: pageItem(pathname) ?? (current || null),
    menu: (itemId: string | null): TreeMenuItem[] => {
      const newSession = (line?: string, folder?: string | null): TreeMenuItem => ({ label: line || folder ? 'New session here' : 'New session', icon: Plus, quick: true,
        onSelect: () => dialogs.show((close) => <NewSessionDialog open onOpenChange={closedBy(close)} line={line} folder={folder} />) })
      const newFolder = (line: string, parent: string | null = null): TreeMenuItem => ({ label: parent ? 'New subfolder' : 'New folder', icon: FolderPlus, quick: true,
        onSelect: () => dialogs.show((close) => <NewFolderDialog open onOpenChange={closedBy(close)} line={line} parent={parent} />) })
      const newExperiment = (architecture: MergeArchitectureId | null = null): TreeMenuItem => ({ label: architecture ? 'New experiment here' : 'New experiment', icon: Plus, quick: true,
        onSelect: () => dialogs.show((close) => <NewExperimentDialog open onOpenChange={closedBy(close)} architecture={architecture} />) })
      if (!itemId) return [{ ...newSession(), label: 'New LoRA Forge session' }]
      const item = parseTreeItem(itemId)
      switch (item.kind) {
        case 'forge': return [newSession()]
        case 'line': return [newSession(item.id), newFolder(item.id)]
        case 'folder': {
          const folder = library.data?.folders.find((entry) => entry.id === item.id)
          return [
            ...folder ? [newSession(folder.line, folder.id), newFolder(folder.line, folder.id),
              { label: 'Rename folder', icon: Pencil, onSelect: () => dialogs.show((close) => <RenameFolderDialog open onOpenChange={closedBy(close)} folderId={folder.id} name={folder.name} />) }] : [],
            { label: 'Delete folder', icon: Trash2, destructive: true, onSelect: () => immediate(() => deleteForgeFolderNow(item.id)) },
          ]
        }
        case 'session': return [{ label: 'Delete session', icon: Trash2, destructive: true, onSelect: () => immediate(() => deleteForgeSessionNow(item.id)) }]
        case 'merge': return [newExperiment()]
        case 'merge-engine': return [newExperiment(item.id as MergeArchitectureId)]
        case 'merge-experiment': return [{ label: 'Delete experiment', icon: Trash2, destructive: true, onSelect: () => immediate(() => deleteMergeNow(item.id)) }]
      }
    },
    move: (itemId: string, targetId: string) => void move(itemId, targetId),
  // eslint-disable-next-line react-hooks/exhaustive-deps -- `move` reads the newest library and sessions when it runs
  }), [host, items, pathname, current, library.data, sessions.data, merge.data, dialogs.show, immediate]))
  return <>
    <MoveProblemDialog problem={problem} onClose={() => setProblem(null)} />
    {dialogs.dialog}
  </>
}

export const modelStudioPlugin: PluginClientModule = {
  id: 'model-studio', icon: FlaskConical, TabLabel: StudioTabLabel, Contributions,
  routes: [
    { path: '/studio', Component: HomePage },
    { path: '/studio/merge', Component: MergePage },
    { path: '/studio/merge/$experimentId', Component: MergePage },
    { path: '/studio/lora/lines/$lineId', Component: LinePage },
    { path: '/studio/lora/folders/$folderId', Component: FolderPage },
    { path: '/studio/lora/$sessionId', Component: ForgeSessionPage },
  ],
}
