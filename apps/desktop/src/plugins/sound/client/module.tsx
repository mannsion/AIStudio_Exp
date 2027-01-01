import { useQuery, useQueryClient } from '@tanstack/react-query'
import { AudioLines, Folder, FolderPlus, Mic, Pencil, Plus, Trash2, Volume2 } from 'lucide-react'
import { useMemo } from 'react'
import { closedBy, useImmediateAction, useMenuDialog } from '~/components/tree/menu-dialog'
import type { TreeMenuItem, TreeNode } from '~/components/tree/types'
import type { PluginClientModule } from '~/lib/plugins/host/contracts'
import { usePluginDocks, usePluginHost, usePluginHostSelector, usePluginWorkspace } from '~/lib/plugins/host/context'
import { defineTabLabel } from '~/lib/plugins/tab-label'
import { SOUND_HOME, SOUND_MAKE, SOUND_VOICES, soundFolderPage, soundPlace, soundSessionPage } from '../contracts/paths'
import type { SoundFolder, SoundSessionSummary } from '../contracts/types'
import { SoundDock } from './agent/sound-dock'
import { deleteSoundFolder, deleteSoundSession, updateSoundFolder, updateSoundSession } from './api'
import { SoundHome } from './home'
import { NewFolderDialog, NewSessionDialog, RenameFolderDialog } from './library/dialogs'
import { SoundFolderPage } from './library/folder-page'
import { SoundMakeLibrary } from './library/make-library'
import { invalidateSoundAll, soundLibraryQuery, soundSessionsQuery, soundVoicesQuery } from './queries'
import { SoundSessionPage } from './studio/session-page'
import { SoundVoicesPage } from './voices/voices-page'

const MAKE = 'make'
const VOICES = 'voices'
const FOLDER = 'folder:'
const SESSION = 'session:'

function buildMakeNodes(folders: readonly SoundFolder[], sessions: readonly SoundSessionSummary[], parentId: string | null): TreeNode[] {
  const childFolders = folders.filter((f) => (f.parent ?? null) === parentId).sort((a, b) => a.name.localeCompare(b.name))
  const childSessions = sessions.filter((s) => (s.folder ?? null) === parentId).sort((a, b) => b.updatedAt - a.updatedAt)

  const folderNodes: TreeNode[] = childFolders.map((folder, index) => ({
    id: `${FOLDER}${folder.id}`,
    label: folder.name,
    glyph: Folder,
    rank: index,
    drag: true,
    drop: true,
    searchText: `${folder.name} ${folder.description}`,
    children: buildMakeNodes(folders, sessions, folder.id),
  }))

  const sessionNodes: TreeNode[] = childSessions.map((session, index) => ({
    id: `${SESSION}${session.id}`,
    label: session.name,
    glyph: AudioLines,
    rank: 1000 + index,
    drag: true,
    badge: session.clipCount ? String(session.clipCount) : undefined,
    searchText: `${session.name} ${session.concept} ${session.tags.join(' ')}`,
  }))

  return [...folderNodes, ...sessionNodes]
}

function Contributions() {
  const host = usePluginHost()
  const qc = useQueryClient()
  const workspace = usePluginHostSelector((s) => s.workspace)
  const pathname = usePluginHostSelector((s) => s.location.pathname)
  const dialogs = useMenuDialog()
  const immediate = useImmediateAction(dialogs.show)

  const library = useQuery({ ...soundLibraryQuery(), enabled: Boolean(workspace) })
  const sessions = useQuery({ ...soundSessionsQuery(), enabled: Boolean(workspace) })
  const voices = useQuery({ ...soundVoicesQuery(), enabled: Boolean(workspace) })

  usePluginDocks(useMemo(() => ({ right: <SoundDock /> }), []))

  const treeData = useMemo(() => {
    const folders = library.data?.folders ?? []
    const list = sessions.data ?? []
    const voiceCount = voices.data?.length ?? 0
    return [
      {
        id: MAKE,
        label: 'Make',
        glyph: AudioLines,
        rank: 0,
        drop: true,
        searchText: 'sound make sessions folders tts qwen voice design dialogue',
        children: buildMakeNodes(folders, list, null),
      },
      {
        id: VOICES,
        label: 'Voices',
        glyph: Mic,
        rank: 1,
        badge: voiceCount ? String(voiceCount) : undefined,
        searchText: 'voices voice bank cast clone reference',
      },
    ] satisfies TreeNode[]
  }, [library.data?.folders, sessions.data, voices.data?.length])

  const shownTree = JSON.stringify(treeData, (key, value) => key === 'glyph' ? undefined : value)
  // eslint-disable-next-line react-hooks/exhaustive-deps -- republish workspace tree only when visible tree data changes
  const items = useMemo(() => treeData, [shownTree])

  const place = soundPlace(pathname)
  const selected = place.part === 'voices'
    ? VOICES
    : place.part === 'make'
      ? place.sessionId
        ? `${SESSION}${place.sessionId}`
        : place.folderId
          ? `${FOLDER}${place.folderId}`
          : MAKE
      : null

  async function deleteSessionNow(id: string) {
    await deleteSoundSession({ data: { sessionId: id } })
    const page = soundSessionPage(id)
    if (pathname === page) await host.navigation.open(SOUND_MAKE)
    host.tabs.closeUnder(page)
    invalidateSoundAll(qc, id)
  }

  async function deleteFolderNow(id: string) {
    const folder = (library.data?.folders ?? []).find((f) => f.id === id)
    const parentHref = folder?.parent ? soundFolderPage(folder.parent) : SOUND_MAKE
    const page = soundFolderPage(id)
    await deleteSoundFolder({ data: { folderId: id } })
    if (pathname === page) await host.navigation.open(parentHref)
    host.tabs.closeUnder(page)
    invalidateSoundAll(qc)
  }

  async function moveTreeItem(itemId: string, targetId: string) {
    const destFolder = targetId === MAKE
      ? null
      : targetId.startsWith(FOLDER)
        ? targetId.slice(FOLDER.length)
        : undefined
    if (destFolder === undefined) return
    if (itemId.startsWith(SESSION)) {
      const sessionId = itemId.slice(SESSION.length)
      await updateSoundSession({ data: { sessionId, patch: { folder: destFolder } } })
      invalidateSoundAll(qc, sessionId)
    } else if (itemId.startsWith(FOLDER)) {
      const folderId = itemId.slice(FOLDER.length)
      if (folderId === destFolder) return
      await updateSoundFolder({ data: { folderId, patch: { parent: destFolder } } })
      invalidateSoundAll(qc)
    }
  }

  usePluginWorkspace(useMemo(() => ({
    items,
    selected,
    open: (itemId: string | null) => {
      if (itemId === null) return void host.navigation.open(SOUND_HOME)
      if (itemId === MAKE) return void host.navigation.open(SOUND_MAKE)
      if (itemId === VOICES) return void host.navigation.open(SOUND_VOICES)
      if (itemId.startsWith(FOLDER)) return void host.navigation.open(soundFolderPage(itemId.slice(FOLDER.length)))
      if (itemId.startsWith(SESSION)) return void host.navigation.open(soundSessionPage(itemId.slice(SESSION.length)))
    },
    move: (itemId: string, targetId: string) => void moveTreeItem(itemId, targetId),
    menu: (itemId: string | null): TreeMenuItem[] => {
      const newSession = (folder?: string): TreeMenuItem => ({
        label: folder ? 'New session here' : 'New session',
        icon: Plus,
        quick: true,
        onSelect: () => dialogs.show((close) => <NewSessionDialog open onOpenChange={closedBy(close)} folder={folder ?? null} />),
      })
      const newFolder = (parent: string | null = null): TreeMenuItem => ({
        label: parent ? 'New subfolder' : 'New folder',
        icon: FolderPlus,
        quick: true,
        onSelect: () => dialogs.show((close) => <NewFolderDialog open onOpenChange={closedBy(close)} parent={parent} />),
      })
      if (itemId === null || itemId === MAKE) return [newSession(), newFolder()]
      if (itemId.startsWith(FOLDER)) {
        const id = itemId.slice(FOLDER.length)
        const folder = (library.data?.folders ?? []).find((f) => f.id === id)
        return [
          ...(folder ? [
            newSession(folder.id),
            newFolder(folder.id),
            { label: 'Rename folder', icon: Pencil, onSelect: () => dialogs.show((close) => <RenameFolderDialog open onOpenChange={closedBy(close)} folder={folder} />) },
          ] : []),
          { label: 'Delete folder', icon: Trash2, destructive: true, onSelect: () => immediate(() => deleteFolderNow(id)) },
        ]
      }
      if (itemId.startsWith(SESSION)) {
        const id = itemId.slice(SESSION.length)
        return [
          { label: 'Delete session', icon: Trash2, destructive: true, onSelect: () => immediate(() => deleteSessionNow(id)) },
        ]
      }
      return []
    },
  // eslint-disable-next-line react-hooks/exhaustive-deps -- handlers read latest query snapshots
  }), [host, items, selected, dialogs.show, immediate, library.data?.folders]))

  return <>{dialogs.dialog}</>
}

function useSoundSessionName(id: string): string | undefined {
  return useQuery(soundSessionsQuery()).data?.find((s) => s.id === id)?.name
}

function useSoundFolderName(id: string): string | undefined {
  return useQuery(soundLibraryQuery()).data?.folders.find((f) => f.id === id)?.name
}

const SoundTabLabel = defineTabLabel([
  {
    match: (path) => {
      const p = soundPlace(path)
      return p.part === 'make' ? p.sessionId ?? null : null
    },
    useName: useSoundSessionName,
    fallback: 'Sound session',
  },
  {
    match: (path) => {
      const p = soundPlace(path)
      return p.part === 'make' ? p.folderId ?? null : null
    },
    useName: useSoundFolderName,
    fallback: 'Sound folder',
  },
  { match: (path) => (soundPlace(path).part === 'voices' ? 'voices' : null), useName: () => 'Voice Bank', fallback: 'Voice Bank' },
  { match: (path) => (path.split('?')[0] === SOUND_MAKE ? 'make' : null), useName: () => 'Sound › Make', fallback: 'Sound › Make' },
], 'Sound')

export const soundPlugin: PluginClientModule = {
  id: 'sound',
  icon: Volume2,
  TabLabel: SoundTabLabel,
  Contributions,
  routes: [
    { path: SOUND_HOME, Component: SoundHome },
    { path: SOUND_MAKE, Component: SoundMakeLibrary },
    { path: `${SOUND_MAKE}/folders/$folderId`, Component: SoundFolderPage },
    { path: `${SOUND_MAKE}/$sessionId`, Component: SoundSessionPage },
    { path: SOUND_VOICES, Component: SoundVoicesPage },
  ],
}
