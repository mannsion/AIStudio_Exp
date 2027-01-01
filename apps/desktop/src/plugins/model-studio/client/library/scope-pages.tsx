import { ChevronRight, FolderPlus, Pencil, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Button } from '~/components/ui/button'
import { ErrorLine, InfoLine } from '~/components/ui/alert'
import { EmptyState, LoadingLine } from '~/components/ui/empty-state'
import { LibraryGrid, LibraryPage } from '~/components/library/library-page'
import { errorMessage } from '~/lib/format'
import { type EngineLine, lineById } from '~/lib/image-inference/lines'
import { PluginLink } from '~/lib/plugins/host/context'
import type { ForgeFolder, ForgeLibrary, ForgeSessionSummary } from '~/plugins/model-studio/contracts/types'
import { folderPath } from '~/plugins/model-studio/domain/library'
import { DeleteFolderDialog, DeleteSessionDialog, NewFolderDialog, NewSessionButton, RenameFolderDialog } from './dialogs'
import { useForgeLibrary, useForgeLines, useForgeSessions } from './hooks'
import { FolderCard, SessionCard } from './session-card'
import { folderHref, lineHref } from './tree'

/** A line's or folder's page body: where it is, its folders and its sessions, with the actions to add and organize. */
function ScopeBody({ line, folder, library, sessions }: { line: EngineLine; folder: ForgeFolder | null; library: ForgeLibrary; sessions: ForgeSessionSummary[] }) {
  const [doomed, setDoomed] = useState<string | null>(null)
  const [newFolder, setNewFolder] = useState(false)
  const [renaming, setRenaming] = useState(false)
  const [deletingFolder, setDeletingFolder] = useState(false)
  const parent = folder ? folder.id : null
  const here = sessions.filter((session) => session.line === line.id && session.folder === parent).sort((a, b) => b.updatedAt - a.updatedAt)
  const folders = library.folders.filter((item) => item.line === line.id && item.parent === parent).sort((a, b) => a.name.localeCompare(b.name))
  const trail = folderPath(library, folder?.id ?? null)

  const empty = !folders.length && !here.length
  return <LibraryPage title={folder?.name ?? line.label} intro={!folder ? line.description : undefined}
    eyebrow={<nav className="flex flex-wrap items-center gap-0.5 text-small text-muted-foreground">
      <PluginLink href="/studio" className="hover:text-primary">Model Studio</PluginLink>
      <ChevronRight className="size-3" />
      <PluginLink href={lineHref(line.id)} className="hover:text-primary">{line.short}</PluginLink>
      {trail.map((item) => <span key={item.id} className="flex items-center gap-0.5"><ChevronRight className="size-3" /><PluginLink href={folderHref(item.id)} className="hover:text-primary">{item.name}</PluginLink></span>)}
    </nav>}
    actions={<>
      <NewSessionButton line={line.id} folder={parent} />
      <Button variant="outline" size="sm" onClick={() => setNewFolder(true)}><FolderPlus className="size-3.5" />New folder</Button>
      {folder ? <>
        <Button variant="outline" size="sm" onClick={() => setRenaming(true)}><Pencil className="size-3.5" />Rename</Button>
        <Button variant="outline" size="sm" onClick={() => setDeletingFolder(true)}><Trash2 className="size-3.5" />Delete</Button>
      </> : null}
    </>}
    empty={empty ? <EmptyState variant="inline" title={`No sessions or folders ${folder ? `in ${folder.name}` : `on ${line.short}`} yet.`} /> : undefined}>
    {folders.length
      ? <LibraryGrid min="15rem">
        {folders.map((item) => <FolderCard key={item.id} folder={item}
          sessionCount={sessions.filter((session) => session.folder === item.id).length} folderCount={library.folders.filter((other) => other.parent === item.id).length} />)}
      </LibraryGrid>
      : null}
    {here.length
      ? <LibraryGrid min="12rem">{here.map((session) => <SessionCard key={session.id} session={session} onDelete={setDoomed} />)}</LibraryGrid>
      : null}

    <DeleteSessionDialog sessionId={doomed} onClose={() => setDoomed(null)} />
    <NewFolderDialog open={newFolder} onOpenChange={setNewFolder} line={line.id} parent={parent} />
    {folder ? <RenameFolderDialog open={renaming} onOpenChange={setRenaming} folderId={folder.id} name={folder.name} /> : null}
    {folder ? <DeleteFolderDialog folderId={deletingFolder ? folder.id : null} onClose={() => setDeletingFolder(false)} /> : null}
  </LibraryPage>
}

function useScopeData() {
  return { engine: useForgeLines(), library: useForgeLibrary(), sessions: useForgeSessions() }
}

/** /studio/lora/lines/<id>: an engine line's folders and sessions. */
export function LinePage({ params }: { params: Record<string, string> }) {
  const lineId = params.lineId ?? ''
  const { engine, library, sessions } = useScopeData()
  if (engine.error) return <ErrorLine variant="page" message={errorMessage(engine.error)} />
  if (engine.isPending || library.isPending || sessions.isPending) return <LoadingLine what="Model Studio" className="p-8" />
  if (library.error || !library.data) return <ErrorLine variant="page" message={errorMessage(library.error ?? 'The folders could not be read.')} />
  const line = lineById(engine.lines, lineId)
  if (!line) return <InfoLine>This engine line no longer exists.</InfoLine>
  return <ScopeBody line={line} folder={null} library={library.data} sessions={sessions.data ?? []} />
}

/** /studio/lora/folders/<id>: a folder's subfolders and sessions. */
export function FolderPage({ params }: { params: Record<string, string> }) {
  const folderId = params.folderId ?? ''
  const { engine, library, sessions } = useScopeData()
  if (engine.error) return <ErrorLine variant="page" message={errorMessage(engine.error)} />
  if (engine.isPending || library.isPending || sessions.isPending) return <LoadingLine what="Model Studio" className="p-8" />
  if (library.error || !library.data) return <ErrorLine variant="page" message={errorMessage(library.error ?? 'The folders could not be read.')} />
  const folder = library.data.folders.find((item) => item.id === folderId) ?? null
  const line = folder ? lineById(engine.lines, folder.line) : null
  if (!folder || !line) return <InfoLine>This folder no longer exists.</InfoLine>
  return <ScopeBody line={line} folder={folder} library={library.data} sessions={sessions.data ?? []} />
}
