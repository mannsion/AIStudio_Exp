import { useQuery } from '@tanstack/react-query'
import { FolderPlus, Search, X } from 'lucide-react'
import { useState } from 'react'
import { FolderCard, ItemCard } from '~/components/library/item-card'
import { LibraryGrid, LibraryPage } from '~/components/library/library-page'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { errorMessage } from '~/lib/format'
import { usePluginRemembered } from '~/lib/plugins/host/context'
import { imageLibraryQuery, imageSessionsQuery } from '~/plugins/image-edit/make/client/api'
import { NewFolderDialog } from '~/plugins/image-edit/make/client/library/folder-dialogs'
import { folderMeta, sessionCardProps } from '~/plugins/image-edit/make/client/library/session-item'
import { scopeHref } from '~/plugins/image-edit/make/client/library/tree'
import { DeleteSessionDialog } from '~/plugins/image-edit/make/client/workspace/delete-session'
import { NewSessionButton } from '~/plugins/image-edit/make/client/workspace/new-session'
import type { ImageFolder, ImageSessionSummary } from '~/plugins/image-edit/make/contracts/types'

const NO_FOLDERS: ImageFolder[] = []
const NO_SESSIONS: ImageSessionSummary[] = []

const newestFirst = (a: ImageSessionSummary, b: ImageSessionSummary) => b.updatedAt - a.updatedAt
const byName = (a: ImageFolder, b: ImageFolder) => a.name.localeCompare(b.name)

const sessionMatches = (session: ImageSessionSummary, query: string) => `${session.name} ${session.concept} ${session.description} ${session.tags.join(' ')}`.toLowerCase().includes(query)
const folderMatches = (folder: ImageFolder, query: string) => `${folder.name} ${folder.description}`.toLowerCase().includes(query)

/**
 * /image/make: the root folders and the sessions that sit in no folder. While searching, every matching folder (at any depth)
 * and every matching session shows, a session in a folder with a note of that folder. The search is remembered.
 */
export function SessionLibrary() {
  const library = useQuery(imageLibraryQuery)
  const sessionsQuery = useQuery(imageSessionsQuery)
  const [search, setSearch] = usePluginRemembered('images.library.search')
  const [doomed, setDoomed] = useState<string | null>(null)
  const [newFolder, setNewFolder] = useState(false)
  const query = search.trim().toLowerCase()
  const folders = library.data?.folders ?? NO_FOLDERS
  const sessions = sessionsQuery.data ?? NO_SESSIONS

  const failure = (library.isError ? library.error : null) ?? (sessionsQuery.isError ? sessionsQuery.error : null)
  const loading = library.isPending || sessionsQuery.isPending
  const retry = () => { void library.refetch(); void sessionsQuery.refetch() }

  const ids = new Set(folders.map((folder) => folder.id))
  const shownFolders = (query ? folders.filter((folder) => folderMatches(folder, query)) : folders.filter((folder) => !folder.parent || !ids.has(folder.parent))).sort(byName)
  const shownSessions = (query ? sessions.filter((session) => sessionMatches(session, query)) : sessions.filter((session) => !session.folder || !ids.has(session.folder))).sort(newestFirst)
  const folderMetaOf = (folder: ImageFolder) => folderMeta(sessions.filter((session) => session.folder === folder.id).length, folders.filter((item) => item.parent === folder.id).length, folder.rules.length)
  const nothing = Boolean(query) && !shownFolders.length && !shownSessions.length

  return <>
  <LibraryPage
    title="Make"
    intro="Sessions on any engine, changeable at any time. Folders pass their setup and rules to what's inside."
    actions={<>
      <div className="relative">
        <Search className="pointer-events-none absolute top-2.5 left-2.5 size-3.5 text-muted-foreground" />
        <Input aria-label="Search sessions and folders" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Name, concept or tag" className="h-8 w-60 pr-7 pl-8" />
        {search ? <button type="button" aria-label="Clear search" onClick={() => setSearch('')} className="absolute top-2.5 right-2.5 text-muted-foreground hover:text-foreground"><X className="size-3.5" /></button> : null}
      </div>
      <NewSessionButton />
      <Button variant="outline" size="sm" onClick={() => setNewFolder(true)}><FolderPlus className="size-3.5" />New folder</Button>
    </>}
    error={failure ? errorMessage(failure) : null}
    onRetry={retry}
    loading={loading ? 'image sessions' : false}
    empty={nothing ? <EmptyState variant="inline" title={`Nothing matches “${search.trim()}”.`} /> : undefined}
  >
    <LibraryGrid min="12rem">
      {shownFolders.map((folder) => <FolderCard key={folder.id} title={folder.name} href={scopeHref({ kind: 'folder', id: folder.id })} meta={folderMetaOf(folder)} />)}
      {shownSessions.map((session) => <ItemCard key={session.id} {...sessionCardProps(session, query && session.folder ? folders.find((folder) => folder.id === session.folder)?.name : undefined)} onDelete={setDoomed} />)}
    </LibraryGrid>
  </LibraryPage>
  <DeleteSessionDialog sessionId={doomed} onClose={() => setDoomed(null)} />
  {newFolder ? <NewFolderDialog open onOpenChange={(open) => { if (!open) setNewFolder(false) }} /> : null}
  </>
}
