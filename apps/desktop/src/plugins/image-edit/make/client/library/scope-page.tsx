import { type UseQueryResult, useQuery } from '@tanstack/react-query'
import { ChevronRight, FolderPlus, ListChecks, Pencil, SlidersHorizontal, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { FolderCard, ItemCard } from '~/components/library/item-card'
import { LibraryGrid } from '~/components/library/library-page'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { EmptyState, LoadingLine } from '~/components/ui/empty-state'
import { errorMessage } from '~/lib/format'
import { PluginLink } from '~/lib/plugins/host/context'
import { MAKE_HOME } from '~/plugins/image-edit/contracts/paths'
import { imageLibraryQuery, imageSessionsQuery, scopeViewQuery } from '~/plugins/image-edit/make/client/api'
import { DeleteFolderDialog, NewFolderDialog, RenameFolderDialog } from '~/plugins/image-edit/make/client/library/folder-dialogs'
import { folderMeta, sessionCardProps } from '~/plugins/image-edit/make/client/library/session-item'
import { ScopeSetupDialog } from '~/plugins/image-edit/make/client/library/scope-setup-dialog'
import { SetupSummary } from '~/plugins/image-edit/make/client/library/setup-summary'
import { scopeHref } from '~/plugins/image-edit/make/client/library/tree'
import { ScopeRulesEditor } from '~/plugins/image-edit/make/client/library/scope-rules-editor'
import { DeleteSessionDialog } from '~/plugins/image-edit/make/client/workspace/delete-session'
import { NewSessionButton } from '~/plugins/image-edit/make/client/workspace/new-session'
import type { ImageFolder, ImageLibrary, ImageSessionSummary, ScopeKey, ScopeView } from '~/plugins/image-edit/make/contracts/types'
import { childFolders, folderPath } from '~/plugins/image-edit/make/domain/scopes'

/** The data the folder page reads: the library (folders), the sessions and the scope's own setup and rules. */
function useScopeData(scope: ScopeKey) {
  const library = useQuery(imageLibraryQuery)
  const sessions = useQuery(imageSessionsQuery)
  const view = useQuery(scopeViewQuery(scope))
  return { library, sessions, view }
}

function Loading() {
  return <LoadingLine what="the page" className="p-8" />
}

function Failed({ cause }: { cause: unknown }) {
  return <ErrorLine variant="page" message={errorMessage(cause)} />
}

function Missing({ what }: { what: string }) {
  return <EmptyState title={`This ${what} no longer exists.`} className="m-6 max-w-md"
    action={<PluginLink href={MAKE_HOME} className="text-small text-primary hover:underline">Back to Make</PluginLink>} />
}

/** /image/make/folders/<id>: a folder's setup and rules, its folders, and its sessions. */
export function FolderScopePage({ params }: { params: Record<string, string> }) {
  const folderId = params.folderId ?? ''
  const scope: ScopeKey = { kind: 'folder', id: folderId }
  const { library, sessions, view } = useScopeData(scope)
  if (library.isPending || sessions.isPending) return <Loading />
  if (library.error || !library.data) return <Failed cause={library.error ?? 'The folders could not be read.'} />
  const folder = library.data.folders.find((item) => item.id === folderId) ?? null
  if (!folder) return <Missing what="folder" />
  return <ScopeBody scope={scope} library={library.data} sessions={sessions.data ?? []} view={view} folder={folder} />
}

type ScopeBodyProps = {
  scope: ScopeKey
  library: ImageLibrary
  sessions: ImageSessionSummary[]
  view: UseQueryResult<ScopeView, Error>
  folder: ImageFolder
}

/** The shared scope layout: breadcrumb and title, the setup and rules on the left, folders and sessions on the right. */
function ScopeBody({ scope, library, sessions, view, folder }: ScopeBodyProps) {
  const [editing, setEditing] = useState(false)
  const [newFolder, setNewFolder] = useState(false)
  const [renaming, setRenaming] = useState(false)
  const [deletingFolder, setDeletingFolder] = useState(false)
  const [doomed, setDoomed] = useState<string | null>(null)
  
  const crumbs = folderPath(library, folder.id).map((item) => ({ label: item.name, href: scopeHref({ kind: 'folder', id: item.id }) }))
  const folders = childFolders(library, folder.id)
  const here = sessions.filter((session) => session.folder === folder.id)
  const hint = { setup: 'Everything inside this folder uses these. Fields left alone inherit from the folder above and the workspace.', rules: 'Rules for everything inside this folder. The folders above add theirs.' }

  return <div className="flex min-h-full flex-col gap-6 px-6 py-5">
    <header className="space-y-4">
      <nav aria-label="Breadcrumb" className="flex flex-wrap items-center gap-1 text-small text-muted-foreground">
        <PluginLink href={MAKE_HOME} className="hover:text-foreground">Make</PluginLink>
        {crumbs.map((crumb, index) => <span key={crumb.href} className="flex items-center gap-1">
          <ChevronRight className="size-3.5" />
          {index === crumbs.length - 1
            ? <span aria-current="page" className="text-foreground">{crumb.label}</span>
            : <PluginLink href={crumb.href} className="hover:text-foreground">{crumb.label}</PluginLink>}
        </span>)}
      </nav>
      <div className="flex flex-wrap items-start gap-4">
        <div className="flex min-w-0 flex-1 items-start gap-3">
          <div className="min-w-0"><h1 className="font-serif text-heading font-semibold">{folder.name}</h1>{folder.description ? <p className="mt-1 text-ui text-muted-foreground">{folder.description}</p> : null}</div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <NewSessionButton folder={folder.id} />
          <Button variant="outline" size="sm" onClick={() => setNewFolder(true)}><FolderPlus className="size-3.5" />New folder</Button>
          <Button variant="outline" size="sm" onClick={() => setRenaming(true)}><Pencil className="size-3.5" />Rename</Button>
          <Button variant="outline" size="sm" onClick={() => setDeletingFolder(true)}><Trash2 className="size-3.5 text-destructive" />Delete</Button>
        </div>
      </div>
    </header>

    <div className="grid items-start gap-6 xl:grid-cols-[minmax(20rem,25rem)_minmax(0,1fr)]">
      <div className="space-y-4">
        <section className="rounded-xl border border-border bg-card p-4">
          <div className="flex items-center gap-2">
            <h2 className="font-serif text-ui font-semibold">Image setup</h2>
            <Button variant="outline" size="sm" className="ml-auto" onClick={() => setEditing(true)}><SlidersHorizontal className="size-3.5" />Edit setup</Button>
          </div>
          <p className="mt-1 text-small text-muted-foreground">{hint.setup}</p>
          <div className="mt-3">
            {view.data
              ? <SetupSummary view={view.data} />
              : view.isError ? <ErrorLine variant="inline" message={errorMessage(view.error)} /> : <LoadingLine what="the setup" className="py-4" />}
          </div>
        </section>
        <section className="rounded-xl border border-border bg-card p-4">
          <div className="flex items-center gap-2"><ListChecks className="size-3.5 text-primary" /><h2 className="font-serif text-ui font-semibold">Rules</h2></div>
          <p className="mt-1 text-small text-muted-foreground">{hint.rules}</p>
          <div className="mt-3">{view.data ? <ScopeRulesEditor scope={scope} view={view.data} /> : null}</div>
        </section>
      </div>

      <div className="min-w-0 space-y-6">
        <section className="space-y-3">
          <div className="flex items-center gap-2">
            <h2 className="font-serif text-ui font-semibold">Folders</h2>
            <span className="text-small text-muted-foreground">{folders.length}</span>
          </div>
          {folders.length
            ? <LibraryGrid min="15rem">{folders.map((item) => <FolderCard key={item.id} title={item.name}
                href={scopeHref({ kind: 'folder', id: item.id })}
                meta={folderMeta(sessions.filter((session) => session.folder === item.id).length, library.folders.filter((child) => child.parent === item.id).length, item.rules.length)} />)}</LibraryGrid>
            : <EmptyState variant="inline" title="No folders here yet.">A folder groups sessions and passes its setup and rules down to them.</EmptyState>}
        </section>

        <section className="space-y-3">
          <div className="flex items-center gap-2">
            <h2 className="font-serif text-ui font-semibold">Sessions</h2>
            <span className="text-small text-muted-foreground">{here.length}</span>
          </div>
          {here.length
            ? <LibraryGrid min="12rem">{[...here].sort((a, b) => b.updatedAt - a.updatedAt).map((session) => <ItemCard key={session.id} {...sessionCardProps(session)} onDelete={setDoomed} />)}</LibraryGrid>
            : <EmptyState variant="inline" title="No sessions here yet." />}
        </section>
      </div>
    </div>

    {editing ? <ScopeSetupDialog scope={scope} label={folder.name} open onOpenChange={setEditing} /> : null}
    {newFolder ? <NewFolderDialog open onOpenChange={(open) => { if (!open) setNewFolder(false) }} parent={folder.id} /> : null}
    {renaming ? <RenameFolderDialog open onOpenChange={(open) => { if (!open) setRenaming(false) }} folder={folder} /> : null}
    {deletingFolder ? <DeleteFolderDialog folderId={folder.id} onClose={() => setDeletingFolder(false)} /> : null}
    <DeleteSessionDialog sessionId={doomed} onClose={() => setDoomed(null)} />
  </div>
}
