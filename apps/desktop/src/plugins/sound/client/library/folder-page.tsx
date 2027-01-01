import { useQuery, useQueryClient } from '@tanstack/react-query'
import { AudioLines, FolderPlus, Pencil, Plus, ScrollText, SlidersHorizontal, Trash2 } from 'lucide-react'
import { useCallback, useMemo, useState } from 'react'
import { FolderCard, ItemCard } from '~/components/library/item-card'
import { LibraryGrid, LibraryPage } from '~/components/library/library-page'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { errorMessage } from '~/lib/format'
import { PluginLink, usePluginHost } from '~/lib/plugins/host/context'
import { SOUND_MAKE, soundFolderPage, soundSessionPage } from '../../contracts/paths'
import { folderPath } from '../../domain/scopes'
import { deleteSoundFolder, deleteSoundSession } from '../api'
import { invalidateSoundAll, soundLibraryQuery, soundScopeViewQuery, soundSessionsQuery } from '../queries'
import { NewFolderDialog, NewSessionDialog, RenameFolderDialog, SoundRulesDialog, SoundScopeSetupDialog } from './dialogs'

/** `/sound/make/folders/$folderId` — Folder scope page showing inherited Qwen3-TTS setup, rules, subfolders & sessions. */
export function SoundFolderPage({ params }: { params: Record<string, string> }) {
  const folderId = params.folderId ?? ''
  const host = usePluginHost()
  const qc = useQueryClient()
  const library = useQuery(soundLibraryQuery())
  const sessions = useQuery(soundSessionsQuery())
  const scope = useQuery({ ...soundScopeViewQuery({ kind: 'folder', folderId }), enabled: Boolean(folderId) })

  const [newSessionOpen, setNewSessionOpen] = useState(false)
  const [newFolderOpen, setNewFolderOpen] = useState(false)
  const [renameOpen, setRenameOpen] = useState(false)
  const [setupOpen, setSetupOpen] = useState(false)
  const [rulesOpen, setRulesOpen] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const folder = useMemo(() => (library.data?.folders ?? []).find((f) => f.id === folderId) ?? null, [library.data, folderId])
  const ancestors = useMemo(() => library.data ? folderPath(library.data, folderId) : [], [library.data, folderId])
  const subfolders = useMemo(() => (library.data?.folders ?? []).filter((f) => f.parent === folderId), [library.data, folderId])
  const folderSessions = useMemo(() => (sessions.data ?? []).filter((s) => s.folder === folderId), [sessions.data, folderId])

  const handleDeleteSession = useCallback(async (id: string) => {
    try {
      setError(null)
      await deleteSoundSession({ data: { sessionId: id } })
      invalidateSoundAll(qc, id)
    } catch (cause) {
      setError(errorMessage(cause))
    }
  }, [qc])

  async function handleDeleteFolder() {
    if (!folder) return
    try {
      setError(null)
      const parentHref = folder.parent ? soundFolderPage(folder.parent) : SOUND_MAKE
      await deleteSoundFolder({ data: { folderId: folder.id } })
      invalidateSoundAll(qc)
      await host.navigation.open(parentHref)
    } catch (cause) {
      setError(errorMessage(cause))
    }
  }

  const resolved = scope.data?.resolved

  return (
    <>
      <LibraryPage
        eyebrow={
          <span className="flex flex-wrap items-center gap-1.5">
            <PluginLink href={SOUND_MAKE} className="hover:text-foreground">Sound › Make</PluginLink>
            {ancestors.slice(0, -1).map((anc) => (
              <span key={anc.id} className="flex items-center gap-1.5">
                <span>/</span>
                <PluginLink href={soundFolderPage(anc.id)} className="hover:text-foreground">{anc.name}</PluginLink>
              </span>
            ))}
          </span>
        }
        title={folder?.name ?? 'Folder'}
        intro={folder?.description || 'Sessions in this folder inherit its sound engine setup, Weightroom model override, and vocal rules.'}
        actions={folder ? (
          <>
            <Button size="sm" variant="outline" onClick={() => setSetupOpen(true)}><SlidersHorizontal className="size-3.5" /> Setup</Button>
            <Button size="sm" variant="outline" onClick={() => setRulesOpen(true)}>
              <ScrollText className="size-3.5" /> Rules{resolved?.activeRules.length ? ` (${resolved.activeRules.length})` : ''}
            </Button>
            <Button size="sm" variant="ghost" onClick={() => setRenameOpen(true)}><Pencil className="size-3.5" /> Rename</Button>
            <Button size="sm" variant="ghost" onClick={handleDeleteFolder} className="text-destructive hover:text-destructive"><Trash2 className="size-3.5" /></Button>
            <Button size="sm" variant="outline" onClick={() => setNewFolderOpen(true)}><FolderPlus className="size-3.5" /> Subfolder</Button>
            <Button size="sm" onClick={() => setNewSessionOpen(true)}><Plus className="size-3.5" /> New session</Button>
          </>
        ) : null}
        toolbar={resolved ? (
          <div className="flex flex-wrap items-center gap-2 rounded-lg border border-border bg-muted/20 px-3 py-2 text-small">
            <Badge tone="accent">{resolved.engine.value} · {resolved.variant.value}</Badge>
            <Badge tone="muted">mode: {resolved.mode.value}</Badge>
            <Badge tone="muted">lang: {resolved.language.value}</Badge>
            <Badge tone="muted">loudness: {resolved.normalize.value}</Badge>
            {resolved.model.value && <Badge tone="good">model: {resolved.model.value.split('/').pop()}</Badge>}
          </div>
        ) : null}
        loading={library.isPending || sessions.isPending ? 'folder' : false}
        error={error ?? (!library.isPending && !folder ? 'This folder no longer exists.' : null)}
      >
        {subfolders.length > 0 && (
          <section className="space-y-2.5">
            <h2 className="text-small font-semibold uppercase tracking-wide text-muted-foreground">Subfolders</h2>
            <LibraryGrid min="14rem">
              {subfolders.map((sub) => {
                const count = (sessions.data ?? []).filter((s) => s.folder === sub.id).length
                return <FolderCard key={sub.id} href={soundFolderPage(sub.id)} title={sub.name} meta={`${count} session${count === 1 ? '' : 's'}`} />
              })}
            </LibraryGrid>
          </section>
        )}

        <section className="space-y-2.5">
          <h2 className="text-small font-semibold uppercase tracking-wide text-muted-foreground">Sessions</h2>
          {folderSessions.length === 0 ? (
            <EmptyState variant="inline" title="No sessions in this folder yet." />
          ) : (
            <LibraryGrid min="15rem">
              {folderSessions.map((session) => (
                <ItemCard
                  key={session.id}
                  id={session.id}
                  href={soundSessionPage(session.id)}
                  fallbackIcon={AudioLines}
                  title={session.name}
                  subtitle={session.concept || undefined}
                  meta={`${session.engine} ${session.variant} · ${session.clipCount} clip${session.clipCount === 1 ? '' : 's'}`}
                  onDelete={handleDeleteSession}
                  deleteLabel="Delete session"
                />
              ))}
            </LibraryGrid>
          )}
        </section>
      </LibraryPage>

      <NewSessionDialog open={newSessionOpen} onOpenChange={setNewSessionOpen} folder={folderId} />
      <NewFolderDialog open={newFolderOpen} onOpenChange={setNewFolderOpen} parent={folderId} />
      {folder && <RenameFolderDialog open={renameOpen} onOpenChange={setRenameOpen} folder={folder} />}
      <SoundScopeSetupDialog open={setupOpen} onOpenChange={setSetupOpen} target={{ kind: 'folder', folderId }} />
      <SoundRulesDialog open={rulesOpen} onOpenChange={setRulesOpen} target={{ kind: 'folder', folderId }} />
    </>
  )
}
