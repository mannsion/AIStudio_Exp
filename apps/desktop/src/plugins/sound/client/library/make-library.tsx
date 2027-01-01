import { useQuery, useQueryClient } from '@tanstack/react-query'
import { AudioLines, FolderPlus, Mic, Plus, ScrollText, Search, SlidersHorizontal } from 'lucide-react'
import { useCallback, useMemo, useState } from 'react'
import { FolderCard, ItemCard } from '~/components/library/item-card'
import { LibraryGrid, LibraryPage } from '~/components/library/library-page'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { errorMessage } from '~/lib/format'
import { PluginLink } from '~/lib/plugins/host/context'
import { SOUND_HOME, SOUND_VOICES, soundFolderPage, soundSessionPage } from '../../contracts/paths'
import { deleteSoundSession } from '../api'
import { invalidateSoundAll, soundLibraryQuery, soundSessionsQuery } from '../queries'
import { NewFolderDialog, NewSessionDialog, SoundRulesDialog, SoundScopeSetupDialog } from './dialogs'

function relativeDate(ts: number): string {
  const diff = Math.max(0, Date.now() - ts)
  const mins = Math.floor(diff / 60_000)
  if (mins < 1) return 'just now'
  if (mins < 60) return `${mins}m ago`
  const hours = Math.floor(mins / 60)
  if (hours < 24) return `${hours}h ago`
  const days = Math.floor(hours / 24)
  if (days < 7) return `${days}d ago`
  return new Date(ts).toLocaleDateString()
}

/** `/sound/make` — Root Sound › Make library (folders with inherited setup/rules + Make sessions). */
export function SoundMakeLibrary() {
  const qc = useQueryClient()
  const library = useQuery(soundLibraryQuery())
  const sessions = useQuery(soundSessionsQuery())
  const [search, setSearch] = useState('')
  const [newSessionOpen, setNewSessionOpen] = useState(false)
  const [newFolderOpen, setNewFolderOpen] = useState(false)
  const [setupOpen, setSetupOpen] = useState(false)
  const [rulesOpen, setRulesOpen] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const rootFolders = useMemo(() => (library.data?.folders ?? []).filter((f) => !f.parent), [library.data])
  const allFolders = library.data?.folders ?? []
  const allSessions = sessions.data ?? []

  const q = search.trim().toLowerCase()
  const visibleFolders = useMemo(
    () => q ? allFolders.filter((f) => f.name.toLowerCase().includes(q) || f.description.toLowerCase().includes(q)) : rootFolders,
    [allFolders, rootFolders, q],
  )
  const visibleSessions = useMemo(
    () => q
      ? allSessions.filter((s) => s.name.toLowerCase().includes(q) || s.concept.toLowerCase().includes(q) || s.tags.some((t) => t.toLowerCase().includes(q)))
      : allSessions.filter((s) => !s.folder),
    [allSessions, q],
  )

  const handleDeleteSession = useCallback(async (id: string) => {
    try {
      setError(null)
      await deleteSoundSession({ data: { sessionId: id } })
      invalidateSoundAll(qc, id)
    } catch (cause) {
      setError(errorMessage(cause))
    }
  }, [qc])

  const isEmpty = !library.isPending && !sessions.isPending && visibleFolders.length === 0 && visibleSessions.length === 0

  return (
    <>
      <LibraryPage
        eyebrow={<PluginLink href={SOUND_HOME} className="hover:text-foreground">Sound</PluginLink>}
        title="Make"
        intro="Organize sound sessions in folders with inherited Qwen3-TTS setup, Weightroom model overrides, and vocal rules — or open Bit on the right to direct clips and cast voices."
        actions={
          <>
            <Button size="sm" variant="outline" onClick={() => setSetupOpen(true)}>
              <SlidersHorizontal className="size-3.5" /> Defaults
            </Button>
            <Button size="sm" variant="outline" onClick={() => setRulesOpen(true)}>
              <ScrollText className="size-3.5" /> Rules{library.data?.rules.length ? ` (${library.data.rules.length})` : ''}
            </Button>
            <Button size="sm" variant="outline" onClick={() => setNewFolderOpen(true)}>
              <FolderPlus className="size-3.5" /> New folder
            </Button>
            <Button size="sm" onClick={() => setNewSessionOpen(true)}>
              <Plus className="size-3.5" /> New session
            </Button>
          </>
        }
        toolbar={
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative max-w-sm flex-1">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
              <Input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search folders and sessions…" className="pl-8" />
            </div>
            <PluginLink href={SOUND_VOICES}>
              <Button size="sm" variant="ghost"><Mic className="size-3.5" /> Voice Bank</Button>
            </PluginLink>
          </div>
        }
        loading={library.isPending || sessions.isPending ? 'Sound › Make library' : false}
        error={error ?? (library.error ? errorMessage(library.error) : sessions.error ? errorMessage(sessions.error) : null)}
        empty={isEmpty ? (
          <EmptyState
            icon={AudioLines}
            title={q ? 'No matching Sound folders or sessions' : 'No Sound › Make sessions yet'}
            action={!q ? (
              <div className="flex gap-2">
                <Button size="sm" onClick={() => setNewSessionOpen(true)}><Plus className="size-3.5" /> New Sound session</Button>
                <Button size="sm" variant="outline" onClick={() => setNewFolderOpen(true)}><FolderPlus className="size-3.5" /> New folder</Button>
              </div>
            ) : undefined}
          >
            {q ? 'Try a different search term.' : 'Create a session to design voices, direct studio speakers, clone 3-second references, and build multi-speaker dialogues with Qwen3-TTS.'}
          </EmptyState>
        ) : undefined}
      >
        {visibleFolders.length > 0 && (
          <section className="space-y-2.5">
            <h2 className="text-small font-semibold uppercase tracking-wide text-muted-foreground">Folders</h2>
            <LibraryGrid min="14rem">
              {visibleFolders.map((folder) => {
                const subCount = allFolders.filter((f) => f.parent === folder.id).length
                const sessCount = allSessions.filter((s) => s.folder === folder.id).length
                const parts = [
                  `${sessCount} session${sessCount === 1 ? '' : 's'}`,
                  ...(subCount ? [`${subCount} subfolder${subCount === 1 ? '' : 's'}`] : []),
                  ...(folder.rules.length ? [`${folder.rules.length} rule${folder.rules.length === 1 ? '' : 's'}`] : []),
                ]
                return <FolderCard key={folder.id} href={soundFolderPage(folder.id)} title={folder.name} meta={parts.join(' · ')} />
              })}
            </LibraryGrid>
          </section>
        )}

        <section className="space-y-2.5">
          <div className="flex items-center justify-between">
            <h2 className="text-small font-semibold uppercase tracking-wide text-muted-foreground">
              {q ? 'Matching sessions' : 'Sessions'}
            </h2>
            {!q && allSessions.length > visibleSessions.length && (
              <span className="text-small text-muted-foreground">{allSessions.length} total across folders</span>
            )}
          </div>
          {visibleSessions.length === 0 ? (
            <EmptyState variant="inline" title="No root sessions here yet. Open a folder above or start a new session." />
          ) : (
            <LibraryGrid min="15rem">
              {visibleSessions.map((session) => (
                <ItemCard
                  key={session.id}
                  id={session.id}
                  href={soundSessionPage(session.id)}
                  fallbackIcon={AudioLines}
                  title={session.name}
                  subtitle={session.concept || session.description || undefined}
                  meta={`${session.engine} ${session.variant} · ${session.clipCount} clip${session.clipCount === 1 ? '' : 's'}${session.keptCount ? ` (${session.keptCount} kept)` : ''} · ${relativeDate(session.updatedAt)}`}
                  onDelete={handleDeleteSession}
                  deleteLabel="Delete session"
                />
              ))}
            </LibraryGrid>
          )}
        </section>
      </LibraryPage>

      <NewSessionDialog open={newSessionOpen} onOpenChange={setNewSessionOpen} />
      <NewFolderDialog open={newFolderOpen} onOpenChange={setNewFolderOpen} />
      <SoundScopeSetupDialog open={setupOpen} onOpenChange={setSetupOpen} target={{ kind: 'library' }} />
      <SoundRulesDialog open={rulesOpen} onOpenChange={setRulesOpen} target={{ kind: 'library' }} />
    </>
  )
}
