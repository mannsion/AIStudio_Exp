import { ChevronRight, FolderPlus, Hammer, Merge, Plus } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Button } from '~/components/ui/button'
import { ErrorLine } from '~/components/ui/alert'
import { EmptyState, LoadingLine } from '~/components/ui/empty-state'
import { LibraryGrid, LibraryPage } from '~/components/library/library-page'
import { ago, errorMessage, plural } from '~/lib/format'
import { formatBytes } from '~/lib/utils'
import { PluginLink } from '~/lib/plugins/host/context'
import { DeleteSessionDialog, NewFolderDialog, NewSessionButton } from '../library/dialogs'
import { useForgeLibrary, useForgeLines, useForgeSessions } from '../library/hooks'
import { FolderCard, SessionCard } from '../library/session-card'
import { lineHref, MERGE_HREF, mergeHref } from '../library/tree'
import { ARCHITECTURE_LABEL, NewExperimentDialog } from '../merge/experiment-bar'
import { useMergeLibrary, useMergeResidency } from '../merge/hooks'

const RECENT = 8
const NONE: never[] = []

/** The Merge Exp panel: the newest experiments with their architecture and how many of their candidates are in RAM, linking to the page. */
function MergePanel() {
  const library = useMergeLibrary()
  const residency = useMergeResidency()
  const [creating, setCreating] = useState(false)
  const newest = [...(library.data?.experiments ?? [])].sort((a, b) => b.updatedAt - a.updatedAt).slice(0, 4)
  const held = (id: string) => residency.data?.entries.filter((entry) => entry.experiment === id).length ?? 0
  return <section className="rounded-xl border border-border bg-card/30 px-4 py-4">
    <div className="flex items-center gap-3">
      <span className="flex size-9 shrink-0 items-center justify-center rounded-md bg-primary/10 text-primary"><Merge className="size-4" /></span>
      <div className="min-w-0 flex-1">
        <h2 className="font-serif text-ui font-semibold">Merge Exp</h2>
        {library.data ? <p className="text-small text-muted-foreground">
          {plural(library.data.experiments.length, 'experiment')}
          {residency.data?.available ? ` · ${formatBytes(residency.data.used)} of ${formatBytes(residency.data.budget)} merge RAM in use` : ''}
        </p>
          : library.error ? <ErrorLine variant="inline" message={errorMessage(library.error)} /> : <LoadingLine what="the experiments" className="text-small" />}
      </div>
      <Button variant="outline" size="xs" onClick={() => setCreating(true)}><Plus className="size-3" />New experiment</Button>
      <PluginLink href={MERGE_HREF} className="flex items-center gap-0.5 text-small text-muted-foreground hover:text-primary">Open<ChevronRight className="size-3.5" /></PluginLink>
    </div>
    {newest.length
      ? <ul className="mt-3 space-y-1 text-small">
        {newest.map((experiment) => <li key={experiment.id} className="flex min-w-0 items-baseline gap-2">
          <PluginLink href={mergeHref(experiment.id)} className="min-w-0 truncate font-medium hover:text-primary">{experiment.name}</PluginLink>
          <span className="shrink-0 text-[10px] text-muted-foreground">
            {experiment.architecture ? ARCHITECTURE_LABEL[experiment.architecture] : 'empty'} · {plural(experiment.candidates, 'candidate')}{held(experiment.id) ? ` · ${held(experiment.id)} in RAM` : ''} · {ago(experiment.updatedAt)}
          </span>
        </li>)}
      </ul>
      : library.data ? <p className="mt-3 text-small text-muted-foreground">No experiments yet. Merge checkpoints, diffusion models or LoRAs in ComfyUI with every method, per-block weights and test renders against the sources; a merge stays in RAM until you save it into the library.</p> : null}
    <NewExperimentDialog open={creating} onOpenChange={setCreating} />
  </section>
}

/**
 * /studio: the engine lines with their folders, the newest sessions and Merge Exp. Every session is pinned to one engine
 * line; folders organize sessions within a line.
 */
export function HomePage() {
  const engine = useForgeLines()
  const library = useForgeLibrary()
  const sessionsQuery = useForgeSessions()
  const [doomed, setDoomed] = useState<string | null>(null)
  const [folderLine, setFolderLine] = useState<string | null>(null)
  const sessions = sessionsQuery.data ?? NONE
  const folders = library.data?.folders ?? []
  const recent = useMemo(() => [...sessions].sort((a, b) => b.updatedAt - a.updatedAt).slice(0, RECENT), [sessions])
  const failure = engine.error ?? (library.isError ? library.error : null) ?? (sessionsQuery.isError ? sessionsQuery.error : null)
  const loading = engine.isPending || library.isPending || sessionsQuery.isPending
  const lines = engine.lines.filter((line) => !line.parent)

  return <LibraryPage title="Model Studio" intro="LoRA Forge finds the weights behind a look and forges them into new LoRAs. Merge Exp merges models and LoRAs and tests the result."
    actions={<NewSessionButton />} error={failure ? errorMessage(failure) : null} loading={loading && !failure ? 'Model Studio' : false}>
    {failure || loading ? null
      : <>
        {lines.map((line) => {
          const ids = new Set([line.id, ...engine.lines.filter((other) => other.parent === line.id).map((other) => other.id)])
          const rootFolders = folders.filter((folder) => ids.has(folder.line) && folder.parent === null).sort((a, b) => a.name.localeCompare(b.name))
          return <section key={line.id} className="rounded-xl border border-border bg-card/30">
            <header className="flex flex-wrap items-start gap-x-4 gap-y-2 px-4 py-3">
              <div className="flex min-w-0 flex-[1_1_18rem] items-start gap-3">
                <span className="mt-0.5 shrink-0 rounded-md bg-primary/15 px-2 py-0.5 font-sans text-small font-semibold text-primary">{line.short}</span>
                <div className="min-w-0 flex-1">
                  <div className="flex min-w-0 flex-wrap items-baseline gap-x-2">
                    <span className="truncate font-serif text-ui font-semibold">{line.label}</span>
                    <span className="shrink-0 text-small tabular-nums text-muted-foreground">{plural(sessions.filter((session) => ids.has(session.line)).length, 'session')} · {plural(folders.filter((folder) => ids.has(folder.line)).length, 'folder')}</span>
                  </div>
                  {line.description ? <p className="mt-0.5 line-clamp-2 text-small text-muted-foreground">{line.description}</p> : null}
                </div>
              </div>
              <div className="flex shrink-0 flex-wrap items-center gap-1.5">
                <NewSessionButton line={line.id} size="xs" />
                <Button variant="outline" size="xs" onClick={() => setFolderLine(line.id)}><FolderPlus className="size-3" />New folder</Button>
                <PluginLink href={lineHref(line.id)} className="px-1.5 text-small text-muted-foreground hover:text-primary">Open</PluginLink>
              </div>
            </header>
            {rootFolders.length
              ? <div className="grid gap-3 border-t border-border px-4 py-3 sm:grid-cols-2 xl:grid-cols-3">
                {rootFolders.map((folder) => <FolderCard key={folder.id} folder={folder}
                  sessionCount={sessions.filter((session) => session.folder === folder.id).length} folderCount={folders.filter((item) => item.parent === folder.id).length} />)}
              </div>
              : null}
          </section>
        })}
        {!lines.length ? <EmptyState variant="inline" title="No Qwen-Image engine line is set up in the agent docs." /> : null}

        <section className="space-y-3">
          <h2 className="flex items-center gap-2 font-serif text-ui font-semibold"><Hammer className="size-4 text-primary" />Recent sessions</h2>
          {recent.length
            ? <LibraryGrid min="12rem">
              {recent.map((session) => <SessionCard key={session.id} session={session}
                note={session.folder ? folders.find((folder) => folder.id === session.folder)?.name : undefined} onDelete={setDoomed} />)}
            </LibraryGrid>
            : <EmptyState variant="inline" title="No sessions yet. Start one with a concept, put LoRAs on the rack and render." />}
        </section>

        <MergePanel />
      </>}

    <DeleteSessionDialog sessionId={doomed} onClose={() => setDoomed(null)} />
    {folderLine ? <NewFolderDialog open onOpenChange={(open) => { if (!open) setFolderLine(null) }} line={folderLine} /> : null}
  </LibraryPage>
}
