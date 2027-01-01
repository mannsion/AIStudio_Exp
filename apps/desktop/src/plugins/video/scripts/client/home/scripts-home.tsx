import { useQuery } from '@tanstack/react-query'
import { Plus, ScrollText, Trash2 } from 'lucide-react'
import { memo, type ReactNode, useCallback, useMemo, useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { EmptyState, LoadingLine } from '~/components/ui/empty-state'
import { Tip } from '~/components/ui/tooltip'
import { ago, errorMessage, plural } from '~/lib/format'
import { PluginLink } from '~/lib/plugins/host/context'
import { withTabSession } from '~/lib/session/tab-session'
import { scriptsPage } from '~/plugins/video/contracts/paths'
import { itemUrl } from '../../contracts/storage'
import type { ScriptsSummary } from '../../contracts/types'
import { scriptsListQuery } from '../queries'
import { DeleteScriptsDialog, NewScriptsDialog } from '../workspace/dialogs'

/** A card's poster as this tab fetches it (the chosen take's poster or a first frame), null for a script with nothing to show. */
export function scriptsPosterSrc(summary: Pick<ScriptsSummary, 'id' | 'poster'>): string | null {
  const { id, poster } = summary
  return poster ? withTabSession(itemUrl(id, poster.item, poster.rev, true)) : null
}

/** One script: its 16:9 poster, name and how big it is; Delete shows on hover. */
const ScriptCard = memo(function ScriptCard({ item, onDelete }: { item: ScriptsSummary; onDelete: (id: string) => void }) {
  const poster = scriptsPosterSrc(item)
  const remove = useCallback(() => onDelete(item.id), [onDelete, item.id])
  const counts = item.shots ? `${plural(item.scenes, 'scene')} · ${plural(item.shots, 'shot')}` : 'Nothing written yet'
  return <div className="group relative min-w-0">
    <PluginLink href={scriptsPage(item.id)} className="flex flex-col gap-2.5 rounded-lg outline-none focus-visible:ring-2 focus-visible:ring-ring/50">
      <div className="relative aspect-video overflow-hidden rounded-lg bg-muted/30 ring-1 ring-border/50 group-hover:ring-border">
        {poster
          ? <img src={poster} alt="" loading="lazy" draggable={false} className="size-full object-cover" />
          : <div className="grid size-full place-items-center"><ScrollText className="size-7 text-muted-foreground/30" /></div>}
      </div>
      <div className="min-w-0 px-0.5">
        <p className="truncate text-[13px] leading-5 font-medium">{item.name}</p>
        <p className="mt-0.5 flex items-center gap-2 text-[11px] leading-4 text-muted-foreground tabular-nums">
          <span className="min-w-0 flex-1 truncate">{counts}</span>
          <span className="shrink-0">{ago(item.updatedAt)}</span>
        </p>
      </div>
    </PluginLink>
    <div className="absolute top-2 right-2 opacity-0 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100">
      <Tip label="Delete script" side="bottom">
        <button type="button" aria-label={`Delete script: ${item.name}`} onClick={remove}
          className="grid size-7 place-items-center rounded-md bg-black/55 text-white/90 outline-none backdrop-blur transition-colors hover:bg-destructive hover:text-white focus-visible:ring-2 focus-visible:ring-ring/50">
          <Trash2 className="size-3.5" />
        </button>
      </Tip>
    </div>
  </div>
})

/** /video/scripts: every script as a card, newest work first, and the way to start one. */
export function ScriptsHome() {
  const list = useQuery(scriptsListQuery())
  const [creating, setCreating] = useState(false)
  const [doomed, setDoomed] = useState<string | null>(null)
  const scripts = useMemo(() => [...(list.data ?? [])].sort((a, b) => b.updatedAt - a.updatedAt), [list.data])
  const create = useCallback(() => setCreating(true), [])
  const askDelete = useCallback((id: string) => setDoomed(id), [])
  const closeDelete = useCallback(() => setDoomed(null), [])
  const refetch = list.refetch
  const retry = useCallback(() => { void refetch() }, [refetch])
  const failure = list.error ? errorMessage(list.error) : null
  // an empty list has its own button in the middle of the page; the header's would be a second one
  const empty = Boolean(list.data) && scripts.length === 0
  const newButton = <Button size="sm" onClick={create}><Plus className="size-3.5" />New script</Button>

  let body: ReactNode
  if (failure && !list.data) body = <ErrorLine variant="page" message={failure} onRetry={retry} />
  else if (!list.data) body = <LoadingLine what="scripts" className="px-6 py-5" />
  else if (empty) {
    body = <div className="flex min-h-full items-center justify-center px-6 py-10">
      <EmptyState icon={ScrollText} title="No scripts yet" action={newButton} className="border-0 p-0">
        A script is a story as scenes and shots, with its characters, objects and places drawn once and kept the same.
      </EmptyState>
    </div>
  } else {
    body = <div className="flex flex-col gap-4 px-6 py-5">
      {failure ? <ErrorLine variant="banner" message={failure} onRetry={retry} /> : null}
      <div className="grid grid-cols-[repeat(auto-fill,minmax(15rem,1fr))] gap-x-4 gap-y-6">
        {scripts.map((item) => <ScriptCard key={item.id} item={item} onDelete={askDelete} />)}
      </div>
    </div>
  }

  return <>
    <div className="flex h-full min-h-0 flex-col">
      <header className="flex h-11 shrink-0 items-center gap-2 border-b border-border/60 px-4">
        <h1 className="text-[15px] font-semibold">Scripts</h1>
        {scripts.length ? <span className="text-[11px] text-muted-foreground tabular-nums">{scripts.length}</span> : null}
        {empty ? null : <div className="ml-auto">{newButton}</div>}
      </header>
      <div className="min-h-0 flex-1 overflow-y-auto">{body}</div>
    </div>
    {creating ? <NewScriptsDialog open onOpenChange={setCreating} /> : null}
    <DeleteScriptsDialog sessionId={doomed} onClose={closeDelete} />
  </>
}
