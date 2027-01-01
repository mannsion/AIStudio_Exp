import { Check, CircleX, Gauge, LoaderCircle, Maximize2, Mic, Sparkles, SquareArrowUp, Trash2, UserRoundCheck, X, type LucideIcon } from 'lucide-react'
import { memo, useMemo, useState } from 'react'
import { SyncedPlayers } from '~/components/studio-kit/synced-players'
import { ActionMenu } from '~/components/ui/action-menu'
import { Badge } from '~/components/ui/badge'
import { CheckBadge } from '../pool/pool-view'
import { Button } from '~/components/ui/button'
import { ContextMenu, type ContextMenuItem } from '~/components/ui/context-menu'
import { Progress } from '~/components/ui/progress'
import { cn } from '~/lib/utils'
import type { FinishOp, ScriptsItem } from '../../contracts/types'
import { isStale } from '../../domain/derive'
import { ItemThumb } from '../kit/item-thumb'
import { useOpenItem } from '../kit/item-viewer'
import { itemFileUrl, itemSideSrc } from '../kit/media'
import { type ScriptsActions, useDerived, useItem, useJob, usePreview, useScripts } from '../state/hooks'
import { WhatHappened } from './what-happened'

const live = (item: ScriptsItem) => item.state === 'queued' || item.state === 'running'

const FINISH_ACTIONS: { op: FinishOp; label: string; icon: LucideIcon }[] = [
  { op: 'fps48', label: '48 fps', icon: Gauge },
  { op: 'fps60', label: '60 fps', icon: Gauge },
  { op: 'upscale', label: '2× upscale', icon: SquareArrowUp },
  { op: 'sound', label: 'Fix the sound', icon: Mic },
  { op: 'faces', label: 'Refine faces', icon: UserRoundCheck },
]

/** What a finishing run is called on its take. */
const FINISH_LABEL: Record<FinishOp, string> = { fps48: '48 fps', fps60: '60 fps', upscale: '2× upscale', sound: 'sound fixed', faces: 'faces refined' }

/** A running take's real progress as a fraction, or null while there is none to show. */
function useFraction(itemId: string): number | null {
  const job = useJob(itemId)
  return job?.progress && job.progress.max > 0 && job.progress.unit !== 'bytes' ? Math.min(1, job.progress.value / job.progress.max) : null
}

/** The takes of a shot, newest first, each finishing run right after the take it came from. */
function orderTakes(takes: ScriptsItem[]): ScriptsItem[] {
  const ids = new Set(takes.map((take) => take.id))
  const out: ScriptsItem[] = []
  const placed = new Set<string>()
  const add = (take: ScriptsItem) => {
    if (placed.has(take.id)) return
    placed.add(take.id)
    out.push(take)
    takes.filter((other) => other.finish?.from === take.id).forEach(add)
  }
  takes.filter((take) => !take.finish || !ids.has(take.finish.from)).forEach(add)
  // finishing runs whose chain loops back on itself (no take to start from) still show, last
  takes.forEach(add)
  return out
}

/** The finishing entries of the menus, on a ready take. */
function finishEntries(take: ScriptsItem, actions: ScriptsActions) {
  return FINISH_ACTIONS.map(({ op, label, icon }) => ({ label, icon, disabled: take.state !== 'ready', onSelect: () => void actions.finish({ take: take.id, op }) }))
}

/** What the user can do with a take, for its right-click menu. */
function takeMenu(take: ScriptsItem, chosen: boolean, shotId: string, actions: ScriptsActions, view: (id: string) => void): ContextMenuItem[] {
  return [
    { label: 'View large', icon: Maximize2, disabled: take.state !== 'ready', onSelect: () => view(take.id) },
    null,
    ...(take.state === 'ready' && !chosen ? [{ label: 'Use this take', icon: Check, onSelect: () => void actions.change({ type: 'shot.choose', id: shotId, take: take.id }) }, null] : []),
    ...(take.state === 'ready' ? [...finishEntries(take, actions), null] : []),
    live(take)
      ? { label: 'Stop', icon: X, onSelect: () => void actions.cancel(take.id) }
      : { label: 'Remove', icon: Trash2, destructive: true, onSelect: () => void actions.removeItem(take.id) },
  ]
}

/** One take in the strip: its poster (a live frame while it renders), its state and its progress. */
const TakeTile = memo(function TakeTile({ take, selected, chosen, stale, menu, onSelect, onView }: {
  take: ScriptsItem; selected: boolean; chosen: boolean; stale: boolean; menu: ContextMenuItem[]; onSelect: (id: string) => void; onView: (id: string) => void
}) {
  const fraction = useFraction(take.id)
  const preview = usePreview(live(take) ? take.id : null)
  return <ContextMenu items={menu}>
    <button type="button" aria-pressed={selected} aria-label={`Take: ${take.label}`} onClick={() => onSelect(take.id)} onDoubleClick={() => { if (take.state === 'ready') onView(take.id) }}
      className={cn('relative flex w-36 shrink-0 flex-col gap-1 rounded-md border bg-card p-1 text-left', selected ? 'border-primary ring-1 ring-primary' : 'border-border/60 hover:bg-accent/50')}>
      <div className="relative aspect-video w-full overflow-hidden rounded">
        {preview ? <img src={preview.url} alt="" className="size-full object-contain" /> : <ItemThumb item={take} thumb className="size-full" />}
      </div>
      <div className="flex min-h-5 flex-wrap items-center gap-1">
        {take.finish ? <Badge>{FINISH_LABEL[take.finish.op] ?? take.finish.op}</Badge> : null}
        {chosen ? <Badge tone="good" icon={Check}>Chosen</Badge> : null}
        {stale && take.state === 'ready' ? <Badge tone="warn" title="Made from older inputs">Out of date</Badge> : null}
        <CheckBadge item={take} />
        {take.state === 'failed' ? <Badge tone="bad" icon={CircleX}>Failed</Badge> : null}
        {take.state === 'cancelled' ? <Badge>Stopped</Badge> : null}
        {live(take) ? <Badge tone="accent" icon={LoaderCircle}>{take.state === 'queued' ? 'Waiting' : fraction === null ? 'Rendering' : `Rendering ${Math.round(fraction * 100)}%`}</Badge> : null}
      </div>
      {live(take) ? <Progress fraction={fraction} size="xs" label="Render progress" /> : null}
    </button>
  </ContextMenu>
})

/** The selected take large: a player once it is ready, the live frame or the reason while it is not. */
function BigTake({ takeId, menu, onView }: { takeId: string; menu: ContextMenuItem[]; onView: (id: string) => void }) {
  const { sessionId } = useScripts()
  const take = useItem(takeId)
  const fraction = useFraction(takeId)
  const preview = usePreview(take && live(take) ? takeId : null)
  if (!take) return null
  if (take.state === 'ready' && take.media?.type === 'video') {
    return <ContextMenu items={menu}>
      <div className="aspect-video w-full overflow-hidden rounded-md bg-black" onDoubleClick={() => onView(take.id)}>
        <SyncedPlayers layout="one" keys sources={[{
          id: take.id, url: itemFileUrl(sessionId, take), label: take.label, poster: itemSideSrc(sessionId, take, 'poster.jpg'),
          frames: take.media.frames ?? null, fps: take.media.fps,
        }]} />
      </div>
    </ContextMenu>
  }
  return <ContextMenu items={menu}>
    <div className="relative flex aspect-video w-full flex-col items-center justify-center gap-2 overflow-hidden rounded-md bg-muted/40 p-3 text-center text-small text-muted-foreground">
      {preview ? <img src={preview.url} alt="" className="absolute inset-0 size-full object-contain opacity-80" /> : null}
      {live(take)
        ? <div className="relative w-2/3 space-y-1"><p>{take.state === 'queued' ? 'Waiting for its turn' : 'Rendering'}{fraction !== null ? ` ${Math.round(fraction * 100)}%` : ''}</p><Progress fraction={fraction} size="sm" label="Render progress" /></div>
        : <p className={cn('relative', take.state === 'failed' && 'text-destructive')}>{take.state === 'failed' ? take.error ?? 'This take failed.' : 'This take was stopped.'}</p>}
    </div>
  </ContextMenu>
}

/** The take review: the selected take large with what to do with it, the strip of takes, and what happened to the selected one. */
export function TakesPanel({ shotId }: { shotId: string }) {
  const { session, index, actions } = useScripts()
  const derived = useDerived(shotId)
  const [picked, setPicked] = useState<string | null>(null)
  const openItem = useOpenItem()
  const own = index.takesByShot.get(shotId)
  const takes = useMemo(() => orderTakes([...own ?? []].sort((a, b) => b.createdAt - a.createdAt)), [own])
  if (!derived || !session) return null
  const chosenId = derived.shot.chosenTake
  const newest = [...takes].sort((a, b) => b.createdAt - a.createdAt)[0]
  const selected = takes.find((take) => take.id === picked) ?? takes.find((take) => take.id === chosenId) ?? newest ?? null
  const readyIds = takes.filter((take) => take.state === 'ready').map((take) => take.id)
  const view = (id: string) => openItem(id, readyIds)
  const menuOf = (take: ScriptsItem) => takeMenu(take, take.id === chosenId, shotId, actions, view)

  if (!selected) {
    return <section aria-label="Take" className="space-y-2">
      <div className="flex aspect-video w-full items-center justify-center rounded-md border border-dashed border-border px-3 text-center text-small text-muted-foreground">
        No take yet. Make the take to see this shot here.
      </div>
    </section>
  }

  return <section aria-label="Take" className="space-y-3">
    <BigTake takeId={selected.id} menu={menuOf(selected)} onView={view} />
    <div className="flex flex-wrap items-center gap-1.5">
      {selected.state === 'ready' && chosenId !== selected.id
        ? <Button size="sm" onClick={() => void actions.change({ type: 'shot.choose', id: shotId, take: selected.id })}><Check className="size-3.5" />Use this take</Button>
        : null}
      {selected.state === 'ready'
        ? <div className="inline-flex items-center gap-0.5 rounded-md border border-border pl-2 text-small">
          <Sparkles className="size-3.5 text-muted-foreground" aria-hidden />Finish
          <ActionMenu label="Finish" items={finishEntries(selected, actions)} />
        </div>
        : null}
      {live(selected) ? <Button variant="outline" size="sm" onClick={() => void actions.cancel(selected.id)}><X className="size-3.5" />Stop</Button> : null}
      {!live(selected) ? <Button variant="outline" size="sm" onClick={() => void actions.removeItem(selected.id)}><Trash2 className="size-3.5" />Remove</Button> : null}
      {isStale(selected, derived) && selected.state === 'ready' ? <span className="text-small text-amber-700 dark:text-amber-400">Out of date: the script changed since this take.</span> : null}
    </div>
    <div className="flex gap-2 overflow-x-auto pb-1">
      {takes.map((take) => <TakeTile key={take.id} take={take} selected={take.id === selected.id} chosen={take.id === chosenId} stale={isStale(take, derived)} menu={menuOf(take)} onSelect={setPicked} onView={view} />)}
    </div>
    <WhatHappened take={selected} derived={derived} />
  </section>
}
