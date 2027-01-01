import * as Popover from '@radix-ui/react-popover'
import { AudioLines, Check, Copy, Info, Maximize2, Search, Square, Trash2, X } from 'lucide-react'
import { useMemo, useState, useEffect, useRef, type ReactNode } from 'react'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { Switch } from '~/components/ui/switch'
import { cn } from '~/lib/utils'
import type { ScratchTake } from '~/plugins/video/scratch/contracts/types'
import { activeOutput } from '~/plugins/video/scratch/domain/rows'
import { takeBusy } from '~/plugins/video/scratch/domain/view'
import { shallowEqual, useScratchActions, useScratchSelect } from '~/plugins/video/scratch/client/state/scratch-context'
import { scratchCalls } from '~/plugins/video/scratch/client/calls'
import { RunOverlay, TakeThumb } from '~/plugins/video/scratch/client/takes/take-thumb'
import { FrameViewer } from './frame-viewer'
import { inlinePlay } from '~/plugins/video/scratch/client/takes/inline-play'
import { useTakeActions } from '~/plugins/video/scratch/client/takes/use-take-actions'
import { recipeInfo, shortName, TakeMeta } from './take-meta'

const lengthOf = (take: ScratchTake) => `${Math.round((take.seconds ?? take.clip.seconds) * 10) / 10}s`
const NO_TAKES: readonly ScratchTake[] = []

/** What a render can be found by: prompt words, recipe, LoRAs, model, its number in its video. */
function haystack(take: ScratchTake) {
  return [take.prompt, take.words.shots[0]?.text, recipeInfo(take.lane).label, take.recipe?.model && shortName(take.recipe.model), ...(take.recipe?.loras.map((lora) => shortName(lora.name)) ?? [])].filter(Boolean).join(' ').toLowerCase()
}

function TakeCard({ take, source, active, manual, open, onToggle, onViewLarge, onDiscard, onActivate, onNewest }: {
  /** A cleaned output's take: the number of the take whose sound it cleaned (null once that take is deleted). */
  take: ScratchTake; source: number | null; active: boolean; manual: boolean; open: boolean; onToggle: () => void; onViewLarge: (at?: number) => void; onDiscard: () => void; onActivate: () => void; onNewest: () => void
}) {
  const { cancel } = useTakeActions()
  const info = recipeInfo(take.lane)
  const busy = takeBusy(take)
  const ready = take.state === 'ready'
  const failed = take.state === 'failed' || take.state === 'cancelled'
  // corners: length top left, recipe top right, Active bottom left, play bottom right with delete, details and make-active beside it
  return <Popover.Root open={open} onOpenChange={(next) => { if (next !== open) onToggle() }}>
    <Popover.Anchor asChild>
      <article className={cn('group/card relative h-[126px] w-[224px] shrink-0 overflow-hidden rounded-md bg-black', active ? 'ring-2 ring-emerald-500' : open && 'ring-2 ring-primary')} title={take.soundFrom ? `Take ${take.number}: ${source ? `take ${source}` : 'a deleted take'} with its sound cleaned (the same picture)` : take.words.shots[0]?.text?.trim()}>
        {ready
          ? <TakeThumb take={take} playKey={`h3test:${take.id}`} onOpen={onViewLarge} playCorner="right" className="size-full" />
          : <div className={cn('relative size-full', failed ? 'bg-destructive/15' : 'bg-neutral-900')}>
            {busy ? <RunOverlay take={take} detail /> : <span className="absolute inset-0 grid place-items-center text-sm font-medium text-destructive">{take.state === 'cancelled' ? 'Stopped' : 'Failed'}</span>}
          </div>}
        <span className={cn('pointer-events-none absolute top-1 right-1 rounded border px-1.5 text-[11px] leading-5 font-semibold', info.color)}>{info.label} <span className="font-normal opacity-80">#{take.number}</span></span>
        {take.soundFrom
          ? <span className="pointer-events-none absolute top-7 right-1 flex items-center gap-1 rounded bg-cyan-600/90 px-1.5 text-[11px] leading-5 font-semibold text-white">
            <AudioLines className="size-3" />{source ? `Clean sound of #${source}` : 'Clean sound'}
          </span>
          : null}
        {active ? <span className="pointer-events-none absolute bottom-1 left-1 rounded bg-black/70 px-1.5 text-[11px] leading-5 font-semibold text-emerald-400">Active</span> : null}
        <button type="button" aria-label="Details" title="Details" onClick={onToggle} className="absolute right-15 bottom-1 z-10 grid size-6 place-items-center rounded bg-black/60 text-white opacity-0 outline-none group-hover/card:opacity-100 hover:bg-black focus-visible:opacity-100"><Info className="size-3.5" /></button>
        {ready && !active ? <button type="button" aria-label="Make this the active output" title="Make this the active output (what continues from this video)" onClick={(event) => { event.stopPropagation(); onActivate() }}
          className="absolute right-8 bottom-1 z-10 grid size-6 place-items-center rounded bg-black/60 text-white opacity-0 outline-none transition-opacity group-hover/card:opacity-100 hover:bg-emerald-600 focus-visible:opacity-100"><Check className="size-3.5" /></button> : null}
        {busy ? <button type="button" aria-label="Stop this render" title={take.state === 'queued' ? 'Stop: take it out of the queue' : 'Stop this render'} onClick={(event) => { event.stopPropagation(); void cancel(take) }}
          className="absolute right-1 bottom-1 z-10 flex h-6 items-center gap-1 rounded bg-black/70 px-2 text-[11px] font-medium text-white outline-none hover:bg-destructive focus-visible:ring-2 focus-visible:ring-ring"><Square className="size-3 fill-current" />Stop</button> : null}
        {!busy ? <ConfirmDelete label="Delete this take" onDelete={onDiscard} className="absolute right-22 bottom-1 z-10" /> : null}
      </article>
    </Popover.Anchor>
    <Popover.Portal>
      <Popover.Content side="top" align="start" sideOffset={6} collisionPadding={12} className="z-50 w-[26rem] rounded-lg border border-border bg-popover p-3 text-popover-foreground shadow-xl outline-none">
        {failed && take.error ? <p className="mb-2 text-sm break-words whitespace-pre-wrap text-destructive">{take.error}</p> : null}
        <TakeMeta take={take} source={source} />
        <div className="mt-3 flex flex-wrap gap-2">
          {ready ? <Button variant="outline" size="sm" onClick={() => onViewLarge()}><Maximize2 className="size-3.5" />Frames</Button> : null}
          {ready && !active ? <Button variant="outline" size="sm" onClick={onActivate}><Check className="size-3.5" />Make active</Button> : null}
          {active && manual ? <Button variant="outline" size="sm" onClick={onNewest}>Newest is active</Button> : null}
          <Button variant="outline" size="sm" onClick={() => void navigator.clipboard?.writeText(take.prompt).catch(() => {})}><Copy className="size-3.5" />Copy prompt</Button>
          {busy
            ? <Button variant="outline" size="sm" onClick={() => void cancel(take)}><Square className="size-3.5" />Cancel</Button>
            : <Button variant="outline" size="sm" onClick={onDiscard} className="text-destructive"><Trash2 className="size-3.5" />Delete</Button>}
        </div>
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}

/** H3Test's output pane: the active video's renders, newest first, with search; each says the recipe that made it. */
export function OutputPane({ focusRowId }: { focusRowId: string | null }) {
  // this video's renders only, and the same list while none of them changes: another video's render never redraws this pane
  const mine = useScratchSelect((data) => focusRowId ? data.rowTakes.get(focusRowId) ?? NO_TAKES : data.takes, shallowEqual)
  const { sessionId } = useScratchActions()
  const [viewing, setViewing] = useState<{ id: string; at?: number } | null>(null)
  const { run, notify } = useScratchActions()
  // a deleted output says nothing about takes or other videos
  const discard = (take: ScratchTake) => void run(async () => { await scratchCalls.deleteTake(sessionId, take.id); notify('Output deleted') })
  const [query, setQuery] = useState('')
  const [openId, setOpenId] = useState<string | null>(null)
  // the active output: the one made active, else the newest finished one
  const row = useScratchSelect((data) => data.session.rows.find((one) => one.id === focusRowId) ?? null)
  const activeId = row ? activeOutput(row, mine)?.id ?? null : null
  const manual = Boolean(row?.chosenTakeId && row.chosenTakeId === activeId)
  const { chooseTake, setRow } = useScratchActions()
  // a cleaned output names the take it cleaned, always one of this video's own
  const numbers = useMemo(() => new Map(mine.map((take) => [take.id, take.number])), [mine])
  const shown = useMemo(() => {
    const needle = query.trim().toLowerCase()
    // a take and its cleaned outputs sit side by side, the cleaned ones first, the group placed by its newest output
    const byId = new Map(mine.map((take) => [take.id, take]))
    const rootOf = (take: ScratchTake) => {
      let at = take
      for (let hops = 0; at.soundFrom && byId.has(at.soundFrom) && hops < mine.length; hops++) at = byId.get(at.soundFrom)!
      return at.id
    }
    const newest = new Map<string, number>()
    for (const take of mine) newest.set(rootOf(take), Math.max(newest.get(rootOf(take)) ?? 0, take.createdAt))
    return mine
      .filter((take) => !needle || haystack(take).includes(needle))
      .sort((a, b) => newest.get(rootOf(b))! - newest.get(rootOf(a))! || b.createdAt - a.createdAt || b.number - a.number)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mine, query])
  if (mine.length === 0) return <div className="grid h-full place-items-center"><p className="text-sm text-muted-foreground">Nothing rendered yet. Pick a recipe and hit Render.</p></div>
  return <div className="flex h-full min-h-0 flex-col">
    <header className="flex shrink-0 flex-wrap items-center gap-x-3 gap-y-1 border-b border-border px-4 py-1.5">
      <h2 className="text-sm font-semibold">Output <span className="font-normal text-muted-foreground">{query.trim() ? `${shown.length} found` : mine.length}</span></h2>
      <div className="relative w-72">
        <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground" />
        <Input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search prompt, recipe, LoRA, model…" aria-label="Search the output" className="h-8 pl-9" />
      </div>
    </header>
    <TopScrolled className="min-h-0 flex-1 px-3 py-1.5">
      {mine.length === 0
        ? <div className="grid h-full min-h-40 place-items-center text-center"><p className="text-sm text-muted-foreground">Nothing rendered yet. Pick a recipe and hit Render.</p></div>
        : shown.length === 0
          ? <p className="py-10 text-center text-sm text-muted-foreground">No render matches.</p>
          : <div className="flex items-start gap-2">
            {shown.map((take) => <TakeCard key={take.id} take={take} source={take.soundFrom ? numbers.get(take.soundFrom) ?? null : null} active={take.id === activeId} manual={manual} onActivate={() => void (row && chooseTake(row.id, take.id))} onNewest={() => void (row && setRow(row.id, { chosenTakeId: null }))} open={openId === take.id}
              onToggle={() => setOpenId(openId === take.id ? null : take.id)} onViewLarge={(at) => { inlinePlay.stop(); setViewing({ id: take.id, at }) }} onDiscard={() => discard(take)} />)}
          </div>}
    </TopScrolled>
    {viewing ? <FrameViewer key={viewing.id} sessionId={sessionId} takeId={viewing.id} startAt={viewing.at} open onOpenChange={(open) => { if (!open) setViewing(null) }} /> : null}
  </div>
}


/**
 * A row that scrolls sideways with its scrollbar on top (a strip the width of the row's content, kept in step both ways) and with the
 * mouse wheel: a scrollbar under a row of videos sits out of sight.
 */
function TopScrolled({ className, children }: { className?: string; children: ReactNode }) {
  const top = useRef<HTMLDivElement>(null)
  const body = useRef<HTMLDivElement>(null)
  const spacer = useRef<HTMLDivElement>(null)
  const syncing = useRef(false)
  // one observer for the pane's life: with no dependencies this ran on every render, tearing the observer down and building it
  // again each time the output redrew. The row of cards is this element's own child, so a card added or taken away is a child
  // list change here, and the observer follows the row again then.
  useEffect(() => {
    const element = body.current
    if (!element) return
    const fit = () => { if (spacer.current) spacer.current.style.width = `${element.scrollWidth}px` }
    const watch = new ResizeObserver(fit)
    const follow = () => {
      watch.disconnect()
      watch.observe(element)
      for (const child of element.children) watch.observe(child)
      fit()
    }
    follow()
    const children = new MutationObserver(follow)
    children.observe(element, { childList: true })
    return () => { children.disconnect(); watch.disconnect() }
  }, [])
  const follow = (from: HTMLDivElement | null, to: HTMLDivElement | null) => { if (!from || !to || syncing.current) return; syncing.current = true; to.scrollLeft = from.scrollLeft; syncing.current = false }
  return <div className={cn('flex min-h-0 flex-col', className)}>
    <div ref={top} onScroll={() => follow(top.current, body.current)} className="h-3 shrink-0 overflow-x-auto overflow-y-hidden"><div ref={spacer} className="h-px" /></div>
    <div ref={body} onScroll={() => follow(body.current, top.current)} onWheel={(event) => { if (!event.deltaX && body.current) { body.current.scrollLeft += event.deltaY } }}
      className="min-h-0 flex-1 overflow-x-auto overflow-y-auto p-1 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden">{children}</div>
  </div>
}

/**
 * A delete that takes two clicks: the first arms it (it turns red and says Delete?), the second within three seconds deletes, so a
 * click meant for the button beside it never loses anything.
 */
export function ConfirmDelete({ label, onDelete, className }: { label: string; onDelete: () => void; className?: string }) {
  const [armed, setArmed] = useState(false)
  useEffect(() => {
    if (!armed) return
    const timer = window.setTimeout(() => setArmed(false), 3000)
    return () => window.clearTimeout(timer)
  }, [armed])
  return <button type="button" aria-label={armed ? `${label}: click again to delete` : label} title={armed ? 'Click again to delete' : label}
    onClick={(event) => { event.stopPropagation(); if (armed) { setArmed(false); onDelete() } else setArmed(true) }}
    onMouseLeave={() => setArmed(false)}
    className={cn('flex h-6 items-center gap-1 rounded px-1.5 text-[11px] font-medium text-white outline-none transition-opacity focus-visible:opacity-100',
      armed ? 'bg-destructive opacity-100' : 'bg-black/60 opacity-0 group-hover/card:opacity-100 group-hover:opacity-100 hover:bg-destructive', className)}>
    <X className="size-3.5" />{armed ? 'Delete?' : null}
  </button>
}
