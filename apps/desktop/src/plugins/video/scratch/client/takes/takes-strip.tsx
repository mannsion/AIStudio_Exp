import { Download, Square, Star, X } from 'lucide-react'
import { memo, useCallback } from 'react'
import { clock } from '~/lib/format'
import { Strip, type StripCell } from '~/components/pictures/strip'
import { cn } from '~/lib/utils'
import { T } from '~/plugins/video/scratch/contracts/targets'
import type { ScratchTake } from '~/plugins/video/scratch/contracts/types'
import { takeKey } from '../../domain/clip'
import { takeBusy, takeName } from '../../domain/view'
import { scratchTakeSrc } from '../api'
import { R } from '../rows/targets'
import { chosenOf, rowOf, useRowTakes, useScratchActions, useScratchSelect } from '../state/scratch-context'
import { useDiscardTake } from './discard-take'
import { RunOverlay, TakeThumb } from './take-thumb'
import { useOpenTakeViewer } from './take-viewer'
import { useTakeActions } from './use-take-actions'

const takeId = (take: ScratchTake) => take.id

const TILE = 'relative h-[81px] w-36 shrink-0'
const CORNER = 'grid size-5 place-items-center rounded-sm bg-black/65 text-white outline-none hover:bg-black/85 focus-visible:ring-1 focus-visible:ring-white/70'

/** What the tile says under it: seed and length, or why it failed. */
const caption = (take: ScratchTake) => `seed ${take.tuning.seed}${take.seconds ? ` · ${clock(take.seconds)}` : ''}`

/**
 * One take of the row, 144 wide: its poster (a click opens it large, ▶ on hover plays it in place), its number, seed and length;
 * on hover ⤓ downloads its clip, ★ chooses it, ✕ throws it away, ■ stops it while it runs.
 */
const TakeTile = memo(function TakeTile({ rowId, take, chosen, stale, onDiscard }: { rowId: string; take: ScratchTake; chosen: boolean; stale: boolean; onDiscard: (take: ScratchTake) => void }) {
  const { chooseTake, sessionId } = useScratchActions()
  const { cancel } = useTakeActions()
  const openTake = useOpenTakeViewer()
  const open = useCallback(() => openTake({ kind: 'take', sessionId, takeId: take.id }), [openTake, sessionId, take.id])
  const busy = takeBusy(take)
  const ready = take.state === 'ready'
  const failed = take.state === 'failed' || take.state === 'cancelled'
  const corner = <>
    <span className={cn('pointer-events-none absolute top-0.5 left-0.5 rounded-sm px-1 text-[10px] leading-3.5 font-semibold tabular-nums', chosen ? 'bg-primary text-primary-foreground' : 'bg-black/65 text-white')}>{take.number}</span>
    <span className="absolute top-0.5 right-0.5 z-10 flex gap-0.5 opacity-0 transition-opacity group-hover/tile:opacity-100 focus-within:opacity-100">
      {ready
        ? <a href={scratchTakeSrc(sessionId, take.id, 'clip', { download: true })} download data-bit-free aria-label={`Download ${takeName(take)}`} title="Download the clip" className={CORNER}><Download className="size-3" /></a>
        : null}
      {ready
        ? <button type="button" aria-pressed={chosen} aria-label={chosen ? `${takeName(take)} is the row's take` : `Choose ${takeName(take)}`} title={chosen ? 'The take this row uses' : 'Use this take for the row'}
          onClick={() => { if (!chosen) void chooseTake(rowId, take.id) }} className={CORNER}><Star className={cn('size-3', chosen && 'fill-amber-400 text-amber-400')} /></button>
        : null}
      {busy
        ? <button type="button" aria-label={`Stop ${takeName(take)}`} title="Stop it" onClick={() => void cancel(take)} className={CORNER}><Square className="size-2.5 fill-current" /></button>
        : <button type="button" aria-label={`Throw ${takeName(take)} away`} title="Throw it away" onClick={() => onDiscard(take)} className={cn(CORNER, 'hover:text-destructive')}><X className="size-3" /></button>}
    </span>
    {chosen ? <Star aria-hidden className="pointer-events-none absolute right-1 bottom-4 size-3 fill-amber-400 text-amber-400 group-hover/tile:hidden" /> : null}
    {stale ? <span title="Made from another take of the row above than the one it uses now" className="absolute right-1 bottom-1 size-2 rounded-full bg-amber-500 ring-2 ring-black/40" /> : null}
    <span className={cn('pointer-events-none absolute inset-x-0 bottom-0 truncate bg-gradient-to-t from-black/75 to-transparent pt-2 pr-1 text-[10px] leading-3.5 text-white tabular-nums', ready ? 'pl-8' : 'pl-1')}>{caption(take)}</span>
  </>
  return <div data-scratch={T.take(take.id)} className={cn('group/tile', TILE, chosen && 'rounded-sm ring-2 ring-primary')}>
    {ready
      ? <TakeThumb take={take} playKey={`take:${take.id}`} onOpen={open} length={false} className="size-full">{corner}</TakeThumb>
      : <div title={failed ? `${takeName(take)} ${take.state === 'cancelled' ? 'was stopped' : 'failed'}${take.error ? `: ${take.error}` : ''}` : undefined}
        className={cn('relative size-full overflow-hidden rounded-sm', failed ? 'bg-destructive/20' : 'bg-neutral-900')}>
        {busy ? <RunOverlay take={take} /> : <span className="absolute inset-0 grid place-items-center text-[10px] font-medium text-destructive">{take.state === 'cancelled' ? 'Stopped' : 'Failed'}</span>}
        {corner}
      </div>}
  </div>
})

/**
 * Takes (n): the row's takes in one horizontal strip, newest first. A click opens a take large (the same viewer as the row's take
 * box), ▶ plays it in its tile; ⤓ downloads it, ★ makes it the row's take (what the string, the stitch and the row below use),
 * ✕ throws it away after asking, ■ stops one rendering.
 */
export const TakesStrip = memo(function TakesStrip({ rowId, wrap }: { rowId: string; wrap?: boolean }) {
  const takes = useRowTakes(rowId)
  const chosen = useScratchSelect((data) => { const row = rowOf(data, rowId); return row ? chosenOf(data, row)?.id ?? null : null })
  // a take continuing another take of the row above than the one that row uses now
  const source = useScratchSelect((data) => {
    const index = data.rowIndex.get(rowId)
    if (!index) return null
    const above = chosenOf(data, data.session.rows[index - 1]!)
    return above ? takeKey(above.id) : ''
  })
  const discard = useDiscardTake()
  const ask = discard.ask
  const renderTile = useCallback((take: ScratchTake, cell: StripCell) => <TakeTile rowId={rowId} take={take} chosen={cell.selected} onDiscard={ask}
    stale={source !== null && take.state === 'ready' && Boolean(take.clip.continueFrom) && take.clip.continueFrom!.key !== source} />, [rowId, ask, source])
  return <div data-scratch={R.takes(rowId)} className="min-w-0 px-1 py-1">
    <Strip items={takes} getKey={takeId} selectedKey={chosen} renderTile={renderTile} label="Takes" className={cn('gap-1', wrap && 'flex-wrap content-start overflow-visible pb-0')}
      empty={<p className="px-1 text-[11px] leading-5 text-muted-foreground">No takes yet: render the row (Ctrl+Enter).</p>} />
    {discard.dialog}
  </div>
})
