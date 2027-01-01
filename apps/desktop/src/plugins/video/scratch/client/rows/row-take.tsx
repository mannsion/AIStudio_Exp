import { ChevronLeft, ChevronRight, Film, Square } from 'lucide-react'
import { memo, useCallback } from 'react'
import { cn } from '~/lib/utils'
import { T } from '~/plugins/video/scratch/contracts/targets'
import type { ScratchTake } from '~/plugins/video/scratch/contracts/types'
import { takeName } from '../../domain/view'
import { type ScratchData, shallowEqual, useChosenTake, useRowBusyTake, useScratchActions, useScratchSelect } from '../state/scratch-context'
import { RunOverlay, TakeThumb } from '../takes/take-thumb'
import { useOpenTakeViewer } from '../takes/take-viewer'
import { useTakeActions } from '../takes/use-take-actions'
import { EMPTY_BOX, MEDIA_BOX, SourceFrame } from './row-source'
import { R } from './targets'

const NO_IDS: readonly string[] = []

/** A row's finished takes, oldest first (the switcher's order). */
const readyIds = (data: ScratchData, rowId: string): readonly string[] => {
  const takes = data.rowTakes.get(rowId)
  if (!takes) return NO_IDS
  const ready = takes.filter((take) => take.state === 'ready').sort((a, b) => a.number - b.number)
  return ready.length ? ready.map((take) => take.id) : NO_IDS
}

/** The newest take of a row when it did not make it (failed or cancelled), else none. */
const lastFailed = (data: ScratchData, rowId: string): ScratchTake | null => {
  const newest = data.rowTakes.get(rowId)?.[0]
  return newest && (newest.state === 'failed' || newest.state === 'cancelled') ? newest : null
}

/** ‹ 2/3 ›: steps the row's chosen take through its finished takes (shown while the pointer is on the box). */
function Switcher({ rowId, ids, chosen }: { rowId: string; ids: readonly string[]; chosen: string | null }) {
  const { chooseTake } = useScratchActions()
  const at = chosen ? ids.indexOf(chosen) : -1
  const step = (by: number) => {
    const next = ids[((at < 0 ? (by > 0 ? -1 : 0) : at) + by + ids.length) % ids.length]
    if (next && next !== chosen) void chooseTake(rowId, next)
  }
  return <span className="absolute right-1 bottom-1 z-10 hidden items-center rounded-sm bg-black/70 text-[11px] leading-5 text-white tabular-nums group-hover/take:flex group-focus-within/take:flex">
    <button type="button" aria-label="Choose the take before" title="Choose the take before" onClick={() => step(-1)} className="grid h-5 w-4 place-items-center hover:text-primary"><ChevronLeft className="size-3.5" /></button>
    <span title="The chosen take among this row's finished takes">{at < 0 ? '–' : at + 1}/{ids.length}</span>
    <button type="button" aria-label="Choose the take after" title="Choose the take after" onClick={() => step(1)} className="grid h-5 w-4 place-items-center hover:text-primary"><ChevronRight className="size-3.5" /></button>
  </span>
}

/**
 * The row's chosen take, beside its source and as big: its poster whole (a click opens it large in the take viewer, ▶ on hover
 * plays it in place); while a take of the row renders, its run over it (or over the source frame, the first time) with a stop;
 * ‹ 2/3 › on hover chooses among the finished takes. Nothing yet: a dark slot that says so; a failed take: why.
 */
export const RowTake = memo(function RowTake({ rowId, index }: { rowId: string; index: number }) {
  const chosen = useChosenTake(rowId)
  const busy = useRowBusyTake(rowId)
  const ids = useScratchSelect((data) => readyIds(data, rowId), shallowEqual)
  const failed = useScratchSelect((data) => lastFailed(data, rowId))
  const { sessionId } = useScratchActions()
  const { cancel } = useTakeActions()
  const openTake = useOpenTakeViewer()
  const chosenId = chosen?.id ?? null
  const open = useCallback(() => { if (chosenId) openTake({ kind: 'take', sessionId, takeId: chosenId }) }, [openTake, sessionId, chosenId])
  return <div data-scratch={R.player(rowId)} className={cn('group/take', MEDIA_BOX, !chosen && !busy && EMPTY_BOX)}>
    {chosen
      ? <TakeThumb take={chosen} playKey={`row:${rowId}`} scratch={T.take(chosen.id)} dim={Boolean(busy)} onOpen={open} className="size-full" />
      : busy
        ? <span aria-hidden className="absolute inset-0"><SourceFrame rowId={rowId} index={index} /></span>
        : failed
          ? <div title={`${takeName(failed)} ${failed.state === 'cancelled' ? 'was stopped' : 'failed'}${failed.error ? `: ${failed.error}` : ''}`}
            className="flex size-full flex-col items-center justify-center gap-1 bg-destructive/15 px-4 text-center text-destructive">
            <span className="text-[11px] font-semibold">{takeName(failed)} {failed.state === 'cancelled' ? 'was stopped' : 'failed'}</span>
            {failed.error ? <span className="line-clamp-3 text-[10px] leading-3.5 opacity-80">{failed.error}</span> : null}
          </div>
          : <div title="Not rendered yet: Render (Ctrl+Enter)" className="flex size-full flex-col items-center justify-center gap-1 text-neutral-500">
            <Film className="size-6" /><span className="text-[11px]">not rendered</span>
          </div>}
    {busy
      ? <>
        <RunOverlay take={busy} detail />
        <button type="button" aria-label={`Stop ${takeName(busy)}`} title={`Stop ${takeName(busy)}`} onClick={() => void cancel(busy)}
          className="absolute top-1 right-1 z-10 hidden size-6 place-items-center rounded-md bg-black/70 text-white hover:text-destructive group-hover/take:grid group-focus-within/take:grid"><Square className="size-3 fill-current" /></button>
      </>
      : null}
    {ids.length > 1 || (ids.length === 1 && !chosen) ? <Switcher rowId={rowId} ids={ids} chosen={chosenId} /> : null}
  </div>
})
