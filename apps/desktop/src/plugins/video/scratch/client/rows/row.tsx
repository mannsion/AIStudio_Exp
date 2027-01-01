import { memo, type MouseEvent, useCallback } from 'react'
import { cn } from '~/lib/utils'
import type { H3Words } from '~/lib/video/types'
import { rowOf, type RowStatus, useRowStatus, useScratchActions, useScratchSelect } from '../state/scratch-context'
import { WordsProvider } from '../words/words-context'
import { RowActions } from './row-actions'
import { RowPrompt } from './row-prompt'
import { RowSource } from './row-inputs'
import { RowTake } from './row-take'
import { selectRow, useRowSelected } from './selection'
import { R } from './targets'

/** The collapsed strip: the 128px media boxes with 4px above and below; with the row's hairline a collapsed row is 137px (the rows view's estimate). */
export const ROW_HEIGHT = 137

const DOT: Record<Exclude<RowStatus, 'none'>, string> = { queued: 'bg-muted-foreground/70', running: 'bg-sky-500', ready: 'bg-emerald-500', failed: 'bg-destructive' }
const STATUS: Record<RowStatus, string> = { none: 'No take yet', queued: 'A take is waiting in the queue', running: 'A take is rendering', ready: 'The chosen take is ready', failed: 'The newest take did not make it' }

/** A double-click on the strip opens the row's Details, unless it lands on a control (a word picked in the prompt, a button). */
const onControl = (event: MouseEvent) => event.target instanceof Element && Boolean(event.target.closest('input, textarea, select, button, a, video, [role="tab"]'))

/** The row's number and, under it, its status: nothing yet, waiting, rendering (a pulse), its take ready, or failed. */
const Gutter = memo(function Gutter({ rowId, number, selected }: { rowId: string; number: number; selected: boolean }) {
  const status = useRowStatus(rowId)
  return <div className="flex w-7 shrink-0 flex-col items-center justify-center gap-1.5" title={STATUS[status]}>
    <span className={cn('text-[11px] leading-none tabular-nums', selected ? 'font-semibold text-foreground' : 'text-muted-foreground')}>{number}</span>
    <span className="relative flex size-1.5">
      {status === 'running' ? <span className="absolute inline-flex size-full animate-ping rounded-full bg-sky-400 opacity-75" /> : null}
      {status !== 'none' ? <span className={cn('relative inline-flex size-1.5 rounded-full', DOT[status])} /> : null}
    </span>
  </div>
})

/**
 * One video of the string, one 137px line that never grows: number and status; the source (row 1's first frame, or the end of
 * the take it continues) and the chosen take side by side, as big as the row is tall (a click opens either large); the prompt and
 * its chips; Render, Details and the menu. The planning (shots, lines, voices, sound, look, the exact prompt, the takes) is in its
 * Details dialog (the button, Enter, a double-click). It reads only its own row, so typing in it redraws it alone; its words live
 * here while they are typed.
 */
export const Row = memo(function Row({ rowId, index }: { rowId: string; index: number }) {
  const words = useScratchSelect((data) => rowOf(data, rowId)?.words)
  const selected = useRowSelected(rowId)
  const { read, setRow, openDetails } = useScratchActions()
  // saved words go onto the row as it is when they are saved (Bit may have written since)
  const save = useCallback((patch: Partial<H3Words>) => {
    const current = rowOf(read(), rowId)
    if (current) void setRow(rowId, { words: { ...current.words, ...patch } })
  }, [read, setRow, rowId])
  if (!words) return null
  return <WordsProvider rowId={rowId} words={words} save={save}>
    <div data-scratch={R.row(rowId)} data-row={rowId} role="listitem" aria-label={`Row ${index + 1}`} aria-current={selected ? 'true' : undefined}
      onPointerDown={() => selectRow(rowId)} onFocus={() => selectRow(rowId)}
      className={cn('group/row relative border-b border-border/60', selected ? 'bg-primary/[0.06]' : 'hover:bg-muted/25')}>
      {selected ? <span aria-hidden className="pointer-events-none absolute inset-y-0 left-0 z-10 w-0.5 bg-primary" /> : null}
      <div className="flex items-stretch gap-2 py-1 pr-1.5" style={{ height: ROW_HEIGHT - 1 }} onDoubleClick={(event) => { if (!onControl(event)) openDetails(rowId) }}>
        <Gutter rowId={rowId} number={index + 1} selected={selected} />
        <div className="flex shrink-0 gap-1">
          <RowSource rowId={rowId} index={index} />
          <RowTake rowId={rowId} index={index} />
        </div>
        <RowPrompt rowId={rowId} index={index} />
        <RowActions rowId={rowId} index={index} />
      </div>
    </div>
  </WordsProvider>
})
