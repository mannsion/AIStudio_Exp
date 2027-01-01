import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import { ArrowDown, ArrowUp, Clapperboard, CopyPlus, Download, Ellipsis, Maximize2, Minus, NotebookPen, Plus, Trash2 } from 'lucide-react'
import { memo, useRef } from 'react'
import { usePolicies } from '~/lib/policies/context'
import { plural } from '~/lib/format'
import { cn } from '~/lib/utils'
import type { H3Words } from '~/lib/video/types'
import { takeName } from '../../domain/view'
import { scratchTakeSrc } from '../api'
import { rowOf, useChosenTake, useRowPlan, useScratchActions, useScratchSelect } from '../state/scratch-context'
import { useOpenTakeViewer } from '../takes/take-viewer'
import { useAddRow } from './add-row'
import { useDeleteRow } from './delete-row'
import { useHeld } from './row-chips'
import { R } from './targets'

const ITEM = 'flex h-7 cursor-default items-center gap-2 rounded-sm px-2 text-small outline-none select-none data-highlighted:bg-accent data-disabled:pointer-events-none data-disabled:opacity-45'
const KEY = 'ml-auto pl-4 text-[10px] text-muted-foreground'
const STEP = 'grid h-6 w-6 shrink-0 place-items-center rounded-md outline-none hover:bg-muted hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring disabled:pointer-events-none disabled:opacity-35'

/** A row's words with new ids for its shots and lines (a copy is its own row). */
function copyWords(words: H3Words): H3Words {
  return {
    ...structuredClone(words),
    shots: words.shots.map((shot) => ({ ...shot, id: crypto.randomUUID() })),
    lines: words.lines.map((line) => ({ ...line, id: crypto.randomUUID() })),
  }
}

/** How many takes one Render queues (the session's own count, /config's "takes per render"): − and + under Render. */
function TakesStepper() {
  const variations = useScratchSelect((data) => data.session.video.variations)
  const max = usePolicies().video.scratch.variationsMax
  const { setVideo } = useScratchActions()
  const [shown, hold] = useHeld(variations)
  const set = (count: number) => {
    const next = Math.min(max, Math.max(1, count))
    if (next === shown) return
    const release = hold(next)
    void setVideo({ variations: next }).then((done) => { if (!done) release() })
  }
  return <div role="group" aria-label="Takes per render" title={`Each Render queues ${plural(shown, 'take')}, each its own seed (for every row of this scratch)`}
    className="flex h-6 items-center rounded-md bg-muted/50 text-[11px] text-muted-foreground">
    <button type="button" aria-label="One take fewer per render" disabled={shown <= 1} onClick={() => set(shown - 1)} className={STEP}><Minus className="size-3" /></button>
    <span className="min-w-0 flex-1 truncate text-center tabular-nums"><span className="font-semibold text-foreground">{shown}</span> {shown === 1 ? 'take' : 'takes'}</span>
    <button type="button" aria-label="One take more per render" disabled={shown >= max} onClick={() => set(shown + 1)} className={STEP}><Plus className="size-3" /></button>
  </div>
}

/** The row's menu: its video (open it large, download it), its Details, move up or down the string, a copy of its words below it, delete. */
function RowMenu({ rowId, index }: { rowId: string; index: number }) {
  const count = useScratchSelect((data) => data.session.rows.length)
  const chosen = useChosenTake(rowId)
  const { sessionId, moveRow, openDetails, read } = useScratchActions()
  const openTake = useOpenTakeViewer()
  const addRow = useAddRow()
  const deleteRow = useDeleteRow()
  // the viewer takes the keys: the menu does not give the focus back to its button
  const viewing = useRef(false)
  const duplicate = () => {
    const row = rowOf(read(), rowId)
    if (row) void addRow(rowId, copyWords(row.words))
  }
  return <DropdownMenu.Root>
    <DropdownMenu.Trigger asChild>
      <button type="button" aria-label={`Row ${index + 1} menu`} title="Row menu" className="grid size-7 shrink-0 place-items-center rounded-md text-muted-foreground outline-none hover:bg-accent hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring data-[state=open]:bg-accent">
        <Ellipsis className="size-4" />
      </button>
    </DropdownMenu.Trigger>
    <DropdownMenu.Portal>
      <DropdownMenu.Content align="end" sideOffset={2} collisionPadding={8} className="z-50 min-w-52 rounded-md border border-border bg-popover p-1 text-popover-foreground shadow-lg"
        onCloseAutoFocus={(event) => { if (viewing.current) { viewing.current = false; event.preventDefault() } }}>
        <DropdownMenu.Item className={ITEM} disabled={!chosen} onSelect={() => { if (!chosen) return; viewing.current = true; openTake({ kind: 'take', sessionId, takeId: chosen.id }) }}>
          <Maximize2 className="size-3.5" />Open video{chosen ? <span className={KEY}>{takeName(chosen)}</span> : null}
        </DropdownMenu.Item>
        <DropdownMenu.Item className={ITEM} disabled={!chosen} asChild>
          <a href={chosen ? scratchTakeSrc(sessionId, chosen.id, 'clip', { download: true }) : undefined} download><Download className="size-3.5" />Download video</a>
        </DropdownMenu.Item>
        <DropdownMenu.Separator className="my-1 h-px bg-border" />
        <DropdownMenu.Item className={ITEM} onSelect={() => { viewing.current = true; openDetails(rowId) }}>
          <NotebookPen className="size-3.5" />Details<span className={KEY}>Enter</span>
        </DropdownMenu.Item>
        <DropdownMenu.Item className={ITEM} disabled={index === 0} onSelect={() => void moveRow(rowId, index - 1)}><ArrowUp className="size-3.5" />Move up</DropdownMenu.Item>
        <DropdownMenu.Item className={ITEM} disabled={index >= count - 1} onSelect={() => void moveRow(rowId, index + 1)}><ArrowDown className="size-3.5" />Move down</DropdownMenu.Item>
        <DropdownMenu.Item className={ITEM} onSelect={duplicate}><CopyPlus className="size-3.5" />Duplicate row's words</DropdownMenu.Item>
        <DropdownMenu.Separator className="my-1 h-px bg-border" />
        <DropdownMenu.Item className={cn(ITEM, 'text-destructive data-highlighted:bg-destructive/10')} onSelect={() => void deleteRow(rowId)}>
          <Trash2 className="size-3.5" />Delete row<span className={KEY}>Del</span>
        </DropdownMenu.Item>
      </DropdownMenu.Content>
    </DropdownMenu.Portal>
  </DropdownMenu.Root>
}

/**
 * The row's actions, at its right end: Render (a clapperboard and its name, never a ▶: ▶ plays video; Ctrl+Enter; what keeps the
 * row from rendering in its tooltip) with the row's menu beside it; under it Details (the row's planning and the exact prompt, in
 * a large dialog; Enter) and how many takes a Render queues (− 2 takes +).
 */
export const RowActions = memo(function RowActions({ rowId, index }: { rowId: string; index: number }) {
  const plan = useRowPlan(rowId)
  const variations = useScratchSelect((data) => data.session.video.variations)
  const { render, openDetails } = useScratchActions()
  const lines = useScratchSelect((data) => rowOf(data, rowId)?.words.lines.length ?? 0)
  const problems = plan?.problems ?? []
  const what = variations > 1 ? `${variations} takes of row ${index + 1}` : `row ${index + 1}`
  return <div className="flex w-[116px] shrink-0 flex-col gap-1">
    <div className="flex items-center gap-0.5">
      <button type="button" data-scratch={R.render(rowId)} aria-label={`Render ${what}`} aria-disabled={problems.length > 0} onClick={() => void render(rowId)}
        title={problems.length ? [`Row ${index + 1} cannot render yet:`, ...problems.map((text) => `• ${text}`)].join('\n') : `Render ${what} (Ctrl+Enter)`}
        className={cn('inline-flex h-7 min-w-0 flex-1 items-center justify-center gap-1.5 rounded-md px-2 text-small font-medium outline-none focus-visible:ring-2 focus-visible:ring-ring/50',
          problems.length ? 'bg-muted/60 text-muted-foreground hover:bg-muted' : 'bg-primary/10 text-primary hover:bg-primary/20')}>
        <Clapperboard className="size-3.5 shrink-0" />Render
      </button>
      <RowMenu rowId={rowId} index={index} />
    </div>
    <button type="button" data-scratch={R.details(rowId)} data-bit-free onClick={() => openDetails(rowId)} title={`Row ${index + 1}'s script, voices and lines, sound, look and takes, with the exact prompt H3 gets (Enter)`}
      className="inline-flex h-6 items-center justify-center gap-1.5 rounded-md bg-muted/50 px-2 text-small text-muted-foreground outline-none hover:bg-muted hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring">
      <NotebookPen className="size-3.5" />Details{lines ? <span className="text-[10px] tabular-nums">· {plural(lines, 'line')}</span> : null}
    </button>
    <TakesStepper />
  </div>
})
