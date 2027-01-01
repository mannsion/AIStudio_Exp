import { ArrowLeft, Clapperboard, LoaderCircle, Plus, ScrollText, TriangleAlert } from 'lucide-react'
import { memo, useRef, useState } from 'react'
import { BitDock, BitSwitch } from '~/components/bit'
import { PluginLink } from '~/lib/plugins/host/context'
import { cn } from '~/lib/utils'
import { T } from '~/plugins/video/scratch/contracts/targets'
import type { ScratchCheckpoint, ScratchMode, ScratchSession, ScratchTake } from '~/plugins/video/scratch/contracts/types'
import { SCRATCH_HOME } from '~/plugins/video/contracts/paths'
import { canvasLabel, takeBusy } from '../../domain/view'
import { useAddRow } from '../rows/add-row'
import { revealRow } from '../rows/selection'
import { LengthChip } from '../rows/row-chips'
import { R } from '../rows/targets'
import { StitchControls } from '../string/stitch-controls'
import { ScriptDialog } from '../script/script-dialog'
import { unwrittenRows } from '../../domain/script'
import { StopAllButton } from './stop-all'
import { chosenOf, rowPlanOf, type ScratchData, useScratchActions, useScratchSelect } from '../state/scratch-context'

const ICON_BUTTON = 'grid size-7 shrink-0 place-items-center rounded-md text-muted-foreground outline-none hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50 aria-pressed:bg-accent aria-pressed:text-foreground'
const TEXT_BUTTON = 'inline-flex h-7 shrink-0 items-center gap-1 rounded-md px-2 text-small outline-none hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring/50 disabled:pointer-events-none disabled:opacity-45'

/** The session's name, edited in place: no box until it is hovered or holds the cursor (Enter or leaving saves, Escape puts it back). */
function Name() {
  const name = useScratchSelect((data) => data.session.name)
  const { change } = useScratchActions()
  const [draft, setDraft] = useState<string | null>(null)
  const cancelled = useRef(false)
  const save = () => {
    const next = (draft ?? name).trim()
    setDraft(null)
    if (cancelled.current) { cancelled.current = false; return }
    if (next && next !== name) void change({ kind: 'name', name: next })
  }
  return <input data-scratch={T.name} aria-label="Scratch name" title="The scratch's name" value={draft ?? name} spellCheck={false}
    onChange={(event) => setDraft(event.target.value)} onBlur={save}
    onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); else if (event.key === 'Escape') { cancelled.current = true; event.currentTarget.blur() } }}
    className="h-7 max-w-64 min-w-16 shrink rounded-md border border-transparent bg-transparent px-1.5 text-ui font-semibold outline-none [field-sizing:content] hover:border-border focus:border-ring" />
}

/** H3's mode and the canvas every row is made at ("Quality · 1344×768 · 16:9"); a click opens /config (mode, canvas, LoRAs, checkpoints, steps). */
function SetupChip() {
  const label = useScratchSelect((data) => data.modes.find((item) => item.id === data.session.video.mode)?.label ?? data.session.video.mode)
  const canvas = useScratchSelect((data) => canvasLabel(data.session.video))
  // a mode whose files are missing or still downloading keeps every row from rendering
  const files = useScratchSelect((data) => {
    const mode = data.modes.find((item) => item.id === data.session.video.mode)
    const states = mode ? Object.values(mode.files) : []
    return states.includes('downloading') ? 'downloading' : states.includes('missing') ? 'missing' : 'ready'
  })
  const { openConfig } = useScratchActions()
  return <button type="button" data-scratch={T.mode} data-bit-free onClick={openConfig}
    title={files === 'missing' ? 'This mode\'s files are not downloaded: open /config to download them or pick another mode' : files === 'downloading' ? 'This mode\'s files are downloading' : 'H3: mode, canvas, LoRAs, checkpoints and steps (/config)'}
    className={cn(TEXT_BUTTON, 'min-w-0 gap-1.5 bg-muted/60 hover:bg-muted', files === 'missing' && 'text-amber-700 dark:text-amber-300')}>
    <span className="font-semibold">H3</span>
    <span className="truncate text-muted-foreground">{label} · <span className="tabular-nums">{canvas}</span></span>
    {files === 'downloading' ? <LoaderCircle className="size-3 animate-spin text-sky-500" /> : files === 'missing' ? <TriangleAlert className="size-3" /> : null}
  </button>
}

type Next = { rowId: string | null; label: string; blocked: boolean }

/** The first row in order without its take, and whether it can render now (or why not). */
function nextRow(data: ScratchData): Next {
  const rows = data.session.rows
  const index = rows.findIndex((row) => !chosenOf(data, row))
  if (index < 0) return { rowId: null, label: rows.length ? 'Every row has its take: Stitch joins them' : 'There are no rows', blocked: true }
  const row = rows[index]!
  const number = index + 1
  if (data.rowTakes.get(row.id)?.some(takeBusy)) return { rowId: null, label: `Row ${number} is rendering: its first finished take becomes its take`, blocked: true }
  const plan = rowPlanOf(data, row.id)
  if (plan?.problems.length) return { rowId: row.id, label: `Row ${number} cannot render yet: ${plan.problems[0]}`, blocked: true }
  const takes = data.session.video.variations
  return { rowId: row.id, label: `Render row ${number}${takes > 1 ? ` (${takes} takes)` : ''}`, blocked: false }
}

/** The length new rows start with: a change moves every row that still ran the old one; rows with their own keep it (takes already made keep their length). */
function StringLength() {
  const seconds = useScratchSelect((data) => data.session.video.seconds)
  const { change } = useScratchActions()
  return <LengthChip scope="string" seconds={seconds} target={R.stringLength} save={(next) => change({ kind: 'length', seconds: next })} />
}

/** Render next: renders the first row in order whose take is missing; its tooltip says which row, or why there is none. */
function RenderNext() {
  // a run's progress changes the data many times a second: worked out again only when what it reads changed
  const last = useRef<{ session: ScratchSession; takes: readonly ScratchTake[]; modes: readonly ScratchMode[]; checkpoints: readonly ScratchCheckpoint[]; value: Next } | null>(null)
  const next = useScratchSelect((data) => {
    const seen = last.current
    if (seen && seen.session === data.session && seen.takes === data.takes && seen.modes === data.modes && seen.checkpoints === data.checkpoints) return seen.value
    const value = nextRow(data)
    last.current = { session: data.session, takes: data.takes, modes: data.modes, checkpoints: data.checkpoints, value }
    return value
  }, (a, b) => a.rowId === b.rowId && a.label === b.label && a.blocked === b.blocked)
  const { render } = useScratchActions()
  const go = () => {
    if (!next.rowId) return
    revealRow(next.rowId)
    void render(next.rowId)
  }
  // never `disabled`: its tooltip says why there is nothing to render
  return <button type="button" aria-disabled={next.blocked} onClick={go} title={next.label}
    className={cn(TEXT_BUTTON, next.blocked ? 'text-muted-foreground' : 'text-primary', !next.rowId && 'cursor-default opacity-60 hover:bg-transparent')}>
    <Clapperboard className="size-3.5" />Render next
  </button>
}

/** The string's script by Bit's script writer: opens it (Ask Bit, Lay out); a dot while a script is being written (rows planned and not written) or not laid out on the rows yet. */
function ScriptButton() {
  const { sessionId } = useScratchActions()
  const state = useScratchSelect((data) => data.session.script === null ? 'none' : unwrittenRows(data.session.script).length ? 'writing' : data.session.script.appliedAt === null ? 'new' : 'laid')
  const [open, setOpen] = useState(false)
  return <>
    <button type="button" onClick={() => setOpen(true)} className={TEXT_BUTTON}
      title={state === 'none' ? 'Script: ask Bit\'s script writer for the story of the whole string, one new beat per row' : state === 'writing' ? 'Script: some planned rows are not written yet (open it to see them and continue)' : state === 'new' ? 'Script: a new script is waiting to be laid out on the rows' : 'Script: the story of the whole string, row by row'}>
      <ScrollText className="size-3.5" />Script{state === 'writing' ? <span aria-label="rows not written yet" className="size-1.5 rounded-full bg-sky-500" /> : state === 'new' ? <span aria-label="not laid out yet" className="size-1.5 rounded-full bg-amber-500" /> : null}
    </button>
    {open ? <ScriptDialog sessionId={sessionId} open onOpenChange={setOpen} /> : null}
  </>
}

/**
 * The page's toolbar, one 36px line: back, the name, H3's mode and canvas (/config), the script, + Row and Render next, then the
 * stitch, Stop all (client/page/stop-all.tsx), Bit's switch and the spot he rests in between jobs (his agent panel opens from the shell's own toggle).
 */
export const Toolbar = memo(function Toolbar() {
  const addRow = useAddRow()
  const { sessionId, notify } = useScratchActions()
  return <header data-scratch={T.header} className="flex h-9 shrink-0 items-center gap-1 border-b border-border px-1">
    <PluginLink href={SCRATCH_HOME} aria-label="All scratches" title="All scratches" className={ICON_BUTTON}><ArrowLeft className="size-4" /></PluginLink>
    <Name />
    <SetupChip />
    <StringLength />
    <span aria-hidden className="mx-0.5 h-4 w-px shrink-0 bg-border" />
    <ScriptButton />
    <button type="button" data-scratch={R.addRow} onClick={() => void addRow()} title="Add a row at the end: it continues the last one" className={TEXT_BUTTON}><Plus className="size-3.5" />Row</button>
    <RenderNext />
    <span className="min-w-0 flex-1" />
    <StitchControls />
    <StopAllButton sessionId={sessionId} done={notify} />
    <BitSwitch />
    <BitDock />
  </header>
})
