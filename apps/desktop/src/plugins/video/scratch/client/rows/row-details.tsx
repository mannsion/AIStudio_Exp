import { ChevronDown, ChevronUp, Clapperboard } from 'lucide-react'
import { type KeyboardEvent, memo, useCallback, useMemo } from 'react'
import { Modal } from '~/components/ui/modal'
import { Tabs } from '~/components/ui/tabs'
import { cn } from '~/lib/utils'
import { H3_SECONDS } from '~/lib/video/h3'
import type { H3Words } from '~/lib/video/types'
import { rowOf, useRowPlan, useRowTakes, useScratchActions, useScratchSelect } from '../state/scratch-context'
import { ROW_TABS, type RowTab } from '../state/scratch-state'
import { TakesStrip } from '../takes/takes-strip'
import { LookTab } from '../words/look-tab'
import { PromptPane } from '../words/prompt-pane'
import { ScriptTab } from '../words/script-tab'
import { SoundTab } from '../words/sound-tab'
import { VoicesTab } from '../words/voices-tab'
import { WordsProvider } from '../words/words-context'
import { selectRow } from './selection'

const STEP = 'grid size-7 place-items-center rounded-md text-muted-foreground outline-none hover:bg-accent hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring disabled:pointer-events-none disabled:opacity-35'

/** The tab strip: flat text tabs, the open one underlined; ←/→ move along it. */
function RowTabs({ rowId, tab }: { rowId: string; tab: RowTab }) {
  const takes = useRowTakes(rowId).length
  const voices = useScratchSelect((data) => data.session.cast.length)
  const { setRowTab } = useScratchActions()
  const items = useMemo(() => ROW_TABS.map((item) => ({ id: item.id, label: item.label, badge: item.id === 'takes' ? takes : item.id === 'voices' ? voices : undefined })), [takes, voices])
  const change = useCallback((id: RowTab) => setRowTab(rowId, id), [setRowTab, rowId])
  return <Tabs variant="underline" ariaLabel="Row details" value={tab} onChange={change} items={items} />
}

/** The dialog's title: the row's number. */
function RowTitle({ rowId }: { rowId: string }) {
  const index = useScratchSelect((data) => data.rowIndex.get(rowId) ?? -1)
  return <>Row {index + 1}</>
}

/** The dialog's description: how the row opens. */
function RowOpens({ rowId }: { rowId: string }) {
  const index = useScratchSelect((data) => data.rowIndex.get(rowId) ?? -1)
  const carry = useScratchSelect((data) => rowOf(data, rowId)?.carryAudio ?? true)
  return <>{index <= 0 ? 'Opens the string' : `Continues row ${index}${carry ? ' with its sound' : ', with new sound'}`} · its words, voices and lines, the sound, the look and the takes; beside them, exactly what MiniMax H3 gets</>
}

/** In the header: the previous and next row, Render. */
function RowActions({ rowId }: { rowId: string }) {
  const plan = useRowPlan(rowId)
  const index = useScratchSelect((data) => data.rowIndex.get(rowId) ?? -1)
  const count = useScratchSelect((data) => data.session.rows.length)
  const variations = useScratchSelect((data) => data.session.video.variations)
  const { render, openDetails, read } = useScratchActions()
  const go = (step: number) => {
    const next = read().session.rows[index + step]
    if (!next) return
    selectRow(next.id)
    openDetails(next.id)
  }
  const problems = plan?.problems ?? []
  const what = variations > 1 ? `${variations} takes of row ${index + 1}` : `row ${index + 1}`
  return <span className="ml-auto flex shrink-0 items-center gap-2">
    <button type="button" aria-label="The row above" title="The row above" disabled={index <= 0} onClick={() => go(-1)} className={STEP}><ChevronUp className="size-4" /></button>
    <button type="button" aria-label="The row below" title="The row below" disabled={index >= count - 1} onClick={() => go(1)} className={STEP}><ChevronDown className="size-4" /></button>
    <button type="button" aria-disabled={problems.length > 0} onClick={() => void render(rowId)}
      title={problems.length ? [`Row ${index + 1} cannot render yet:`, ...problems.map((text) => `• ${text}`)].join('\n') : `Render ${what} (Ctrl+Enter)`}
      className={cn('inline-flex h-8 items-center gap-1.5 rounded-md px-3 text-small font-medium outline-none focus-visible:ring-2 focus-visible:ring-ring/50',
        problems.length ? 'bg-muted/60 text-muted-foreground hover:bg-muted' : 'bg-primary/10 text-primary hover:bg-primary/20')}>
      <Clapperboard className="size-3.5" />Render
    </button>
  </span>
}

/** The open row's Details: its words (saved as they are typed, like the strip's), the tabs on the left and the prompt on the right. */
function Body({ rowId }: { rowId: string }) {
  const words = useScratchSelect((data) => rowOf(data, rowId)?.words)
  const index = useScratchSelect((data) => data.rowIndex.get(rowId) ?? -1)
  // a new scene starts on a frame of its own, not on a replayed second of the row above
  const fresh = useScratchSelect((data) => rowOf(data, rowId)?.fresh === true)
  const seconds = useScratchSelect((data) => rowOf(data, rowId)?.seconds ?? H3_SECONDS.default)
  const tab = useScratchSelect((data) => data.state.rowTab(rowId))
  const { read, setRow } = useScratchActions()
  // saved words go onto the row as it is when they are saved (Bit may have written since)
  const save = useCallback((patch: Partial<H3Words>) => {
    const current = rowOf(read(), rowId)
    if (current) void setRow(rowId, { words: { ...current.words, ...patch } })
  }, [read, setRow, rowId])
  if (!words || index < 0) return null
  return <WordsProvider rowId={rowId} words={words} save={save}>
    <div className="grid min-h-0 flex-1 grid-cols-[minmax(0,1fr)_minmax(22rem,38%)]">
      <div className="flex min-h-0 flex-col">
        <RowTabs rowId={rowId} tab={tab} />
        <div role="tabpanel" aria-label={ROW_TABS.find((item) => item.id === tab)?.label} className="min-h-0 flex-1 overflow-y-auto">
          {tab === 'script' ? <ScriptTab rowId={rowId} seconds={seconds} />
            : tab === 'voices' ? <VoicesTab />
            : tab === 'sound' ? <SoundTab rowId={rowId} />
            : tab === 'look' ? <LookTab rowId={rowId} />
            : <div className="p-2"><TakesStrip rowId={rowId} wrap /></div>}
        </div>
      </div>
      <PromptPane rowId={rowId} later={index > 0 && !fresh} />
    </div>
  </WordsProvider>
}

/**
 * A row's Details, the large dialog its Details button, Enter, a double-click on the strip and its chips open: the planning of
 * one video (Script: shots, cuts and the lines said in each; Voices: the string's cast; Sound; Look; Takes) with the exact prompt
 * H3 gets always beside it. One dialog for the page, so it stays open while the rows scroll; the row it shows is remembered.
 * Ctrl+Enter renders the row; Esc closes.
 */
export const RowDetails = memo(function RowDetails() {
  const rowId = useScratchSelect((data) => {
    const id = data.state.details
    return id && data.rowIndex.has(id) ? id : null
  })
  const { closeDetails, render } = useScratchActions()
  // the body's frame takes the keys when the dialog opens (not its first field, nor the rows behind it)
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!rowId || event.key !== 'Enter' || !(event.ctrlKey || event.metaKey)) return
    event.preventDefault()
    void render(rowId)
  }
  return <Modal open={rowId !== null} onOpenChange={(open) => { if (!open) closeDetails() }} width="full" height="64rem" bodyClassName="flex flex-col overflow-hidden p-0"
    title={rowId ? <RowTitle rowId={rowId} /> : ''} actions={rowId ? <RowActions rowId={rowId} /> : undefined} description={rowId ? <RowOpens rowId={rowId} /> : undefined}>
    {rowId ? <div tabIndex={-1} data-autofocus onKeyDown={onKeyDown} className="flex min-h-0 flex-1 flex-col outline-none"><Body key={rowId} rowId={rowId} /></div> : null}
  </Modal>
})
