import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import { Activity, ChevronLeft, ChevronRight, CircleAlert, Clock, Ellipsis, GitCompare, ImagePlus, ListPlus, Maximize2, Play, Plus, RefreshCw, Settings2, Square, Star, Trash2, X } from 'lucide-react'
import { Fragment, memo, useCallback, useMemo, useRef, useState } from 'react'
import { Badge, StatusBadge, type BadgeTone } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Modal } from '~/components/ui/modal'
import { Progress } from '~/components/ui/progress'
import { useDraftText } from '~/lib/hooks/use-draft'
import { Tooltip, TooltipContent, TooltipTrigger } from '~/components/ui/tooltip'
import { useHotkeys } from '~/lib/hooks/use-hotkeys'
import { plural } from '~/lib/format'
import { usePluginRemembered } from '~/lib/plugins/host/context'
import { cn } from '~/lib/utils'
import type { MergeCandidate, MergeExperiment, MergeRender, MergeSource, MergeTestColumn, MergeTestPrompt, MergeTestSetup } from '../../contracts/merge'
import { CompareViewer, type CompareDirection } from './compare-viewer'
import { newPromptId, PromptEditor, randomSeed } from './prompt-editor'
import { SourceBadge } from './theme'

const CANDIDATE_TONES: Record<string, BadgeTone> = { queued: 'muted', merging: 'accent', ready: 'good', failed: 'bad', cancelled: 'muted' }
const SCORES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
type BoardSize = 'S' | 'M' | 'L'
/** Column width (at least `min`, at most `max`: a picture never grows past its size) and the thumbnail edge fetched for each size of the board. */
const SIZES: Record<BoardSize, { min: string; max: string; thumb: number; rem: number }> = {
  S: { min: '8rem', max: '13rem', thumb: 320, rem: 8 }, M: { min: '12rem', max: '20rem', thumb: 640, rem: 12 }, L: { min: '18rem', max: '32rem', thumb: 1280, rem: 18 },
}
const MENU = 'z-50 min-w-48 rounded-md border border-border bg-popover p-1 text-popover-foreground shadow-lg'
const HOVER_BUTTON = 'flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium text-white/90 tabular-nums outline-none hover:bg-white/20 focus-visible:ring-1 focus-visible:ring-white'
const ITEM = 'flex cursor-default items-center gap-2 rounded px-2 py-1.5 text-ui outline-none select-none data-disabled:opacity-50 data-highlighted:bg-accent'
const HEADER_ROW = '1.25rem'
/** How many prompt rows each size fits on screen: the pictures grow until that many rows fit the board's height. */
const ROWS: Record<BoardSize, number> = { S: 3, M: 2, L: 1 }
/** The board's height that is not picture rows: the group strip, the column headers and the Add a prompt row (px). */
const BOARD_CHROME = 158
/** The prompt column's narrowest; it takes whatever width the pictures leave, up to `PROMPT_MAX`. */
const PROMPT_MIN = 'clamp(9rem, 22cqw, 16rem)'
const PROMPT_MAX = '40rem'

export const colKey = (column: MergeTestColumn) => `${column.kind}:${column.id}`
/** Where a render of a column for a prompt is found: the column, the seed and the words. */
export const cellKey = (key: string, prompt: { seed: number; prompt: string }) => `${key}|${prompt.seed}|${prompt.prompt}`
export const isLive = (render: MergeRender | null) => render?.status === 'queued' || render?.status === 'running'

/** The newest render of each (column, seed, prompt). */
export function newestRenders(renders: readonly MergeRender[]): Map<string, MergeRender> {
  const found = new Map<string, MergeRender>()
  for (const render of renders) {
    const key = `${colKey(render.column)}|${render.seed}|${render.prompt}`
    const kept = found.get(key)
    if (!kept || render.createdAt >= kept.createdAt) found.set(key, render)
  }
  return found
}

/** A column of the board, with what it needs to be titled and to be rendered. */
export type BoardColumn = { key: string; column: MergeTestColumn; title: string; group: 'source' | 'candidate'; sourceId: string | null; source: MergeSource | null; candidate: MergeCandidate | null; usable: boolean }

/** The columns of an experiment's board, source baselines first and then candidates (each group in the order the columns were added). */
export function boardColumns(experiment: Pick<MergeExperiment, 'candidates' | 'sources'>, columns: readonly MergeTestColumn[]): BoardColumn[] {
  const made = columns.map((column): BoardColumn => {
    if (column.kind === 'candidate') {
      const candidate = experiment.candidates.find((item) => item.id === column.id) ?? null
      return { key: colKey(column), column, title: candidate?.name ?? 'Removed candidate', group: 'candidate', sourceId: null, source: null, candidate, usable: candidate !== null && candidate.status !== 'failed' && candidate.status !== 'cancelled' }
    }
    const source = experiment.sources.find((item) => item.id === column.id) ?? null
    return { key: colKey(column), column, title: source ? source.name : 'Removed source', group: 'source', sourceId: source?.id ?? column.id, source, candidate: null, usable: source !== null }
  })
  return [...made.filter((col) => col.group === 'source'), ...made.filter((col) => col.group === 'candidate')]
}

/** The mean user score of the complete, rated renders in a list, with how many there were. */
export function meanScore(renders: readonly (MergeRender | null | undefined)[]): { mean: number; count: number } | null {
  const scored = renders.filter((render): render is MergeRender => render?.status === 'complete' && render.score !== null)
  return scored.length ? { mean: scored.reduce((sum, render) => sum + (render.score ?? 0), 0) / scored.length, count: scored.length } : null
}

/** Ten numbers to rate a render with; the chosen one is filled. */
export function RatingRow({ value, onRate, className }: { value: number | null; onRate: (score: number) => void; className?: string }) {
  return <div role="radiogroup" aria-label="Rate this render, 1 to 10" className={cn('flex gap-0.5', className)}>
    {SCORES.map((score) => <button key={score} type="button" role="radio" aria-checked={value === score} onClick={() => onRate(score)}
      className={cn('grid size-6 place-items-center rounded text-[11px] tabular-nums outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring/50',
        value === score ? 'bg-primary text-primary-foreground' : 'bg-muted text-muted-foreground hover:bg-accent hover:text-foreground')}>{score}</button>)}
  </div>
}

type Target = { key: string; title: string; sourceId: string | null }

/** One cell of the board: the picture with its actions, or what is happening to it, or a button to make it. */
const Cell = memo(function Cell({ render, ratio, usable, label, colKey: column, promptId, src, onRender, onRerender, onCancel, onOpen, onRate, onDelete, onActivations, onCompareWith, targetsFor, onFocusRender }: {
  render: MergeRender | null; ratio: number; usable: boolean; label: string; colKey: string; promptId: string; src: string | null
  onRender: (colKey: string, promptId: string) => void
  onRerender: (render: MergeRender) => void
  onCancel: (id: string) => void
  onOpen: (id: string) => void
  onRate: ((id: string, score: number | null) => void) | null
  onDelete: ((id: string) => void) | null
  onActivations: ((id: string, colKey: string) => void) | null
  onCompareWith: (promptId: string, colKey: string, other: string) => void
  targetsFor: (promptId: string, colKey: string) => Target[]
  onFocusRender: (id: string | null) => void
}) {
  const box = 'relative w-full overflow-hidden rounded-md bg-muted/40 shadow-[0_3px_10px_rgb(0_0_0/0.22)] ring-1 ring-black/10 dark:shadow-[0_4px_14px_rgb(0_0_0/0.65)] dark:ring-white/10'
  const style = { aspectRatio: String(ratio) }
  if (!render) return <div className={cn(box, 'border border-dashed border-border shadow-none ring-0 dark:shadow-none')} style={style}>
    <button type="button" disabled={!usable} onClick={() => onRender(column, promptId)} aria-label={`Render ${label}`}
      className="absolute inset-0 flex flex-col items-center justify-center gap-1 text-small text-muted-foreground outline-none transition-colors hover:bg-accent/50 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50 disabled:opacity-40">
      <Play className="size-4" />{usable ? 'Draw' : 'Type a prompt first'}
    </button>
  </div>
  if (render.status === 'complete' && src) return <div className={cn(box, 'group')} style={style} data-merge={`render:${render.id}`}
    onFocusCapture={() => onFocusRender(render.id)} onBlurCapture={(event) => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) onFocusRender(null) }}>
    <button type="button" onClick={() => onOpen(render.id)} aria-label={`Open ${label}`} title={render.note ?? undefined} className="absolute inset-0 outline-none focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:ring-inset">
      <img src={src} alt={label} loading="lazy" draggable={false} className="size-full object-cover" />
    </button>
    {render.score !== null ? <span className="pointer-events-none absolute top-1 left-1 flex items-center gap-0.5 rounded bg-black/65 px-1.5 py-0.5 text-[10px] font-medium text-white tabular-nums group-focus-within:opacity-0 group-hover:opacity-0">
      <Star className="size-2.5 fill-amber-400 text-amber-400" />{render.score}
    </span> : null}
    <div className="absolute inset-x-0 bottom-0 flex items-center justify-between gap-1 bg-gradient-to-t from-black/75 to-transparent px-1.5 pt-5 pb-1 opacity-0 transition-opacity duration-150 group-focus-within:opacity-100 group-hover:opacity-100">
      <span className="flex items-center gap-0.5">
        {onRate ? <DropdownMenu.Root>
          <DropdownMenu.Trigger asChild>
            <button type="button" aria-label={`Rate ${label}`} title="Rate it 1 to 10 (keys 1–9, 0 for 10)" className={HOVER_BUTTON}>
              <Star className={cn('size-3', render.score !== null ? 'fill-amber-400 text-amber-400' : 'text-white/80')} />{render.score ?? 'Rate'}
            </button>
          </DropdownMenu.Trigger>
          <DropdownMenu.Portal>
            <DropdownMenu.Content align="start" sideOffset={4} className={MENU}>
              <DropdownMenu.Label className="px-2 py-1 text-[10px] font-medium tracking-wide text-muted-foreground uppercase">Your score</DropdownMenu.Label>
              <div role="group" aria-label="Rate" className="grid grid-cols-5 gap-1 px-1 pb-1">
                {SCORES.map((score) => <DropdownMenu.Item key={score} onSelect={() => onRate(render.id, score)}
                  className={cn('grid h-7 cursor-default place-items-center rounded text-small tabular-nums outline-none data-highlighted:bg-accent', render.score === score && 'bg-primary text-primary-foreground data-highlighted:bg-primary/90')}>{score}</DropdownMenu.Item>)}
              </div>
              {render.score !== null ? <DropdownMenu.Item className={ITEM} onSelect={() => onRate(render.id, null)}><X className="size-3.5" />Clear the score</DropdownMenu.Item> : null}
            </DropdownMenu.Content>
          </DropdownMenu.Portal>
        </DropdownMenu.Root> : null}
        <DropdownMenu.Root>
          <DropdownMenu.Trigger asChild>
            <button type="button" aria-label={`Compare ${label} with another column`} title="Side by side with the same prompt in another column" className={HOVER_BUTTON}><GitCompare className="size-3" />Compare</button>
          </DropdownMenu.Trigger>
          <DropdownMenu.Portal>
            <DropdownMenu.Content align="start" sideOffset={4} className={cn(MENU, 'max-h-72 overflow-y-auto')}>
              <DropdownMenu.Label className="px-2 py-1 text-[10px] font-medium tracking-wide text-muted-foreground uppercase">Compare with</DropdownMenu.Label>
              <CompareTargets targets={targetsFor(promptId, column)} onPick={(other) => onCompareWith(promptId, column, other)} />
            </DropdownMenu.Content>
          </DropdownMenu.Portal>
        </DropdownMenu.Root>
      </span>
      <span className="flex items-center">
        <button type="button" onClick={() => onOpen(render.id)} aria-label={`Open ${label} large`} title="Open" className="rounded p-1 text-white/90 outline-none hover:bg-white/20 focus-visible:ring-1 focus-visible:ring-white"><Maximize2 className="size-3" /></button>
        <DropdownMenu.Root>
          <DropdownMenu.Trigger asChild>
            <button type="button" aria-label={`More for ${label}`} title="More" className="rounded p-1 text-white/90 outline-none hover:bg-white/20 focus-visible:ring-1 focus-visible:ring-white"><Ellipsis className="size-3.5" /></button>
          </DropdownMenu.Trigger>
          <DropdownMenu.Portal>
            <DropdownMenu.Content align="end" sideOffset={4} className={MENU}>
              <DropdownMenu.Item className={ITEM} onSelect={() => onOpen(render.id)}><Maximize2 className="size-3.5" />Open</DropdownMenu.Item>
              {onActivations ? <DropdownMenu.Item className={ITEM} onSelect={() => onActivations(render.id, column)}><Activity className="size-3.5" />Activations<kbd className="ml-auto text-[10px] text-muted-foreground">T</kbd></DropdownMenu.Item> : null}
              <DropdownMenu.Item className={ITEM} onSelect={() => onRerender(render)}><RefreshCw className="size-3.5" />Render again</DropdownMenu.Item>
              {onDelete ? <>
                <DropdownMenu.Separator className="my-1 h-px bg-border" />
                <DropdownMenu.Item className={cn(ITEM, 'text-destructive')} onSelect={() => onDelete(render.id)}><Trash2 className="size-3.5" />Delete this render</DropdownMenu.Item>
              </> : null}
            </DropdownMenu.Content>
          </DropdownMenu.Portal>
        </DropdownMenu.Root>
      </span>
    </div>
  </div>
  if (isLive(render)) {
    const progress = render.progress && render.progress.max > 0 ? render.progress.value / render.progress.max : null
    return <div className={cn(box, 'flex flex-col items-center justify-center gap-2 px-3')} style={style} role="status" aria-label={`${label}: ${render.status}`} data-merge={`render:${render.id}`}>
      <span className="flex items-center gap-1.5 text-small text-muted-foreground">
        {render.status === 'queued' ? <Clock className="size-3.5" /> : <RefreshCw className="size-3.5 animate-spin" />}
        {render.status === 'queued' ? 'Queued' : render.progress?.stage || 'Rendering'}
      </span>
      {render.status === 'running' ? <Progress fraction={progress} size="sm" label={`Rendering ${label}`} className="max-w-32" /> : null}
      <button type="button" onClick={() => onCancel(render.id)} className="flex items-center gap-1 rounded text-[11px] text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50"><Square className="size-2.5" />Stop</button>
    </div>
  }
  const failed = render.status === 'failed'
  return <div className={cn(box, 'flex flex-col items-center justify-center gap-1.5 px-3 text-center')} style={style} data-merge={`render:${render.id}`}>
    <span className={cn('flex items-center gap-1 text-small', failed && 'text-destructive')}><CircleAlert className="size-3.5" />{failed ? 'Failed' : 'Stopped'}</span>
    {render.error ? <span className="line-clamp-3 text-[11px] leading-snug text-muted-foreground" title={render.error}>{render.error}</span> : null}
    <Button type="button" variant="outline" size="xs" disabled={!usable} onClick={() => onRerender(render)}><RefreshCw className="size-3" />Try again</Button>
  </div>
})

/**
 * A prompt typed right in the board's left column: a card with a header (its number, its seed, × to remove it) over a text
 * area that runs edge to edge, sunk into the board; saved after a pause or when you leave it.
 */
function PromptCell({ prompt, index, onText, onRemove }: {
  prompt: MergeTestPrompt; index: number; onText: (id: string, text: string) => void; onRemove: ((id: string) => void) | null
}) {
  const draft = useDraftText(prompt.prompt, (text) => onText(prompt.id, text), { delayMs: 600 })
  return <div className="flex min-h-0 min-w-0 flex-1 flex-col">
    <div className="relative z-[1] flex h-8 shrink-0 items-center gap-2 border-b border-border bg-card pr-1 pl-3 shadow-[0_1px_3px_rgb(0_0_0/0.12)] dark:shadow-[0_2px_6px_rgb(0_0_0/0.5)]">
      <span className="shrink-0 text-small font-medium whitespace-nowrap">Prompt {index + 1}</span>
      <span className="min-w-0 truncate rounded bg-muted px-1.5 py-px font-mono text-[10px] whitespace-nowrap text-muted-foreground tabular-nums" title={`Seed ${prompt.seed}: every column draws this prompt with it`}>seed {prompt.seed}</span>
      {onRemove ? <button type="button" onClick={() => onRemove(prompt.id)} aria-label={`Remove prompt ${index + 1}`} title="Remove this prompt"
        className="ml-auto grid size-6 place-items-center rounded text-muted-foreground outline-none hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50"><X className="size-3.5" /></button> : null}
    </div>
    <textarea value={draft.value} onChange={(event) => draft.onChange(event.target.value)} onFocus={draft.onFocus} onBlur={draft.onBlur} aria-label={`Prompt ${index + 1}`}
      placeholder="Describe a picture: a woman reading in a sunny café, film photo" spellCheck={false}
      className="block min-h-24 w-full flex-1 resize-none bg-[color-mix(in_oklab,var(--muted)_70%,var(--background))] px-3 py-2.5 text-small leading-relaxed text-foreground shadow-[inset_0_2px_8px_rgb(0_0_0/0.18)] outline-none transition-[background-color,box-shadow] duration-150 placeholder:text-muted-foreground/60 focus:bg-[color-mix(in_oklab,var(--muted)_35%,var(--background))] focus:shadow-[inset_0_2px_8px_rgb(0_0_0/0.18),inset_3px_0_0_var(--primary)] dark:shadow-[inset_0_2px_12px_rgb(0_0_0/0.65)] dark:focus:shadow-[inset_0_2px_12px_rgb(0_0_0/0.65),inset_3px_0_0_var(--primary)]" />
  </div>
}

function CompareTargets({ targets, onPick }: { targets: Target[]; onPick: (key: string) => void }) {
  if (!targets.length) return <DropdownMenu.Item disabled className={ITEM}>No other column has this picture yet</DropdownMenu.Item>
  return <>{targets.map((target) => <DropdownMenu.Item key={target.key} className={ITEM} onSelect={() => onPick(target.key)}>
    {target.sourceId ? <SourceBadge id={target.sourceId} size="xs" /> : null}<span className="truncate">{target.title}</span>
  </DropdownMenu.Item>)}</>
}

/** One render large: the picture, its prompt and seed, what it ran with, and the rating. */
function RenderLightbox({ render, title, sourceId, src, onClose, onRate, onActivations }: {
  render: MergeRender; title: string; sourceId: string | null; src: string; onClose: () => void
  onRate: ((id: string, score: number | null) => void) | null; onActivations: (() => void) | null
}) {
  const parameters = render.parameters ? (['steps', 'cfg', 'sampler', 'scheduler', 'width', 'height'] as const).filter((key) => render.parameters?.[key] != null) : []
  return <Modal open onOpenChange={(open) => { if (!open) onClose() }} title={<span className="flex items-center gap-2">{sourceId ? <SourceBadge id={sourceId} size="sm" /> : null}{title}</span>} width="xl" description={`Seed ${render.seed}`}
    actions={onActivations ? <Button type="button" variant="outline" size="xs" onClick={onActivations}><Activity className="size-3" />Activations</Button> : undefined}>
    <div className="space-y-3 p-4">
      <img src={src} alt={title} className="mx-auto max-h-[68vh] max-w-full rounded-md object-contain" />
      <p className="text-small text-muted-foreground">{render.prompt}</p>
      <div className="flex flex-wrap items-center gap-2">
        {parameters.map((key) => <Badge key={key}>{key} {String(render.parameters?.[key])}</Badge>)}
        {onRate ? <span className="ml-auto flex items-center gap-2 text-small text-muted-foreground">Your score
          <RatingRow value={render.score} onRate={(score) => onRate(render.id, score === render.score ? null : score)} />
        </span> : null}
      </div>
    </div>
  </Modal>
}

export type TestBoardProps = {
  experiment: MergeExperiment
  renders: MergeRender[]
  /** A render's picture; `thumb` is the edge in pixels of the thumbnail wanted. */
  imageUrl: (renderId: string, thumb?: number) => string
  onRender: (columns: MergeTestColumn[], prompts: MergeTestPrompt[]) => void
  onCancel: (renderId: string) => void
  onColumnsChange: (columns: MergeTestColumn[]) => void
  onPromptsChange: (prompts: MergeTestPrompt[], setup: MergeTestSetup) => void
  /** Draw a finished render again (the old one is replaced). */
  onRerender?: (render: MergeRender) => void
  /** Called instead of the board's own large view when given. */
  onOpen?: (renderId: string) => void
  /** Rate a render 1 to 10 (null clears it). */
  onRate?: (renderId: string, score: number | null) => void
  onDelete?: (renderId: string) => void
  /** Opens the activations of a render (menu and the T key). */
  onActivations?: (render: MergeRender, column: MergeTestColumn) => void
  maxPrompts?: number
}

/**
 * The test board: a row per prompt, the source models drawn as themselves (baselines) and then the candidates as columns, each
 * cell the picture that column drew for that prompt with the same seed. Headers and the prompt column stay in view while it
 * scrolls; each column header carries its average score. A cell opens large, compares with any other column, is rated 1 to 10
 * (also with the number keys while it has focus), drawn again or traced. Keys: R renders what is missing, C compares the two
 * ticked columns, T opens the activations of the focused render.
 */
export function TestBoard({ experiment, renders, imageUrl, onRender, onRerender, onCancel, onOpen, onRate, onDelete, onActivations, onColumnsChange, onPromptsChange, maxPrompts = 24 }: TestBoardProps) {
  const { prompts, setup, columns } = experiment.tests
  const [editing, setEditing] = useState(false)
  const [pair, setPair] = useState<string[]>([])
  const [comparing, setComparing] = useState<string | null>(null)
  const [viewing, setViewing] = useState<string | null>(null)
  const [focused, setFocused] = useState<string | null>(null)
  const [sizeText, setSize] = usePluginRemembered('merge.test.size', 'M')
  const size: BoardSize = sizeText === 'S' || sizeText === 'L' ? sizeText : 'M'

  const cols = useMemo(() => boardColumns(experiment, columns), [experiment, columns])
  const cells = useMemo(() => newestRenders(renders), [renders])
  const filled = useMemo(() => prompts.filter((prompt) => prompt.prompt.trim()), [prompts])
  const cellOf = (col: BoardColumn, prompt: MergeTestPrompt) => cells.get(cellKey(col.key, prompt)) ?? null

  // everything the stable callbacks below read, refreshed every render
  const latest = useRef({ cols, cells, prompts, props: { onRender, onRerender, onActivations, onRate, onColumnsChange } })
  latest.current = { cols, cells, prompts, props: { onRender, onRerender, onActivations, onRate, onColumnsChange } }

  const ratio = useMemo(() => {
    if (setup.width && setup.height) return setup.width / setup.height
    for (const render of renders) {
      const width = render.parameters?.width
      const height = render.parameters?.height
      if (typeof width === 'number' && typeof height === 'number' && height > 0) return width / height
    }
    return 1
  }, [setup.width, setup.height, renders])
  const running = renders.filter(isLive).length
  const missingCount = cols.reduce((sum, col) => sum + (col.usable ? filled.filter((prompt) => !cellOf(col, prompt)).length : 0), 0)

  const renderMissing = () => {
    const usable = cols.filter((col) => col.usable)
    if (usable.length && filled.length && missingCount) onRender(usable.map((col) => col.column), filled)
  }
  const renderOne = useCallback((key: string, promptId: string) => {
    const { cols: all, prompts: list, props } = latest.current
    const col = all.find((item) => item.key === key)
    const prompt = list.find((item) => item.id === promptId)
    if (col && prompt) props.onRender([col.column], [prompt])
  }, [])
  const rerender = useCallback((render: MergeRender) => { const { props } = latest.current; if (props.onRerender) props.onRerender(render); else props.onRender([render.column], latest.current.prompts.filter((prompt) => prompt.prompt === render.prompt && prompt.seed === render.seed)) }, [])
  const openRender = useCallback((id: string) => { if (onOpenRef.current) onOpenRef.current(id); else setViewing(id) }, [])
  const onOpenRef = useRef(onOpen)
  onOpenRef.current = onOpen
  const activate = useCallback((id: string, key: string) => {
    const { cells: all, cols: list, props } = latest.current
    const col = list.find((item) => item.key === key)
    const render = [...all.values()].find((item) => item.id === id)
    if (col && render) props.onActivations?.(render, col.column)
  }, [])
  const rate = useCallback((id: string, score: number | null) => latest.current.props.onRate?.(id, score), [])
  const targetsFor = useCallback((promptId: string, key: string): Target[] => {
    const { cols: list, cells: all, prompts: texts } = latest.current
    const prompt = texts.find((item) => item.id === promptId)
    if (!prompt) return []
    return list.filter((col) => col.key !== key && all.get(cellKey(col.key, prompt))?.status === 'complete').map((col) => ({ key: col.key, title: col.title, sourceId: col.sourceId }))
  }, [])
  const compareWith = useCallback((promptId: string, key: string, other: string) => { setPair([key, other]); setComparing(promptId) }, [])

  const removeColumn = (col: BoardColumn) => { setPair((current) => current.filter((key) => key !== col.key)); onColumnsChange(columns.filter((column) => colKey(column) !== col.key)) }
  const addable = {
    candidates: experiment.candidates.filter((candidate) => !columns.some((column) => column.kind === 'candidate' && column.id === candidate.id)),
    sources: experiment.sources.filter((source) => source.feeds === 'model' && !columns.some((column) => column.kind === 'source' && column.id === source.id)),
  }

  const pairCols = pair.map((key) => cols.find((col) => col.key === key)).filter((col): col is BoardColumn => Boolean(col))
  const comparePrompt = prompts.find((prompt) => prompt.id === comparing) ?? null
  const compareIndex = comparePrompt ? prompts.indexOf(comparePrompt) : -1
  const compareSides = comparePrompt && pairCols.length === 2 ? pairCols.map((col) => ({ col, render: cellOf(col, comparePrompt) })) : null
  const compareReady = compareSides?.every((side) => side.render?.status === 'complete') ?? false
  const step = (by: number) => { const next = prompts[compareIndex + by]; if (next) setComparing(next.id) }
  const navigate = (direction: CompareDirection) => { if (direction === 'left') step(-1); else if (direction === 'right') step(1) }
  const openCompare = () => {
    if (pairCols.length !== 2) return
    const focusedRender = focused ? renders.find((item) => item.id === focused) : null
    const fromFocus = focusedRender ? prompts.find((item) => item.prompt === focusedRender.prompt && item.seed === focusedRender.seed) : null
    const first = fromFocus ?? filled[0]
    if (first) setComparing(first.id)
  }

  const editPrompt = (id: string, text: string) => onPromptsChange(prompts.map((prompt) => (prompt.id === id ? { ...prompt, prompt: text } : prompt)), setup)
  const removePrompt = (id: string) => onPromptsChange(prompts.filter((prompt) => prompt.id !== id), setup)
  const addPrompt = () => onPromptsChange([...prompts, { id: newPromptId(), prompt: '', negative: '', seed: randomSeed() }], setup)

  const averages = new Map(cols.map((col) => [col.key, meanScore(filled.map((prompt) => cellOf(col, prompt)))]))
  const best = Math.max(...[...averages.values()].map((item) => item?.mean ?? -Infinity))

  const viewed = viewing ? renders.find((item) => item.id === viewing) ?? null : null
  const viewedCol = viewed ? cols.find((col) => col.key === colKey(viewed.column)) ?? null : null

  const rateFocused = (score: number | null) => { if (focused && onRate) onRate(focused, score) }
  const digits = Object.fromEntries([...SCORES.slice(0, 9).map((n) => [String(n), () => rateFocused(n)]), ['0', () => rateFocused(10)], ['Backspace', () => rateFocused(null)]])
  const idle = comparing === null && viewing === null
  useHotkeys({
    r: renderMissing,
    c: openCompare,
    t: () => { const render = focused ? renders.find((item) => item.id === focused) : null; if (render && onActivations) onActivations(render, render.column) },
    ...digits,
  }, { enabled: idle })
  useHotkeys({ ArrowLeft: () => step(-1), ArrowRight: () => step(1) }, { enabled: comparing !== null && !compareReady })

  // Pictures are as big as the board's height allows for its rows (ROWS) without passing its width; the prompt column takes the
  // rest. Sized in CSS from the board's container (container-type: size), so nothing is measured in script.
  const rows = Math.max(1, Math.min(ROWS[size], prompts.length || 1))
  const fitWidth = `calc((100cqw - ${PROMPT_MIN} - ${cols.length + 3}px) / ${Math.max(1, cols.length)} - 12px)`
  const fitHeight = `calc(((100cqh - ${BOARD_CHROME}px) / ${rows} - 13px) * ${ratio})`
  const picture = `max(6rem, min(${fitWidth}, ${fitHeight}))`
  const template = `minmax(${PROMPT_MIN}, ${PROMPT_MAX}) repeat(${cols.length}, calc(${picture} + 12px))`
  const sourceCols = cols.filter((col) => col.group === 'source')
  const candidateCols = cols.filter((col) => col.group === 'candidate')

  return <section className="flex min-h-0 min-w-0 flex-1 flex-col gap-3 pt-3" aria-label="Test board" data-merge="test-board">
    <div className="flex flex-col gap-2 px-4 @[64rem]/merge:flex-row @[64rem]/merge:items-start">
      <div className="min-w-0 flex-1 @[64rem]/merge:max-w-[52rem]">
        <h3 className="font-serif text-ui font-semibold">{candidateCols.length ? `Your merge${candidateCols.length > 1 ? 's' : ''} next to the models ${candidateCols.length > 1 ? 'they' : 'it'} came from` : 'Models side by side'}</h3>
        <p className="text-small text-muted-foreground">
          Type prompts on the left, then press Draw pictures. Every column draws them with the same seed, so the only difference is the model. Hover a picture to rate it or compare it.
          {running ? <span className="ml-1 font-medium text-foreground">{running} drawing now.</span> : null}
        </p>
      </div>
      <div className="flex flex-wrap items-center gap-1.5">
        <div role="radiogroup" aria-label="Thumbnail size" className="flex gap-0.5 rounded-md border border-border bg-muted/40 p-0.5">
          {(['S', 'M', 'L'] as const).map((value) => <button key={value} type="button" role="radio" aria-checked={size === value} onClick={() => setSize(value)} title={`Pictures sized so ${ROWS[value] === 1 ? 'one row fits' : `${ROWS[value]} rows fit`} on screen`}
            className={cn('h-5 w-6 rounded text-[11px] outline-none focus-visible:ring-2 focus-visible:ring-ring/50', size === value ? 'bg-background font-medium text-foreground shadow-xs' : 'text-muted-foreground hover:text-foreground')}>{value}</button>)}
        </div>
        <DropdownMenu.Root>
          <DropdownMenu.Trigger asChild>
            <Button type="button" variant="outline" size="sm" disabled={!addable.candidates.length && !addable.sources.length}><ListPlus className="size-3.5" />Add model or merge</Button>
          </DropdownMenu.Trigger>
          <DropdownMenu.Portal>
            <DropdownMenu.Content align="end" className={cn(MENU, 'max-h-80 min-w-56 overflow-y-auto')}>
              {addable.sources.length ? <DropdownMenu.Label className="px-2 py-1 text-[10px] font-medium tracking-wide text-muted-foreground uppercase">Models you merged from</DropdownMenu.Label> : null}
              {addable.sources.map((source) => <DropdownMenu.Item key={source.id} onSelect={() => onColumnsChange([...columns, { kind: 'source', id: source.id }])} className={cn(ITEM, 'justify-between')}>
                <span className="flex min-w-0 items-center gap-2"><SourceBadge id={source.id} size="xs" /><span className="truncate">{source.name}</span></span>
              </DropdownMenu.Item>)}
              {addable.candidates.length ? <DropdownMenu.Label className="px-2 py-1 text-[10px] font-medium tracking-wide text-muted-foreground uppercase">Your merges</DropdownMenu.Label> : null}
              {addable.candidates.map((candidate) => <DropdownMenu.Item key={candidate.id} onSelect={() => onColumnsChange([...columns, { kind: 'candidate', id: candidate.id }])} className={cn(ITEM, 'justify-between gap-3')}>
                <span className="truncate">{candidate.name}</span><span className="text-[10px] text-muted-foreground">{candidate.status}</span>
              </DropdownMenu.Item>)}
            </DropdownMenu.Content>
          </DropdownMenu.Portal>
        </DropdownMenu.Root>
        <Button type="button" variant={editing ? 'secondary' : 'outline'} size="sm" aria-expanded={editing} onClick={() => setEditing(!editing)} title="Picture size, steps, CFG and sampler for every picture here"><Settings2 className="size-3.5" />Picture settings</Button>
        <Tooltip>
          <TooltipTrigger asChild>
            <Button type="button" size="sm" variant={missingCount ? 'default' : 'ghost'} disabled={!missingCount} onClick={renderMissing}><Play className="size-3.5" />{missingCount ? `Draw ${plural(missingCount, 'picture')}` : 'All drawn'}</Button>
          </TooltipTrigger>
          <TooltipContent>Draw every empty picture once (R)</TooltipContent>
        </Tooltip>
      </div>
    </div>

    {editing ? <div className="mx-4 rounded-lg border border-border bg-muted/20 p-3">
      <PromptEditor prompts={prompts} setup={setup} onChange={onPromptsChange} max={maxPrompts} settingsOnly />
    </div> : null}

    {!cols.length ? <EmptyState icon={ImagePlus} title="Nothing to compare yet" action={<Button type="button" size="sm" variant="outline" onClick={() => { const first = experiment.candidates[0]; if (first) onColumnsChange([{ kind: 'candidate', id: first.id }]) }} disabled={!experiment.candidates.length}>Add the first candidate</Button>}>
      Merge a candidate, then add it here. Add a source model too, to see what the merge changed.
    </EmptyState>
        : <div className="flex min-h-0 flex-1 items-start justify-center" style={{ containerType: 'size' }}>
          {/* fills the board edge to edge; with room to spare it sits in the middle across, at the top */}
          <div className="max-h-full w-fit max-w-full overflow-auto border border-border shadow-[0_8px_30px_rgb(0_0_0/0.12)] dark:shadow-[0_10px_40px_rgb(0_0_0/0.6)]">
          <div className="grid gap-px bg-border" style={{ gridTemplateColumns: template, width: `min(100cqw - 2px, ${PROMPT_MAX} + ${cols.length} * (${picture} + 12px) + ${cols.length}px)` }}>
            <div className="sticky top-0 left-0 z-30 bg-card" style={{ height: HEADER_ROW }} />
            {sourceCols.length ? <div className="sticky top-0 z-20 flex items-center bg-muted px-2 text-[10px] font-medium tracking-wide text-muted-foreground uppercase" style={{ gridColumn: `span ${sourceCols.length}`, height: HEADER_ROW }}>Models you merged from</div> : null}
            {candidateCols.length ? <div className="sticky top-0 z-20 flex items-center bg-primary/10 px-2 text-[10px] font-medium tracking-wide text-primary uppercase" style={{ gridColumn: `span ${candidateCols.length}`, height: HEADER_ROW }}>Your merge{candidateCols.length > 1 ? 's' : ''}</div> : null}

            <div className="sticky left-0 z-30 flex items-end bg-card p-2 text-[11px] text-muted-foreground shadow-[0_3px_6px_-2px_rgb(0_0_0/0.2)] dark:shadow-[0_3px_8px_-2px_rgb(0_0_0/0.7)]" style={{ top: HEADER_ROW }}>Prompts</div>
            {cols.map((col) => {
              const average = averages.get(col.key) ?? null
              return <div key={col.key} className="sticky z-20 flex min-w-0 flex-col gap-1.5 bg-card p-2 shadow-[0_3px_6px_-2px_rgb(0_0_0/0.2)] dark:shadow-[0_3px_8px_-2px_rgb(0_0_0/0.7)]" style={{ top: HEADER_ROW }} data-merge={col.candidate ? `candidate:${col.candidate.id}` : col.sourceId ? `source:${col.sourceId}` : undefined}>
                <div className="flex min-w-0 items-start gap-1">
                  <div className="min-w-0 flex-1">
                    <p className="flex min-w-0 items-center gap-1.5 text-ui font-medium" title={col.title}>
                      {col.sourceId ? <SourceBadge id={col.sourceId} size="sm" /> : null}<span className="truncate">{col.title}</span>
                    </p>
                    <div className="mt-0.5 flex flex-wrap items-center gap-1">
                      {col.candidate ? <StatusBadge state={col.candidate.status} tones={CANDIDATE_TONES} /> : null}
                      {col.candidate?.report ? <Badge tone={col.candidate.report.kept ? 'good' : 'muted'} title={col.candidate.report.kept ? 'Held in memory: renders start at once' : 'Dropped from memory: merged again on its next render'}>{col.candidate.report.kept ? 'In RAM' : 'Not kept'}</Badge> : null}
                      {col.candidate?.saved ? <Badge tone="accent">Saved</Badge> : null}
                    </div>
                  </div>
                  <button type="button" onClick={() => removeColumn(col)} aria-label={`Remove ${col.title} from the board`} title="Remove the column (its renders are kept)"
                    className="rounded p-0.5 text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50"><X className="size-3.5" /></button>
                </div>
                {col.candidate?.status === 'merging' ? <Progress fraction={col.candidate.progress && col.candidate.progress.max > 0 ? col.candidate.progress.value / col.candidate.progress.max : null} size="xs" label={`Merging ${col.title}`} /> : null}
                {col.candidate?.status === 'failed' && col.candidate.error ? <p className="line-clamp-2 text-[11px] text-destructive" title={col.candidate.error}>{col.candidate.error}</p> : null}
                <div className="mt-auto flex flex-wrap items-center gap-1">
                  <span className={cn('mr-auto flex items-center gap-1 text-small tabular-nums', average && average.mean === best && cols.length > 1 ? 'font-semibold text-foreground' : 'text-muted-foreground')}
                    title={average ? `Mean of ${plural(average.count, 'rated render')}` : 'No rated renders yet'}>
                    <Star className="size-3 fill-amber-400 text-amber-400" />{average ? average.mean.toFixed(1) : '–'}
                    {average ? <span className="text-[10px] font-normal text-muted-foreground">· {average.count} rated</span> : null}
                  </span>
                </div>
              </div>
            })}

            {prompts.map((prompt, row) => <Fragment key={prompt.id}>
              <div className="sticky left-0 z-10 flex min-w-0 flex-col bg-card" data-merge={`prompt:${prompt.id}`}>
                <PromptCell prompt={prompt} index={row} onText={editPrompt} onRemove={prompts.length > 1 ? removePrompt : null} />
              </div>
              {cols.map((col) => {
                const render = prompt.prompt.trim() ? cellOf(col, prompt) : null
                return <div key={col.key} className="bg-[color-mix(in_oklab,var(--muted)_55%,var(--card))] shadow-[inset_0_2px_6px_rgb(0_0_0/0.16)] dark:shadow-[inset_0_2px_10px_rgb(0_0_0/0.6)] p-2">
                  <Cell render={render} ratio={ratio} usable={col.usable && prompt.prompt.trim().length > 0} label={`${col.title}, prompt ${row + 1}`} colKey={col.key} promptId={prompt.id}
                    src={render?.status === 'complete' ? imageUrl(render.id, SIZES[size].thumb) : null}
                    onRender={renderOne} onRerender={rerender} onCancel={onCancel} onOpen={openRender} onRate={onRate ? rate : null} onDelete={onDelete ?? null}
                    onActivations={onActivations ? activate : null} onCompareWith={compareWith} targetsFor={targetsFor} onFocusRender={setFocused} />
                </div>
              })}
            </Fragment>)}
            <div className="sticky left-0 z-10 bg-card p-2">
              <Button type="button" variant="outline" size="sm" className="w-full" disabled={prompts.length >= maxPrompts} onClick={addPrompt}><Plus className="size-3.5" />Add a prompt</Button>
            </div>
            <div className="bg-card" style={{ gridColumn: `span ${cols.length}` }} />
          </div>
          </div>
        </div>}

    <Modal open={comparePrompt !== null} onOpenChange={(open) => { if (!open) setComparing(null) }} width="full" height="92vh" bodyClassName="min-h-0 overflow-hidden p-3"
      title={`Compare · prompt ${compareIndex + 1} of ${prompts.length}`} description={comparePrompt?.prompt.trim() ? comparePrompt.prompt.slice(0, 160) : undefined}
      actions={<>
        <Button type="button" variant="ghost" size="icon-sm" disabled={compareIndex <= 0} onClick={() => step(-1)} aria-label="Previous prompt" title="Previous prompt (←)"><ChevronLeft className="size-4" /></Button>
        <Button type="button" variant="ghost" size="icon-sm" disabled={compareIndex < 0 || compareIndex >= prompts.length - 1} onClick={() => step(1)} aria-label="Next prompt" title="Next prompt (→)"><ChevronRight className="size-4" /></Button>
      </>}>
      {compareReady && compareSides
        ? <CompareViewer left={{ src: imageUrl(compareSides[0].render!.id), label: compareSides[0].col.title, sourceId: compareSides[0].col.sourceId }}
          right={{ src: imageUrl(compareSides[1].render!.id), label: compareSides[1].col.title, sourceId: compareSides[1].col.sourceId }}
          onClose={() => setComparing(null)} onNavigate={navigate} navigateHint="← → previous and next prompt (Shift moves the divider)" />
        : <EmptyState variant="inline" title="Both columns need a finished render of this prompt.">Close this and render the empty cells, then compare. ← and → still step through the prompts.</EmptyState>}
    </Modal>

    {viewed && viewedCol ? <RenderLightbox render={viewed} title={`${viewedCol.title} · seed ${viewed.seed}`} sourceId={viewedCol.sourceId} src={imageUrl(viewed.id)} onClose={() => setViewing(null)}
      onRate={onRate ?? null} onActivations={onActivations ? () => { setViewing(null); onActivations(viewed, viewed.column) } : null} /> : null}
  </section>
}
