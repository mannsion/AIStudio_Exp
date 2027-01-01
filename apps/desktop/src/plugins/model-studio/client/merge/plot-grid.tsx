import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import { CircleAlert, Clock, Ellipsis, GitCompare, GitFork, HardDriveDownload, RefreshCw, Save, Star } from 'lucide-react'
import { Fragment, memo, useCallback, useMemo, useRef, useState } from 'react'
import { EmptyState } from '~/components/ui/empty-state'
import { Modal } from '~/components/ui/modal'
import { Progress } from '~/components/ui/progress'
import { cn } from '~/lib/utils'
import type { MergeAxis, MergeCandidate, MergePlot, MergeRender, MergeTestPrompt } from '../../contracts/merge'
import { axisValueLabel } from '../../domain/merge/axes'
import { mergeRenderUrl, type MergeExperimentView } from './api'
import { CompareViewer, type CompareDirection } from './compare-viewer'
import { cellKey, isLive, meanScore, newestRenders } from './test-board'
import { heatColor } from './theme'

export type PlotGridMode = 'pictures' | 'scores'
export type PlotGridSize = 'S' | 'M' | 'L'
const SIZES: Record<PlotGridSize, { min: string; thumb: number }> = { S: { min: '7rem', thumb: 320 }, M: { min: '11rem', thumb: 640 }, L: { min: '17rem', thumb: 1280 } }
const MENU = 'z-50 min-w-48 rounded-md border border-border bg-popover p-1 text-popover-foreground shadow-lg'
const ITEM = 'flex cursor-default items-center gap-2 rounded px-2 py-1.5 text-ui outline-none select-none data-disabled:opacity-50 data-highlighted:bg-accent'

/** The test prompts a plot draws (it names them by id; a name that is not an id is matched by its words). */
export function plotPrompts(view: MergeExperimentView, plot: MergePlot): MergeTestPrompt[] {
  const known = view.experiment.tests.prompts
  return plot.prompts.map((ref) => known.find((prompt) => prompt.id === ref) ?? known.find((prompt) => prompt.prompt === ref) ?? null).filter((prompt): prompt is MergeTestPrompt => prompt !== null)
}

/** How far a plot is: renders finished of all it will make, and what failed. */
export function plotProgress(view: MergeExperimentView, plot: MergePlot): { done: number; total: number; failed: number; candidates: number; cells: number } {
  const prompts = plotPrompts(view, plot)
  const cells = plot.x.values.length * (plot.y?.values.length ?? 1)
  const found = newestRenders(view.renders)
  let done = 0
  let failed = 0
  let candidates = 0
  for (const cell of plot.cells) {
    const candidate = view.experiment.candidates.find((item) => item.id === cell.candidate)
    if (!candidate) continue
    if (candidate.status === 'ready') candidates += 1
    if (candidate.status === 'failed') { failed += prompts.length; continue }
    for (const prompt of prompts) {
      const render = found.get(cellKey(`candidate:${candidate.id}`, prompt))
      if (render?.status === 'complete') done += 1
      else if (render?.status === 'failed') failed += 1
    }
  }
  return { done, total: cells * prompts.length, failed, candidates, cells }
}

const axisText = (axis: MergeAxis | null, value: number | string | undefined) => axis && value !== undefined ? axisValueLabel(axis, value) : ''

type Info = { x: number; y: number; candidate: MergeCandidate | null; render: MergeRender | null; mean: { mean: number; count: number } | null }

/** One cell of the grid: its picture (or score), or what the candidate or its render is doing. */
const PlotCell = memo(function PlotCell({ info, ratio, mode, src, best, running, label, plotId, onOpen, onFork, onSave, onDrop }: {
  info: Info; ratio: number; mode: PlotGridMode; src: string | null; best: boolean; running: boolean; label: string; plotId: string
  onOpen: (x: number, y: number) => void
  onFork: (candidate: string) => void
  onSave: (candidate: string) => void
  onDrop: (candidate: string) => void
}) {
  const { candidate, render } = info
  const box = cn('relative w-full overflow-hidden rounded-md border bg-muted/40', best ? 'border-amber-400 ring-2 ring-amber-400/60' : 'border-border')
  const style = { aspectRatio: String(ratio) }
  const frame = { 'data-merge': `plot-cell:${plotId}:${info.x}:${info.y}` }
  if (!candidate) return <div className={cn(box, 'grid place-items-center border-dashed text-small text-muted-foreground')} style={style} {...frame}><Clock className="size-4" /></div>
  const stage = (icon: 'clock' | 'spin', text: string, fraction?: number | null) => <div className={cn(box, 'flex flex-col items-center justify-center gap-2 px-3')} style={style} role="status" aria-label={`${label}: ${text}`} {...frame}>
    <span className="flex items-center gap-1.5 text-small text-muted-foreground">{icon === 'clock' ? <Clock className="size-3.5" /> : <RefreshCw className="size-3.5 animate-spin" />}{text}</span>
    {fraction !== undefined ? <Progress fraction={fraction} size="sm" label={text} className="max-w-28" /> : null}
  </div>
  if (candidate.status === 'failed' || candidate.status === 'cancelled') return <div className={cn(box, 'flex flex-col items-center justify-center gap-1 px-3 text-center')} style={style} {...frame}>
    <span className={cn('flex items-center gap-1 text-small', candidate.status === 'failed' && 'text-destructive')}><CircleAlert className="size-3.5" />{candidate.status === 'failed' ? 'Merge failed' : 'Stopped'}</span>
    {candidate.error ? <span className="line-clamp-3 text-[11px] leading-snug text-muted-foreground" title={candidate.error}>{candidate.error}</span> : null}
  </div>
  if (candidate.status === 'queued') return stage('clock', 'Waiting to merge')
  if (candidate.status === 'merging') return stage('spin', candidate.progress?.stage || 'Merging', candidate.progress && candidate.progress.max > 0 ? candidate.progress.value / candidate.progress.max : null)
  if (!render) return stage('clock', running ? 'Waiting to render' : 'Not rendered')
  if (isLive(render)) return stage(render.status === 'queued' ? 'clock' : 'spin', render.status === 'queued' ? 'Queued' : render.progress?.stage || 'Rendering', render.status === 'running' && render.progress && render.progress.max > 0 ? render.progress.value / render.progress.max : null)
  if (render.status !== 'complete') return <div className={cn(box, 'flex flex-col items-center justify-center gap-1 px-3 text-center')} style={style} {...frame}>
    <span className="flex items-center gap-1 text-small text-destructive"><CircleAlert className="size-3.5" />{render.status === 'failed' ? 'Render failed' : 'Stopped'}</span>
    {render.error ? <span className="line-clamp-3 text-[11px] text-muted-foreground" title={render.error}>{render.error}</span> : null}
  </div>

  const mean = info.mean
  return <div className={cn(box, 'group')} style={style} {...frame}>
    <button type="button" onClick={() => onOpen(info.x, info.y)} aria-label={`Compare ${label}`} className="absolute inset-0 outline-none focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:ring-inset"
      style={mode === 'scores' ? { background: mean ? heatColor(mean.mean / 10, 'unit') : undefined } : undefined}>
      {mode === 'pictures' && src ? <img src={src} alt={label} loading="lazy" draggable={false} className="size-full object-cover" />
        : <span className="grid size-full place-items-center text-ui font-semibold text-foreground tabular-nums">{mean ? mean.mean.toFixed(1) : <span className="text-small font-normal text-muted-foreground">Not rated</span>}</span>}
    </button>
    {mode === 'pictures' && mean ? <span className="pointer-events-none absolute top-1 left-1 flex items-center gap-0.5 rounded bg-black/65 px-1.5 py-0.5 text-[10px] font-medium text-white tabular-nums">
      <Star className="size-2.5 fill-amber-400 text-amber-400" />{mean.mean.toFixed(1)}
    </span> : null}
    <DropdownMenu.Root>
      <DropdownMenu.Trigger asChild>
        <button type="button" aria-label={`More for ${label}`} className="absolute top-1 right-1 rounded bg-black/55 p-1 text-white opacity-0 transition-opacity duration-150 outline-none group-focus-within:opacity-100 group-hover:opacity-100 focus-visible:ring-1 focus-visible:ring-white"><Ellipsis className="size-3.5" /></button>
      </DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content align="end" sideOffset={4} className={MENU}>
          <DropdownMenu.Item className={ITEM} onSelect={() => onOpen(info.x, info.y)}><GitCompare className="size-3.5" />Compare with its neighbour</DropdownMenu.Item>
          <DropdownMenu.Item className={ITEM} onSelect={() => onFork(candidate.id)}><GitFork className="size-3.5" />Fork into Build</DropdownMenu.Item>
          <DropdownMenu.Item className={ITEM} onSelect={() => onSave(candidate.id)}><Save className="size-3.5" />Save…</DropdownMenu.Item>
          <DropdownMenu.Item className={ITEM} onSelect={() => onDrop(candidate.id)}><HardDriveDownload className="size-3.5" />Drop from memory</DropdownMenu.Item>
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  </div>
})

/**
 * An XY plot as a grid: X values across the top, Y values down the side (sticky), a cell per candidate showing its render of the
 * chosen prompt (or its mean score, in Scores mode) and what it is doing while it merges or draws. A click compares the cell with
 * its neighbour in the compare viewer; the arrow keys there slide the pair along the grid. The best rated cell is outlined.
 */
export function PlotGrid({ view, plot, promptId, mode, size, onFork, onSave, onDrop }: {
  view: MergeExperimentView
  plot: MergePlot
  /** The prompt whose renders the cells show (one of the plot's). */
  promptId: string
  mode: PlotGridMode
  size: PlotGridSize
  onFork: (candidate: string) => void
  onSave: (candidate: string) => void
  onDrop: (candidate: string) => void
}) {
  const { experiment } = view
  const [pair, setPair] = useState<{ a: [number, number]; b: [number, number] } | null>(null)
  const prompts = useMemo(() => plotPrompts(view, plot), [view, plot])
  const prompt = prompts.find((item) => item.id === promptId) ?? prompts[0] ?? null
  const cells = useMemo(() => newestRenders(view.renders), [view.renders])
  const nx = plot.x.values.length
  const ny = plot.y?.values.length ?? 1
  const setup = experiment.tests.setup
  const ratio = setup.width && setup.height ? setup.width / setup.height : 1
  const running = plot.status === 'running'

  const infos = useMemo(() => {
    const list: Info[] = []
    for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
      const link = plot.cells.find((cell) => cell.x === x && cell.y === y)
      const candidate = link ? experiment.candidates.find((item) => item.id === link.candidate) ?? null : null
      const key = candidate ? `candidate:${candidate.id}` : ''
      list.push({
        x, y, candidate,
        render: candidate && prompt ? cells.get(cellKey(key, prompt)) ?? null : null,
        mean: candidate ? meanScore(prompts.map((item) => cells.get(cellKey(key, item)))) : null,
      })
    }
    return list
  }, [plot.cells, nx, ny, experiment.candidates, cells, prompt, prompts])
  const bestMean = Math.max(...infos.map((info) => info.mean?.mean ?? -Infinity))
  const at = (x: number, y: number) => infos[y * nx + x] ?? null

  const latest = useRef({ nx, ny, at })
  latest.current = { nx, ny, at }
  const open = useCallback((x: number, y: number) => {
    const { nx: cols, ny: rows } = latest.current
    const next: [number, number] | null = x + 1 < cols ? [x + 1, y] : x > 0 ? [x - 1, y] : y + 1 < rows ? [x, y + 1] : y > 0 ? [x, y - 1] : null
    const forward = next && (next[0] > x || next[1] > y)
    setPair(next ? (forward ? { a: [x, y], b: next } : { a: next, b: [x, y] }) : { a: [x, y], b: [x, y] })
  }, [])
  const slide = (direction: CompareDirection) => {
    if (!pair) return
    const [dx, dy] = direction === 'left' ? [-1, 0] : direction === 'right' ? [1, 0] : direction === 'up' ? [0, -1] : [0, 1]
    const a: [number, number] = [pair.a[0] + dx, pair.a[1] + dy]
    const b: [number, number] = [pair.b[0] + dx, pair.b[1] + dy]
    const inside = ([x, y]: [number, number]) => x >= 0 && x < nx && y >= 0 && y < ny
    if (inside(a) && inside(b)) setPair({ a, b })
  }

  const cellLabel = (x: number, y: number) => `${plot.x.label} ${axisText(plot.x, plot.x.values[x])}${plot.y ? ` · ${plot.y.label} ${axisText(plot.y, plot.y.values[y])}` : ''}`
  const sideOf = (x: number, y: number) => {
    const info = at(x, y)
    return info?.render?.status === 'complete' ? { src: mergeRenderUrl(experiment.id, info.render.id), label: cellLabel(x, y) } : null
  }
  const left = pair ? sideOf(...pair.a) : null
  const right = pair ? sideOf(...pair.b) : null

  if (!prompt) return <EmptyState variant="inline" title="This plot's prompts are no longer on the test board." />
  const template = `${plot.y ? '7rem ' : ''}repeat(${nx}, minmax(${SIZES[size].min}, 1fr))`

  return <>
    <div className="min-h-0 flex-1 overflow-auto rounded-lg border border-border" data-merge={`plot:${plot.id}`}>
      <div className="grid gap-px bg-border" style={{ gridTemplateColumns: template, minWidth: `${(plot.y ? 7 : 0) + nx * parseFloat(SIZES[size].min)}rem` }}>
        {plot.y ? <div className="sticky top-0 left-0 z-30 bg-card p-2 text-[11px] leading-tight text-muted-foreground">
          <p className="truncate" title={plot.x.label}>X · <span className="text-foreground">{plot.x.label}</span></p>
          <p className="truncate" title={plot.y.label}>Y · <span className="text-foreground">{plot.y.label}</span></p>
        </div> : null}
        {plot.x.values.map((value, x) => <div key={x} className="sticky top-0 z-20 flex flex-col justify-end bg-card px-2 py-1.5">
          {!plot.y && x === 0 ? <p className="truncate text-[10px] text-muted-foreground" title={plot.x.label}>{plot.x.label}</p> : null}
          <p className="truncate text-ui font-medium tabular-nums" title={axisText(plot.x, value)}>{axisText(plot.x, value)}</p>
        </div>)}

        {Array.from({ length: ny }, (_, y) => <Fragment key={y}>
          {plot.y ? <div className="sticky left-0 z-10 flex items-center bg-card px-2 py-1.5"><p className="truncate text-ui font-medium tabular-nums" title={axisText(plot.y, plot.y.values[y])}>{axisText(plot.y, plot.y.values[y])}</p></div> : null}
          {Array.from({ length: nx }, (_, x) => {
            const info = infos[y * nx + x]!
            return <div key={x} className="bg-card p-1.5">
              <PlotCell info={info} ratio={ratio} mode={mode} plotId={plot.id} running={running} label={cellLabel(x, y)}
                src={info.render?.status === 'complete' ? mergeRenderUrl(experiment.id, info.render.id, SIZES[size].thumb) : null}
                best={Boolean(info.mean) && info.mean!.mean === bestMean && infos.filter((item) => item.mean).length > 1}
                onOpen={open} onFork={onFork} onSave={onSave} onDrop={onDrop} />
            </div>
          })}
        </Fragment>)}
      </div>
    </div>

    <Modal open={pair !== null} onOpenChange={(next) => { if (!next) setPair(null) }} width="full" height="92vh" bodyClassName="min-h-0 overflow-hidden p-3"
      title={`${plot.name} · compare`} description={prompt.prompt.trim().slice(0, 160)}>
      {left && right
        ? <CompareViewer left={left} right={right} onClose={() => setPair(null)} onNavigate={slide} navigateHint="arrow keys slide the pair along the grid (Shift moves the divider)" />
        : <EmptyState variant="inline" title="Both cells need a finished render of this prompt.">Close this and wait for the plot to draw them.</EmptyState>}
    </Modal>
  </>
}
