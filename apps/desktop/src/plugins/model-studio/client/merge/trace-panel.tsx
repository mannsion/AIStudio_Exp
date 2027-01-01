import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Activity, Download, LoaderCircle, Square, Table2, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Progress } from '~/components/ui/progress'
import { Segmented } from '~/components/ui/segmented'
import { errorMessage } from '~/lib/format'
import { cn } from '~/lib/utils'
import { Select } from '~/components/ui/select'
import type { MergeExperiment, MergeRender, MergeTraceHeader, MergeWeights } from '~/plugins/model-studio/contracts/merge'
import { blockAverage } from '~/plugins/model-studio/domain/merge/matrix'
import { decodeTrace, maskGrid, regionAttribution, traceCells, traceContrast, weightsFromActivation, type TraceCell, type TraceCells } from '~/plugins/model-studio/domain/merge/trace'
import { cancelMergeTrace, mergeTraceHeaderQuery, mergeTraceQuery, traceMergeRender } from './api-trace'
import { BlockMaps, MapCanvas, NO_SELECTION, selectionMap, type Selection } from './block-maps'
import { HeatGrid } from './charts/heat-grid'
import { mergeRenderUrl, refreshMerge, type MergeView } from './hooks'
import { MaskTint, RegionCanvas, RegionTools, mergeMaskUrl, useMaskPixels, useRegionDraw } from './region-tools'
import { SourceBadge, formatPercent } from './theme'

/**
 * Activations: which weights work when this model draws this picture. The picture wears a heat map of where the chosen part
 * of the model works (each module against its own average, so the face lights up rather than the projections with the largest
 * outputs); the blocks × elements grid shows how hard each part works, always relative: against the same element's average
 * over the blocks, or, compared with another traced render (the same prompt on the model the weights go into), against that
 * render's same cell. A region (drawn, or found by words) shows the blocks that make exactly that, and "Take these weights"
 * carries the cells that stand out into the merge. Opened from a render's "Activations".
 */

type Metric = 'energy' | 'gain'
const METRICS: { value: Metric; label: string }[] = [{ value: 'energy', label: 'How hard' }, { value: 'gain', label: 'How much it changes' }]

/** A trace's bytes as the server sends them (base64 text, or already bytes). */
const toBytes = (bins: unknown): Uint8Array => {
  if (bins instanceof Uint8Array) return bins
  const text = atob(String(bins ?? ''))
  const out = new Uint8Array(text.length)
  for (let i = 0; i < text.length; i++) out[i] = text.charCodeAt(i)
  return out
}

/** The name of the model a render was drawn with: its source or candidate. */
function columnName(experiment: MergeExperiment, render: MergeRender): string {
  const column = render.column
  return column.kind === 'source'
    ? experiment.sources.find((item) => item.id === column.id)?.name ?? column.id
    : experiment.candidates.find((item) => item.id === column.id)?.name ?? column.id
}

/** What "Take these weights" takes, where it lands, in one line. */
function explain(input: { source: string; region: string | null; baseline: string | null; picked: number; value: number; rest: number; where: string | null }): string {
  const what = input.region ? `the cells that make "${input.region}"` : input.baseline ? `the cells where it works harder than ${input.baseline}` : 'the cells that work hardest on this picture'
  return `Takes ${what} from ${input.source} (${input.picked} cells at ${input.value}); everything else gets ${input.rest}. It lands in ${input.where ?? 'the selected operation'}, and Ctrl+Z undoes it.`
}

export function TracePanel({ experiment, render, renders, view, takeWhere, onTakeWeights, onShowOnMatrix }: {
  experiment: MergeExperiment
  render: MergeRender
  /** every render of the experiment: the traced ones can be the baseline */
  renders: readonly MergeRender[]
  view: MergeView
  /** where "Take these weights" lands, in words ("the curve of input B on Blend"), or null when there is no operation yet */
  takeWhere: string | null
  onTakeWeights(weights: MergeWeights): void
  onShowOnMatrix(mask: string | null, baseline: string | null): void
}) {
  const queryClient = useQueryClient()
  const info = render.trace ?? null
  const complete = info?.status === 'complete'
  const running = info?.status === 'queued' || info?.status === 'running'

  const start = useMutation({ mutationFn: () => traceMergeRender({ data: { id: experiment.id, render: render.id } }), onSuccess: () => refreshMerge(queryClient) })
  const stop = useMutation({ mutationFn: () => cancelMergeTrace({ data: { id: experiment.id, render: render.id } }), onSuccess: () => refreshMerge(queryClient) })
  const query = useQuery({ ...mergeTraceQuery(experiment.id, render.id), enabled: complete })

  const data = query.data
  // a file that does not match its header is shown as a problem, never thrown into the page
  const decodedOrError = useMemo(() => {
    if (!data) return null
    try { return { ok: true as const, header: data.header, maps: decodeTrace(data.header, toBytes(data.bin)) } } catch (error) { return { ok: false as const, error: error instanceof Error ? error.message : String(error) } }
  }, [data])
  const decoded = decodedOrError?.ok ? decodedOrError : null
  const decodeProblem = decodedOrError && !decodedOrError.ok ? decodedOrError.error : null

  const column = render.column
  const sourceName = columnName(experiment, render)

  if (!complete) {
    return <div className="grid h-full place-items-center p-4" data-merge={`trace:${render.id}`}>
      <div className="w-full max-w-md space-y-4">
        <div className="flex items-center gap-3">
          <img src={mergeRenderUrl(experiment.id, render.id, 160)} alt="" className="size-20 rounded-md border border-border object-cover" />
          <div className="min-w-0">
            <p className="flex items-center gap-1.5 text-ui font-semibold">{column.kind === 'source' ? <SourceBadge id={column.id} size="sm" /> : null}<span className="truncate">{sourceName}</span></p>
            <p className="truncate text-small text-muted-foreground">{render.prompt}</p>
          </div>
        </div>
        {running ? <div className="space-y-2">
          <Progress fraction={render.progress && render.progress.max ? render.progress.value / render.progress.max : null} size="sm" label="Tracing" />
          <div className="flex items-center justify-between text-small text-muted-foreground">
            <span>{info?.status === 'queued' ? 'Waiting for the engine…' : 'Drawing the picture again with the tracer on…'}</span>
            <Button size="xs" variant="ghost" disabled={stop.isPending} onClick={() => stop.mutate()}><Square className="size-3" />Stop</Button>
          </div>
        </div> : <EmptyState icon={Activity} title={info?.status === 'failed' ? 'The trace failed' : 'Trace this render'}
          action={<Button disabled={render.status !== 'complete' || start.isPending} onClick={() => start.mutate()}>{start.isPending ? <LoaderCircle className="size-3.5 animate-spin" /> : <Activity className="size-3.5" />}{info ? 'Trace again' : 'Trace this render'} <kbd className="ml-1 font-sans opacity-70">T</kbd></Button>}>
          {info?.status === 'failed' && info.error ? <span className="block text-destructive">{info.error}</span> : null}
          Draws this picture again, same seed, with a tracer inside the model. It records which weights work and where on the picture, so you can take exactly those into a merge.
        </EmptyState>}
        {start.error || stop.error ? <p className="text-small text-destructive">{errorMessage(start.error ?? stop.error)}</p> : null}
      </div>
    </div>
  }
  if (query.isError || decodeProblem) return <ErrorLine variant="page" message={query.isError ? errorMessage(query.error) : decodeProblem} onRetry={() => void query.refetch()} />
  if (query.isPending || !decoded) return <div className="grid gap-4 p-4 lg:grid-cols-2" aria-busy>{[0, 1].map((i) => <div key={i} className="h-80 animate-pulse rounded-lg bg-muted" />)}</div>
  return <Loaded experiment={experiment} render={render} renders={renders} view={view} header={decoded.header} maps={decoded.maps} sourceName={sourceName}
    takeWhere={takeWhere} onTakeWeights={onTakeWeights} onShowOnMatrix={onShowOnMatrix} />
}

function Loaded({ experiment, render, renders, view, header, maps, sourceName, takeWhere, onTakeWeights, onShowOnMatrix }: {
  experiment: MergeExperiment; render: MergeRender; renders: readonly MergeRender[]; view: MergeView; header: MergeTraceHeader
  maps: ReturnType<typeof decodeTrace>; sourceName: string; takeWhere: string | null
  onTakeWeights(weights: MergeWeights): void
  onShowOnMatrix(mask: string | null, baseline: string | null): void
}) {
  const [bucket, setBucket] = useState<number | null>(null)
  const [metric, setMetric] = useState<Metric>('energy')
  const [selection, setSelection] = useState<Selection>(NO_SELECTION)
  const [opacity, setOpacity] = useState(0.7)
  const [overlayOn, setOverlayOn] = useState(true)
  const shown = experiment.view.overlay?.trace === render.id ? experiment.view.overlay : null
  const [maskId, setMaskId] = useState<string | null>(shown?.mask ?? null)
  const [baseline, setBaseline] = useState<string | null>(shown?.baseline ?? null)
  const [top, setTop] = useState(12)
  const [value, setValue] = useState(1)
  const [rest, setRest] = useState(0)
  const [taken, setTaken] = useState(false)

  const aspect = header.width && header.height ? header.width / header.height : 1
  const draw = useRegionDraw(aspect)
  const masks = render.masks ?? []
  const mask = masks.find((item) => item.id === maskId) ?? null
  const pixels = useMaskPixels(mask ? mergeMaskUrl(experiment.id, render.id, mask.id) : null)

  // the baseline: another traced render, the same prompt and seed first (on another model that is what makes this one different)
  const baselines = useMemo(() => renders
    .filter((item) => item.id !== render.id && item.trace?.status === 'complete')
    .map((item) => ({ render: item, same: item.prompt === render.prompt && item.seed === render.seed, name: columnName(experiment, item) }))
    .sort((a, b) => Number(b.same) - Number(a.same)), [renders, render, experiment])
  const chosen = baselines.find((item) => item.render.id === baseline) ?? null
  const baseHeader = useQuery({ ...mergeTraceHeaderQuery(experiment.id, chosen?.render.id ?? ''), enabled: Boolean(chosen) })
  const own = useMemo(() => traceCells(view, header, bucket), [view, header, bucket])
  const contrast = useMemo(() => {
    if (!chosen || !baseHeader.data) return null
    try { return { ok: true as const, cells: traceContrast(view, header, baseHeader.data, bucket) } } catch (error) { return { ok: false as const, error: errorMessage(error) } }
  }, [chosen, baseHeader.data, view, header, bucket])
  const cells: TraceCells = contrast?.ok ? contrast.cells : own
  const comparing = contrast?.ok === true
  const baselineName = chosen ? `${chosen.name}${chosen.same ? '' : ` ("${chosen.render.prompt.slice(0, 32)}${chosen.render.prompt.length > 32 ? '…' : ''}")`}` : null
  const overlay = useMemo(() => selectionMap(maps, header, view, selection, bucket), [maps, header, view, selection, bucket])
  // the mask's pixels as the raster the domain reads, pooled to the trace's grid
  const attribution = useMemo(() => mask && pixels
    ? regionAttribution(view, maps, maskGrid({ width: pixels.width, height: pixels.height, channels: 4, data: new Uint8Array(pixels.data.buffer, pixels.data.byteOffset, pixels.data.byteLength) }, header.grid), { mask: mask.id, bucket })
    : null, [mask, pixels, view, header, maps, bucket])
  const basis = attribution ?? cells
  const weights = useMemo(() => weightsFromActivation(view, basis, { top, threshold: null, value, rest }), [view, basis, top, value, rest])
  // the grid: ×N against the element's average, or log2 of ×N against the baseline (so ×2 and ×½ sit equally far from the middle)
  const cellValue = (cell: TraceCell) => {
    const ratio = metric === 'energy' ? cell.relative : cell.relativeGain
    return comparing ? Math.log2(ratio) : ratio
  }
  const gridMax = useMemo(() => {
    let max = 0
    for (const block of view.blocks) for (const element of view.applicable[block.id] ?? []) {
      const cell = cells.cells[block.id]?.[element]
      if (cell) max = Math.max(max, Math.abs(metric === 'energy' ? (comparing ? Math.log2(cell.relative) : cell.relative) : (comparing ? Math.log2(cell.relativeGain) : cell.relativeGain)))
    }
    return max || 1
  }, [cells, view, metric, comparing])

  const ranked = useMemo(() => attribution ? Object.entries(attribution.blocks).sort((a, b) => b[1].share - a[1].share).slice(0, 10) : [], [attribution])
  const label = (block: string) => view.blocks.find((item) => item.id === block)?.label ?? block
  const elementLabel = (element: string) => view.elements.find((item) => item.id === element)?.label ?? element
  const regionName = mask ? mask.phrase || 'the drawn region' : null
  const picked = useMemo(() => view.blocks.reduce((sum, block) => sum + (view.applicable[block.id] ?? []).filter((element) => (weights.matrix[block.id]?.[element] ?? weights.default) !== rest).length, 0), [weights, view, rest])
  const bucketOptions = [{ value: 'all', label: 'All' }, ...Array.from({ length: header.buckets }, (_, index) => ({ value: String(index), label: String(index + 1) }))]
  const perBucket = header.steps / Math.max(1, header.buckets)
  const bucketNote = bucket === null ? `All ${header.steps} steps` : `Steps ${Math.round(bucket * perBucket) + 1}–${Math.round((bucket + 1) * perBucket)} of ${header.steps}${bucket === 0 ? ' · composition' : bucket === header.buckets - 1 ? ' · fine detail' : ''}`
  const selectionLabel = selection.block ? `${label(selection.block)}${selection.element ? ` · ${elementLabel(selection.element)}` : ''}` : 'the whole model'
  const strongest = Math.max(1e-9, ...weights.matrix ? view.blocks.map((block) => blockAverage(view, weights, block.id)) : [1])

  return <div className="grid h-full min-h-0 gap-4 overflow-auto p-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)]" data-merge={`trace:${render.id}`}>
    {/* the picture and the region tools */}
    <section className="min-w-0 space-y-3 lg:sticky lg:top-0 lg:self-start">
      <header className="flex items-center gap-2">
        <h3 className="font-serif text-ui font-semibold">Activations</h3>
        {render.column.kind === 'source' ? <SourceBadge id={render.column.id} size="xs" /> : null}
        <span className="truncate text-small text-muted-foreground">{sourceName} · {bucketNote}</span>
      </header>
      <div className="relative mx-auto w-fit max-w-full overflow-hidden rounded-lg border border-border bg-black" style={{ aspectRatio: String(aspect), maxHeight: '60vh' }}>
        <img src={mergeRenderUrl(experiment.id, render.id)} alt={render.prompt} className="block size-full object-contain" draggable={false} />
        {overlayOn && overlay ? <MapCanvas values={overlay} grid={header.grid} opacity={opacity} className="pointer-events-none absolute inset-0 size-full" label="Activation map" /> : null}
        <MaskTint pixels={pixels} className="pointer-events-none absolute inset-0 size-full" />
        <RegionCanvas draw={draw} active className="absolute inset-0 size-full" />
      </div>
      <div className="flex flex-wrap items-center gap-3 text-small text-muted-foreground">
        <label className="flex items-center gap-1.5"><input type="checkbox" checked={overlayOn} onChange={(event) => setOverlayOn(event.target.checked)} className="accent-primary" />Heat of {selectionLabel}</label>
        <label className="flex items-center gap-1.5">Opacity<input type="range" min={0.1} max={1} step={0.05} value={opacity} onChange={(event) => setOpacity(Number(event.target.value))} className="w-24 accent-primary" aria-label="Overlay opacity" /></label>
        {selection.block ? <Button size="xs" variant="ghost" onClick={() => setSelection(NO_SELECTION)}><X className="size-3" />Whole model</Button> : null}
      </div>
      <RegionTools experiment={experiment.id} render={render} masks={masks} draw={draw} selected={maskId} onSelect={setMaskId} />
    </section>

    {/* the numbers */}
    <section className="min-w-0 space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <Segmented label="Metric" value={metric} options={METRICS} onChange={setMetric} />
        <Segmented label="Step range" value={bucket === null ? 'all' : String(bucket)} options={bucketOptions} onChange={(next) => setBucket(next === 'all' ? null : Number(next))} />
        <label className="flex min-w-0 items-center gap-1.5 text-small text-muted-foreground" data-merge="baseline">
          Compare with
          <Select aria-label="Compare with another traced render" value={chosen?.render.id ?? ''} disabled={!baselines.length} className="h-7 w-auto max-w-56 text-small" containerClassName="w-auto"
            title={baselines.length ? 'Another traced render: the same prompt on the model the weights go into shows what makes this one different' : 'Trace another render (the same prompt on another model) to compare'}
            onChange={(event) => { setBaseline(event.target.value || null); setTaken(false) }}>
            <option value="">Nothing (each element's average)</option>
            {baselines.map((item) => <option key={item.render.id} value={item.render.id}>{item.name}{item.same ? ' · same prompt' : ` · "${item.render.prompt.slice(0, 28)}${item.render.prompt.length > 28 ? '…' : ''}"`}</option>)}
          </Select>
        </label>
      </div>

      <div className="space-y-1.5">
        <p className="text-small text-muted-foreground">
          {comparing
            ? <>Blocks × elements against {baselineName}: red works harder here, blue less. The cells far above ×1 are what makes {sourceName} different on this picture. Click a cell to see where it works.</>
            : <>Blocks × elements, each against the same element's average over the blocks. Later blocks work harder on every picture; compare with the same prompt on another model to see what is {sourceName}'s own. Click a cell to see where it works.</>}
        </p>
        {chosen && baseHeader.isError ? <ErrorLine variant="inline" message={errorMessage(baseHeader.error)} onRetry={() => void baseHeader.refetch()} /> : null}
        {contrast && !contrast.ok ? <ErrorLine variant="inline" message={contrast.error} /> : null}
        {mask && comparing ? <p className="text-[11px] text-muted-foreground">The region decides what is taken; the comparison colors the grid.</p> : null}
        <HeatGrid
          rows={view.blocks.map((block) => ({ id: block.id, label: block.label }))}
          columns={view.elements.map((element) => ({ id: element.id, label: element.label }))}
          value={(block, element) => {
            if (!(view.applicable[block] ?? []).includes(element)) return null
            const cell = cells.cells[block]?.[element]
            return cell ? cellValue(cell) : null
          }}
          scale={comparing ? 'diverging' : 'magnitude'}
          normalize={(v) => v / gridMax}
          format={(v) => `×${(comparing ? 2 ** v : v).toFixed(2)}`}
          selected={selection.block && selection.element ? { row: selection.block, col: selection.element } : null}
          onCell={(block, element) => setSelection((now) => now.block === block && now.element === element ? NO_SELECTION : { block, element })}
        />
      </div>

      <div className="space-y-1.5">
        <h4 className="text-small font-medium">Where each block works</h4>
        <BlockMaps maps={maps} header={header} view={view} bucket={bucket} selected={selection.block} onSelect={(block) => setSelection(block ? { block, element: null } : NO_SELECTION)} />
      </div>

      {mask && attribution ? <div className="space-y-2 rounded-lg border border-border bg-card p-3" data-merge="region">
        <h4 className="text-small font-medium">Blocks that do "{regionName}"</h4>
        <ul className="space-y-1">
          {ranked.map(([block, stats]) => {
            const total = Math.max(1e-9, stats.inside + stats.outside)
            const topCells = Object.entries(attribution.cells[block] ?? {}).sort((a, b) => b[1].share - a[1].share).slice(0, 3)
            return <li key={block}>
              <button type="button" onClick={() => setSelection({ block, element: null })} className={cn('grid w-full grid-cols-[5.5rem_minmax(0,1fr)_3rem] items-center gap-2 rounded px-1 py-0.5 text-left text-small transition-colors duration-150 hover:bg-muted', selection.block === block && 'bg-muted')}
                title={`${label(block)}: ${formatPercent(stats.share)} of its work is inside the region`}>
                <span className="truncate font-mono text-[11px]">{label(block)}</span>
                <span className="flex h-2 overflow-hidden rounded-full bg-muted" aria-hidden>
                  <span className="bg-primary" style={{ width: `${(stats.inside / total) * 100}%` }} />
                  <span className="bg-muted-foreground/30" style={{ width: `${(stats.outside / total) * 100}%` }} />
                </span>
                <span className="text-right tabular-nums">{formatPercent(stats.share)}</span>
              </button>
              {selection.block === block && topCells.length ? <p className="pl-[6.25rem] text-[11px] text-muted-foreground">mostly {topCells.map(([element, cell]) => `${elementLabel(element)} ${formatPercent(cell.share)}`).join(', ')}</p> : null}
            </li>
          })}
        </ul>
        <p className="text-[11px] text-muted-foreground"><span className="mr-1 inline-block size-2 rounded-full bg-primary align-middle" />inside the region <span className="mx-1 inline-block size-2 rounded-full bg-muted-foreground/30 align-middle" />outside</p>
      </div> : null}

      <div className="space-y-3 rounded-lg border border-primary/30 bg-primary/5 p-3" data-merge="take-weights">
        <h4 className="flex items-center gap-1.5 text-small font-medium"><Download className="size-3.5" />Take these weights</h4>
        <div className="grid grid-cols-3 gap-3 text-small">
          <label className="space-y-1"><span className="flex justify-between text-muted-foreground">Cells<span className="tabular-nums text-foreground">{top}</span></span>
            <input type="range" min={1} max={120} step={1} value={top} onChange={(event) => { setTop(Number(event.target.value)); setTaken(false) }} className="w-full accent-primary" aria-label="How many cells to take" /></label>
          <label className="space-y-1"><span className="flex justify-between text-muted-foreground">Value<span className="tabular-nums text-foreground">{value.toFixed(2)}</span></span>
            <input type="range" min={0} max={1} step={0.05} value={value} onChange={(event) => { setValue(Number(event.target.value)); setTaken(false) }} className="w-full accent-primary" aria-label="Weight of the taken cells" /></label>
          <label className="space-y-1"><span className="flex justify-between text-muted-foreground">Rest<span className="tabular-nums text-foreground">{rest.toFixed(2)}</span></span>
            <input type="range" min={0} max={1} step={0.05} value={rest} onChange={(event) => { setRest(Number(event.target.value)); setTaken(false) }} className="w-full accent-primary" aria-label="Weight of everything else" /></label>
        </div>
        <div className="flex h-8 items-end gap-px" role="img" aria-label="The weights this takes, block by block">
          {view.blocks.map((block) => {
            const average = blockAverage(view, weights, block.id)
            return <span key={block.id} title={`${block.label}: ${average.toFixed(2)}`} className="flex-1 rounded-t-sm bg-primary/80" style={{ height: `${Math.max(6, (average / strongest) * 100)}%`, opacity: average > rest + 1e-6 ? 1 : 0.3 }} />
          })}
        </div>
        <p className="text-small text-muted-foreground">{explain({ source: sourceName, region: regionName, baseline: comparing ? baselineName : null, picked, value, rest, where: takeWhere })}</p>
        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" disabled={!takeWhere || !picked} onClick={() => { onTakeWeights(weights); setTaken(true) }}>Take these weights from {sourceName}</Button>
          <Button size="sm" variant="outline" onClick={() => onShowOnMatrix(mask?.id ?? null, comparing ? chosen?.render.id ?? null : null)}><Table2 className="size-3.5" />Show on the weight matrix</Button>
          {taken ? <span className="text-small text-emerald-600 dark:text-emerald-400">Taken. Ctrl+Z undoes it.</span> : null}
        </div>
      </div>
    </section>
  </div>
}
