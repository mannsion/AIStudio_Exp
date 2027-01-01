import { useQuery } from '@tanstack/react-query'
import { useMemo } from 'react'
import type { MergeExperiment, MergeRender } from '../../contracts/merge'
import type { ArchitectureView } from '../../domain/merge/architectures'
import { decodeTrace, maskGrid, regionAttribution, traceCells, traceContrast, type TraceCells } from '../../domain/merge/trace'
import { mergeTraceHeaderQuery, mergeTraceQuery } from './api-trace'
import type { MatrixOverlay } from './matrix-editor'
import { mergeMaskUrl, useMaskPixels } from './region-tools'

/** The model a render was drawn with, as the matrix's legend names it: a source letter or a candidate's name. */
function drawnWith(experiment: MergeExperiment, render: MergeRender | undefined): string {
  if (!render) return 'a render'
  const column = render.column
  return column.kind === 'source' ? column.id : experiment.candidates.find((item) => item.id === column.id)?.name ?? column.id
}

const grid = (cells: TraceCells, read: (cell: TraceCells['cells'][string][string]) => number) => {
  const values: Record<string, Record<string, number>> = {}
  for (const [block, row] of Object.entries(cells.cells)) for (const [element, cell] of Object.entries(row)) {
    const value = read(cell)
    if (Number.isFinite(value)) (values[block] ??= {})[element] = value
  }
  return values
}

/**
 * The weight matrix's trace overlay (`experiment.view.overlay` with a `trace`, set by the Activations panel's "Show on the
 * weight matrix"): per block × element the trace's ×N against each element's average, against a baseline trace (log2, so ×2
 * and ×½ sit equally far from the middle), or with a mask the share of each cell's work inside that region. Null while it
 * loads, when the view has no trace overlay, or when the trace does not fit the view.
 */
export function useTraceOverlay(experiment: MergeExperiment, renders: readonly MergeRender[], view: ArchitectureView | null): MatrixOverlay | null {
  const overlay = experiment.view.overlay
  const trace = overlay?.trace ?? null
  const mask = trace ? overlay?.mask ?? null : null
  const baseline = trace && !mask ? overlay?.baseline ?? null : null
  const main = useQuery({ ...mergeTraceQuery(experiment.id, trace ?? ''), enabled: Boolean(trace && view) })
  const base = useQuery({ ...mergeTraceHeaderQuery(experiment.id, baseline ?? ''), enabled: Boolean(baseline && view) })
  const pixels = useMaskPixels(trace && mask ? mergeMaskUrl(experiment.id, trace, mask) : null)
  return useMemo((): MatrixOverlay | null => {
    if (!view || !trace || !main.data) return null
    const render = renders.find((item) => item.id === trace)
    const who = drawnWith(experiment, render)
    try {
      if (mask) {
        if (!pixels) return null
        const raster = { width: pixels.width, height: pixels.height, channels: 4, data: new Uint8Array(pixels.data.buffer, pixels.data.byteOffset, pixels.data.byteLength) }
        const region = regionAttribution(view, decodeTrace(main.data.header, main.data.bin), maskGrid(raster, main.data.header.grid), { mask, bucket: null })
        const values: Record<string, Record<string, number>> = {}
        for (const [block, row] of Object.entries(region.cells)) for (const [element, stats] of Object.entries(row)) (values[block] ??= {})[element] = stats.share
        const phrase = render?.masks?.find((item) => item.id === mask)?.phrase || 'the region'
        return { values, scale: 'unit', label: `In "${phrase}" · ${who}`, format: (value) => `${Math.round(value * 100)}%` }
      }
      if (baseline) {
        if (!base.data) return null
        const cells = traceContrast(view, main.data.header, base.data, null)
        return {
          values: grid(cells, (cell) => Math.log2(cell.relative)), scale: 'diverging',
          label: `Activation · ${who} vs ${drawnWith(experiment, renders.find((item) => item.id === baseline))}`, format: (value) => `×${(2 ** value).toFixed(2)}`,
        }
      }
      return { values: grid(traceCells(view, main.data.header, null), (cell) => cell.relative), scale: 'magnitude', label: `Activation · ${who}`, format: (value) => `×${value.toFixed(2)}` }
    } catch {
      return null
    }
  }, [view, trace, mask, baseline, main.data, base.data, pixels, renders, experiment])
}
