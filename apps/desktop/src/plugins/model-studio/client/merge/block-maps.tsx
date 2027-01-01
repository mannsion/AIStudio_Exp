import { useEffect, useMemo, useRef } from 'react'
import { cn } from '~/lib/utils'
import type { MergeTraceHeader } from '~/plugins/model-studio/contracts/merge'
import { relativeMap, selectionModules, type decodeTrace } from '~/plugins/model-studio/domain/merge/trace'
import { heat, stretch } from '../graphs/levels'
import type { MergeView } from './hooks'

/**
 * Where each block works on the picture. A trace's maps are grid × grid per module and step bucket; these helpers pick the
 * maps of a block, an element or the whole model (each module against its own average, `relativeMap`), average the step
 * buckets asked for, and draw them as heat. The tiles of `BlockMaps` share one scale, so a block that spends its work on the
 * face looks hotter there than one that works evenly everywhere.
 */

/** What `decodeTrace` returns: the trace's float maps, module after module, bucket after bucket. */
export type DecodedMaps = ReturnType<typeof decodeTrace>
/** A block, optionally narrowed to one element; both null = the whole model. */
export type Selection = { block: string | null; element: string | null }
export const NO_SELECTION: Selection = { block: null, element: null }

/** Where a selection works on the picture (its leaf modules' maps, each against its own average), or null when nothing in it has a map. */
export function selectionMap(maps: DecodedMaps, header: MergeTraceHeader, view: MergeView, selection: Selection, bucket: number | null): Float32Array | null {
  return relativeMap(maps, selectionModules(view, header, selection), bucket)
}

/** A grid of numbers as heat. `scale` is the value drawn as the hottest (null stretches this map alone); `opacity` fades it over a picture. */
export function MapCanvas({ values, grid, scale = null, opacity = 1, floor = 0, className, label }: {
  values: ArrayLike<number> | null; grid: number; scale?: number | null; opacity?: number; floor?: number; className?: string; label?: string
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const context = canvas.current?.getContext('2d')
    if (!context || !values) return
    const level = scale === null ? stretch(values) : (value: number) => Math.min(1, Math.max(0, value / Math.max(1e-12, scale)))
    const image = context.createImageData(grid, grid)
    for (let i = 0; i < grid * grid; i++) {
      const t = level(values[i] ?? 0)
      const [r, g, b] = heat(t)
      image.data[i * 4] = r; image.data[i * 4 + 1] = g; image.data[i * 4 + 2] = b
      // faint where it works little, so the hot spots read over the picture; `floor` keeps a flat tile visible alone
      image.data[i * 4 + 3] = Math.round(255 * opacity * Math.max(floor, 0.12 + 0.88 * t))
    }
    context.putImageData(image, 0, 0)
  }, [values, grid, scale, opacity, floor])
  return <canvas ref={canvas} width={grid} height={grid} role="img" aria-label={label} className={className} style={{ imageRendering: 'auto' }} />
}

const quantile = (values: number[], q: number) => {
  if (!values.length) return 0
  const sorted = Float32Array.from(values).sort()
  return sorted[Math.min(sorted.length - 1, Math.round(q * (sorted.length - 1)))]
}

/** Small multiples: one tile per block showing where that block works on the picture. Click a tile to follow that block everywhere. */
export function BlockMaps({ maps, header, view, bucket, selected, onSelect }: {
  maps: DecodedMaps; header: MergeTraceHeader; view: MergeView; bucket: number | null; selected: string | null; onSelect(block: string | null): void
}) {
  const tiles = useMemo(() => view.blocks.map((block) => ({ block, map: selectionMap(maps, header, view, { block: block.id, element: null }, bucket) })), [maps, header, view, bucket])
  // one shared scale: the 98th percentile of every pixel of every block
  const scale = useMemo(() => quantile(tiles.flatMap((tile) => (tile.map ? Array.from(tile.map) : [])), 0.98), [tiles])
  const aspect = header.width && header.height ? header.width / header.height : 1
  if (!tiles.some((tile) => tile.map)) return <p className="rounded-lg border border-dashed border-border px-3 py-2 text-small text-muted-foreground">This model's blocks could not be placed on the picture; the heat grid above still shows how hard each works.</p>
  return <div className="grid gap-1.5" style={{ gridTemplateColumns: 'repeat(auto-fill, minmax(72px, 1fr))' }} data-merge="block-maps">
    {tiles.map(({ block, map }) => {
      const active = selected === block.id
      return <button key={block.id} type="button" disabled={!map} onClick={() => onSelect(active ? null : block.id)} aria-pressed={active} title={`${block.label}: ${map ? 'where it works' : 'no map'}`}
        className={cn('group flex flex-col gap-0.5 rounded-md border bg-card p-1 text-left transition-colors duration-150 disabled:opacity-40', active ? 'border-primary ring-1 ring-primary/40' : 'border-border hover:border-foreground/30')}>
        <div className="w-full overflow-hidden rounded-sm bg-black" style={{ aspectRatio: String(aspect) }}>
          {map ? <MapCanvas values={map} grid={header.grid} scale={scale} floor={1} className="size-full" label={`${block.label} map`} /> : null}
        </div>
        <span className={cn('truncate font-mono text-[10px]', active ? 'text-primary' : 'text-muted-foreground')}>{block.label}</span>
      </button>
    })}
  </div>
}
