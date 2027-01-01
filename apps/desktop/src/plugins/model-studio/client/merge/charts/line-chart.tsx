import { type ReactNode, useEffect, useMemo, useRef, useState } from 'react'
import { cn } from '~/lib/utils'

export type LineSeries = { id: string; label: string; color: string; points: { x: number; y: number }[] }

/** A tooltip card that follows a point inside a `relative` chart box; it flips to the left of the point near the right edge. */
export function ChartTip({ x, y, width, children }: { x: number; y: number; width: number; children: ReactNode }) {
  const flip = x > width * 0.6
  return <div className="pointer-events-none absolute z-10 max-w-64 rounded-md border border-border bg-popover px-2 py-1.5 text-[11px] text-popover-foreground shadow-md"
    style={{ left: flip ? undefined : x + 12, right: flip ? width - x + 12 : undefined, top: Math.max(0, y - 8) }}>{children}</div>
}

/** The width of an element, tracked (charts draw to the pixel at the width they are given). */
export function useBoxWidth(fallback = 640): [React.RefObject<HTMLDivElement | null>, number] {
  const ref = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(fallback)
  useEffect(() => {
    const node = ref.current
    if (!node || typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(() => setWidth(Math.max(160, Math.round(node.clientWidth))))
    observer.observe(node)
    setWidth(Math.max(160, Math.round(node.clientWidth)))
    return () => observer.disconnect()
  }, [])
  return [ref, width]
}

/** Round tick values covering [min, max]. */
export function niceTicks(min: number, max: number, count = 5): number[] {
  if (!(max > min)) return [min]
  const raw = (max - min) / Math.max(1, count)
  const magnitude = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * magnitude).find((s) => s >= raw) ?? raw
  const ticks: number[] = []
  for (let value = Math.ceil(min / step) * step; value <= max + step * 1e-9; value += step) ticks.push(Math.round(value / step) * step)
  return ticks
}

const defaultFormat = (y: number) => (Math.abs(y) >= 100 ? y.toFixed(0) : Math.abs(y) >= 1 ? y.toFixed(2) : y.toFixed(3))

/**
 * Lines over a shared numeric x axis (blocks by position, trials by number): dots on every point, optional shaded bands (the
 * architecture's Input / Middle / Late groups), gridlines, labelled ticks and a hover crosshair whose card lists every series at
 * the nearest x with its exact value.
 */
export function LineChart({ series, xTicks, bands, yLabel, height = 220, format = defaultFormat }: {
  series: LineSeries[]
  xTicks?: { x: number; label: string }[]
  bands?: { from: number; to: number; label: string }[]
  yLabel?: string
  height?: number
  format?: (y: number) => string
}) {
  const [box, width] = useBoxWidth()
  const [hover, setHover] = useState<{ x: number; px: number; py: number } | null>(null)
  const margin = { left: 46, right: 12, top: bands?.length ? 22 : 10, bottom: 26 }
  const plot = { w: Math.max(40, width - margin.left - margin.right), h: Math.max(40, height - margin.top - margin.bottom) }

  const { xMin, xMax, yMin, yMax, xs } = useMemo(() => {
    const all = series.flatMap((item) => item.points)
    const xValues = [...new Set(all.map((p) => p.x))].sort((a, b) => a - b)
    let x0 = xValues[0] ?? 0, x1 = xValues[xValues.length - 1] ?? 1
    if (x1 === x0) { x0 -= 0.5; x1 += 0.5 }
    let y0 = Math.min(0, ...all.map((p) => p.y)), y1 = Math.max(0, ...all.map((p) => p.y))
    if (y1 === y0) y1 = y0 + 1
    const pad = (y1 - y0) * 0.06
    return { xMin: x0, xMax: x1, yMin: y0 < 0 ? y0 - pad : 0, yMax: y1 + pad, xs: xValues }
  }, [series])
  const sx = (x: number) => margin.left + ((x - xMin) / (xMax - xMin)) * plot.w
  const sy = (y: number) => margin.top + (1 - (y - yMin) / (yMax - yMin)) * plot.h
  const yTicks = niceTicks(yMin, yMax, Math.max(2, Math.floor(plot.h / 38)))
  const dots = xs.length <= 60

  const onMove = (event: React.PointerEvent<SVGSVGElement>) => {
    if (!xs.length) return
    const rect = event.currentTarget.getBoundingClientRect()
    const px = event.clientX - rect.left
    const x = xMin + ((px - margin.left) / plot.w) * (xMax - xMin)
    const nearest = xs.reduce((best, value) => Math.abs(value - x) < Math.abs(best - x) ? value : best, xs[0]!)
    setHover({ x: nearest, px: sx(nearest), py: event.clientY - rect.top })
  }
  const rows = hover ? series.map((item) => ({ item, point: item.points.find((p) => p.x === hover.x) })).filter((row) => row.point) : []
  const hoverLabel = hover ? xTicks?.find((tick) => tick.x === hover.x)?.label ?? String(hover.x) : ''

  return <div ref={box} className="relative w-full" style={{ height }}>
    <svg width={width} height={height} role="img" aria-label={yLabel ?? 'Line chart'} onPointerMove={onMove} onPointerLeave={() => setHover(null)} className="block touch-none select-none">
      {bands?.map((band, index) => {
        const x0 = sx(band.from - 0.5), x1 = sx(band.to + 0.5)
        return <g key={band.label + index}>
          <rect x={x0} y={margin.top} width={Math.max(0, x1 - x0)} height={plot.h} className={index % 2 ? 'fill-muted/30' : 'fill-muted/60'} />
          <text x={(x0 + x1) / 2} y={margin.top - 8} textAnchor="middle" className="fill-muted-foreground text-[10px]">{band.label}</text>
        </g>
      })}
      {yTicks.map((tick) => <g key={tick}>
        <line x1={margin.left} x2={margin.left + plot.w} y1={sy(tick)} y2={sy(tick)} className={tick === 0 ? 'stroke-border' : 'stroke-border/50'} strokeDasharray={tick === 0 ? undefined : '2 3'} />
        <text x={margin.left - 6} y={sy(tick) + 3} textAnchor="end" className="fill-muted-foreground text-[10px] tabular-nums">{format(tick)}</text>
      </g>)}
      {yLabel ? <text transform={`translate(11 ${margin.top + plot.h / 2}) rotate(-90)`} textAnchor="middle" className="fill-muted-foreground text-[10px]">{yLabel}</text> : null}
      {xTicks?.map((tick) => <text key={tick.x} x={sx(tick.x)} y={height - 8} textAnchor="middle" className="fill-muted-foreground text-[10px]">{tick.label}</text>)}
      {series.map((item) => {
        const points = [...item.points].sort((a, b) => a.x - b.x)
        return <g key={item.id}>
          <polyline fill="none" stroke={item.color} strokeWidth={1.75} strokeLinejoin="round" strokeLinecap="round" points={points.map((p) => `${sx(p.x)},${sy(p.y)}`).join(' ')} />
          {dots ? points.map((p) => <circle key={p.x} cx={sx(p.x)} cy={sy(p.y)} r={hover?.x === p.x ? 4 : 2.25} fill={item.color} className="stroke-background" strokeWidth={1} />) : null}
        </g>
      })}
      {hover ? <line x1={hover.px} x2={hover.px} y1={margin.top} y2={margin.top + plot.h} className="stroke-foreground/30" /> : null}
    </svg>
    {hover && rows.length ? <ChartTip x={hover.px} y={hover.py} width={width}>
      <div className="mb-0.5 font-medium">{hoverLabel}</div>
      {rows.map(({ item, point }) => <div key={item.id} className="flex items-center gap-1.5 tabular-nums">
        <span className="size-2 rounded-sm" style={{ background: item.color }} /><span className="min-w-0 truncate">{item.label}</span><span className={cn('ml-auto pl-3 font-medium')}>{format(point!.y)}</span>
      </div>)}
    </ChartTip> : null}
  </div>
}
