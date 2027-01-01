import { useState } from 'react'
import { ChartTip, niceTicks, useBoxWidth } from './line-chart'

type Bar = { id: string; label: string; parts: { id: string; value: number; color: string; label: string }[]; marker?: number }

/**
 * One column per bar, its parts stacked (positive parts upward from zero, negative downward), an optional marker per bar drawn
 * as a diamond joined by a line (the R² of a decomposition, on the same axis). Hover a bar for every part's exact value.
 */
export function StackedBars({ bars, height = 240, format = (v) => v.toFixed(2), markerLabel = 'Explained' }: {
  bars: Bar[]
  height?: number
  format?: (v: number) => string
  markerLabel?: string
}) {
  const [box, width] = useBoxWidth()
  const [hover, setHover] = useState<{ index: number; y: number } | null>(null)
  const margin = { left: 40, right: 10, top: 10, bottom: 34 }
  const plotW = Math.max(40, width - margin.left - margin.right), plotH = Math.max(40, height - margin.top - margin.bottom)
  const totals = bars.map((bar) => ({
    up: bar.parts.reduce((sum, p) => sum + Math.max(0, p.value), 0),
    down: bar.parts.reduce((sum, p) => sum + Math.min(0, p.value), 0),
  }))
  const yMax = Math.max(0.01, ...totals.map((t) => t.up), ...bars.map((b) => b.marker ?? 0)) * 1.06
  const yMin = Math.min(0, ...totals.map((t) => t.down)) * 1.06
  const sy = (y: number) => margin.top + (1 - (y - yMin) / (yMax - yMin)) * plotH
  const step = plotW / Math.max(1, bars.length)
  const barW = Math.max(3, Math.min(34, step * 0.7))
  const cx = (index: number) => margin.left + step * (index + 0.5)
  const labelEvery = Math.max(1, Math.ceil(24 / step))
  const markerPoints = bars.map((bar, index) => bar.marker === undefined ? null : `${cx(index)},${sy(bar.marker)}`).filter(Boolean).join(' ')
  const active = hover ? bars[hover.index] : null

  return <div ref={box} className="relative w-full" style={{ height }}>
    <svg width={width} height={height} role="img" aria-label="Stacked bars" className="block select-none" onPointerLeave={() => setHover(null)}>
      {niceTicks(yMin, yMax, Math.max(2, Math.floor(plotH / 38))).map((tick) => <g key={tick}>
        <line x1={margin.left} x2={margin.left + plotW} y1={sy(tick)} y2={sy(tick)} className={tick === 0 ? 'stroke-border' : 'stroke-border/50'} strokeDasharray={tick === 0 ? undefined : '2 3'} />
        <text x={margin.left - 6} y={sy(tick) + 3} textAnchor="end" className="fill-muted-foreground text-[10px] tabular-nums">{format(tick)}</text>
      </g>)}
      {bars.map((bar, index) => {
        let up = 0, down = 0
        return <g key={bar.id} onPointerMove={(event) => setHover({ index, y: event.nativeEvent.offsetY })} opacity={hover && hover.index !== index ? 0.55 : 1} className="transition-opacity duration-150">
          <rect x={cx(index) - step / 2} y={margin.top} width={step} height={plotH} fill="transparent" />
          {bar.parts.map((part) => {
            const from = part.value >= 0 ? up : down
            const to = from + part.value
            if (part.value >= 0) up = to; else down = to
            return <rect key={part.id} x={cx(index) - barW / 2} y={Math.min(sy(from), sy(to))} width={barW} height={Math.max(0.5, Math.abs(sy(from) - sy(to)))} fill={part.color} rx={1.5} />
          })}
          {index % labelEvery === 0 ? <text x={cx(index)} y={height - 18} textAnchor="middle" className="fill-muted-foreground text-[10px]">{bar.label}</text> : null}
        </g>
      })}
      {markerPoints ? <polyline points={markerPoints} fill="none" className="stroke-foreground/70" strokeWidth={1.25} strokeDasharray="3 3" /> : null}
      {bars.map((bar, index) => bar.marker === undefined ? null
        : <path key={bar.id} d={`M${cx(index)} ${sy(bar.marker) - 4}l4 4l-4 4l-4 -4z`} className="fill-background stroke-foreground" strokeWidth={1.25} />)}
    </svg>
    {hover && active ? <ChartTip x={cx(hover.index)} y={hover.y} width={width}>
      <div className="mb-0.5 font-medium">{active.label}</div>
      {active.parts.map((part) => <div key={part.id} className="flex items-center gap-1.5 tabular-nums">
        <span className="size-2 rounded-sm" style={{ background: part.color }} /><span>{part.label}</span><span className="ml-auto pl-3 font-medium">{format(part.value)}</span>
      </div>)}
      {active.marker !== undefined ? <div className="mt-0.5 flex items-center gap-1.5 border-t border-border pt-0.5 tabular-nums"><span>{markerLabel}</span><span className="ml-auto pl-3 font-medium">{format(active.marker)}</span></div> : null}
    </ChartTip> : null}
  </div>
}
