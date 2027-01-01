import { useMemo, useState } from 'react'
import { heatColor } from '../theme'
import { ChartTip, useBoxWidth } from './line-chart'

type HeatScale = 'alpha' | 'magnitude' | 'diverging' | 'unit'

const LABEL_W = 92
const CELL_H = 20
const HEAD_H = 14

/**
 * A rows × columns grid of colored cells (blocks across, elements down): the color is `heatColor(normalize(value), scale)`,
 * `normalize` mapping a raw value to the scale's range (default: value / the grid's largest magnitude). Columns that share a
 * `group` (a band) sit under one label with a gap between groups. Every cell has a tooltip with the exact number; a cell with no
 * value (null) is a dashed outline. Beneath it, a legend ramp runs from the smallest to the largest value.
 */
export function HeatGrid({ rows, columns, value, scale, format = (v) => v.toFixed(3), normalize, onCell, selected, unit }: {
  rows: { id: string; label: string }[]
  columns: { id: string; label: string; group?: string }[]
  value: (row: string, col: string) => number | null
  scale: HeatScale
  format?: (v: number) => string
  normalize?: (v: number) => number
  onCell?: (row: string, col: string) => void
  selected?: { row: string; col: string } | null
  /** what the legend names ("rel Δ") */
  unit?: string
}) {
  const [box, width] = useBoxWidth()
  const [hover, setHover] = useState<{ row: string; col: string; x: number; y: number } | null>(null)
  const gap = 6
  const groups = useMemo(() => {
    const out: { label: string; from: number; to: number }[] = []
    columns.forEach((col, index) => {
      const last = out[out.length - 1]
      if (last && last.label === (col.group ?? '')) last.to = index
      else out.push({ label: col.group ?? '', from: index, to: index })
    })
    return out
  }, [columns])
  const grouped = groups.length > 1 || Boolean(groups[0]?.label)
  const colX = (index: number) => {
    const before = groups.findIndex((g) => index >= g.from && index <= g.to)
    return index * cell + Math.max(0, before) * (grouped ? gap : 0)
  }
  const gaps = grouped ? (groups.length - 1) * gap : 0
  const cell = Math.max(10, Math.min(34, Math.floor((width - LABEL_W - 8 - gaps) / Math.max(1, columns.length))))
  const headH = grouped ? HEAD_H + 6 : 0
  const gridW = columns.length * cell + gaps
  const height = headH + rows.length * CELL_H + 4

  const stats = useMemo(() => {
    let lo = Infinity, hi = -Infinity, peak = 0
    for (const row of rows) for (const col of columns) {
      const v = value(row.id, col.id)
      if (v === null || !Number.isFinite(v)) continue
      lo = Math.min(lo, v); hi = Math.max(hi, v); peak = Math.max(peak, Math.abs(v))
    }
    return { lo: Number.isFinite(lo) ? lo : 0, hi: Number.isFinite(hi) ? hi : 0, peak: peak || 1 }
  }, [rows, columns, value])
  const norm = normalize ?? ((v: number) => v / stats.peak)
  const ramp = Array.from({ length: 9 }, (_, i) => {
    const t = i / 8
    const raw = stats.lo + (stats.hi - stats.lo) * t
    return heatColor(norm(scale === 'diverging' ? (t - 0.5) * 2 * stats.peak : raw), scale)
  })
  const hovered = hover ? value(hover.row, hover.col) : null

  return <div ref={box} className="relative w-full">
    <svg width={Math.min(width, LABEL_W + gridW + 8)} height={height} role="img" aria-label={unit ?? 'Heat grid'} className="block select-none">
      {groups.map((g) => grouped && g.label ? <text key={g.label + g.from} x={LABEL_W + colX(g.from) + ((g.to - g.from + 1) * cell) / 2} y={HEAD_H - 3} textAnchor="middle" className="fill-muted-foreground text-[10px]">{g.label}</text> : null)}
      {rows.map((row, r) => <g key={row.id}>
        <text x={LABEL_W - 6} y={headH + r * CELL_H + CELL_H / 2 + 3} textAnchor="end" className="fill-muted-foreground text-[10px]">{row.label}</text>
        {columns.map((col, c) => {
          const v = value(row.id, col.id)
          const x = LABEL_W + colX(c), y = headH + r * CELL_H
          const active = selected?.row === row.id && selected.col === col.id
          const props = {
            onPointerEnter: () => setHover({ row: row.id, col: col.id, x: x + cell, y }),
            onPointerLeave: () => setHover(null),
            onClick: onCell ? () => onCell(row.id, col.id) : undefined,
          }
          const pointer = onCell ? ' cursor-pointer' : ''
          return v === null || !Number.isFinite(v)
            ? <rect key={col.id} x={x + 0.5} y={y + 0.5} width={cell - 1} height={CELL_H - 1} rx={2} fill="none" className={`stroke-border${pointer}`} strokeDasharray="2 2" {...props} />
            : <rect key={col.id} x={x + 0.5} y={y + 0.5} width={cell - 1} height={CELL_H - 1} rx={2} fill={heatColor(norm(v), scale)}
              className={`${active ? 'stroke-foreground' : hover?.row === row.id && hover.col === col.id ? 'stroke-foreground/60' : 'stroke-transparent'}${pointer}`} strokeWidth={active ? 1.5 : 1}
              {...props} />
        })}
      </g>)}
    </svg>
    {hover && hovered !== null && Number.isFinite(hovered) ? <ChartTip x={Math.min(hover.x, width)} y={hover.y + HEAD_H} width={width}>
      <div className="font-medium">{columns.find((c) => c.id === hover.col)?.label} · {rows.find((r) => r.id === hover.row)?.label}</div>
      <div className="tabular-nums">{unit ? `${unit} ` : ''}{format(hovered)}</div>
    </ChartTip> : null}
    <div className="mt-1.5 flex items-center gap-2 pl-[92px] text-[10px] text-muted-foreground tabular-nums">
      <span>{format(stats.lo)}</span>
      <span className="h-2 w-40 rounded-full border border-border" style={{ background: `linear-gradient(90deg, ${ramp.join(', ')})` }} />
      <span>{format(stats.hi)}</span>
      {unit ? <span className="ml-1">{unit}</span> : null}
    </div>
  </div>
}
