import { useState } from 'react'

export type ScatterPoint = { key: string; x: number; y: number; color: string; label: string }

/** A small scatter plot (SVG): hover names a point, a click activates it. */
export function Scatter({ points, xLabel, yLabel, active, onActivate }: { points: readonly ScatterPoint[]; xLabel: string; yLabel: string; active?: string | null; onActivate?: (key: string) => void }) {
  const [hover, setHover] = useState<string | null>(null)
  const W = 280, H = 180, PAD = 28
  const xs = points.map((p) => p.x), ys = points.map((p) => p.y)
  const [x0, x1] = [Math.min(0, ...xs), Math.max(1e-9, ...xs)]
  const [y0, y1] = [Math.min(0, ...ys), Math.max(1e-9, ...ys)]
  const px = (x: number) => PAD + ((x - x0) / (x1 - x0 || 1)) * (W - PAD - 6)
  const py = (y: number) => H - PAD - ((y - y0) / (y1 - y0 || 1)) * (H - PAD - 6)
  const shown = points.find((p) => p.key === (hover ?? active))
  return <figure className="space-y-1">
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${yLabel} against ${xLabel}`} className="w-full rounded border border-border bg-muted/30">
      <line x1={PAD} y1={H - PAD} x2={W - 6} y2={H - PAD} stroke="currentColor" strokeOpacity={0.3} />
      <line x1={PAD} y1={6} x2={PAD} y2={H - PAD} stroke="currentColor" strokeOpacity={0.3} />
      {x0 < 0 && x1 > 0 ? <line x1={px(0)} y1={6} x2={px(0)} y2={H - PAD} stroke="currentColor" strokeOpacity={0.15} strokeDasharray="3 3" /> : null}
      {points.map((p) => <circle key={p.key} cx={px(p.x)} cy={py(p.y)} r={p.key === active || p.key === hover ? 5 : 3.5} fill={p.color} fillOpacity={0.8} stroke="white" strokeWidth={p.key === active ? 1.5 : 0}
        onPointerEnter={() => setHover(p.key)} onPointerLeave={() => setHover(null)} onClick={() => onActivate?.(p.key)} className="cursor-pointer" />)}
      <text x={W / 2} y={H - 6} textAnchor="middle" fontSize={9} fill="currentColor" fillOpacity={0.6}>{xLabel}</text>
      <text x={8} y={H / 2} textAnchor="middle" fontSize={9} fill="currentColor" fillOpacity={0.6} transform={`rotate(-90 8 ${H / 2})`}>{yLabel}</text>
    </svg>
    <figcaption className="h-4 truncate text-[10px] text-muted-foreground">{shown ? `${shown.label}: ${shown.x.toFixed(2)}, ${shown.y.toFixed(2)}` : `${points.length} points`}</figcaption>
  </figure>
}
