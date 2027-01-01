import { useMemo } from 'react'
import { Tip } from '~/components/ui/tooltip'
import { heatColor, SourceBadge } from '../theme'

/**
 * Members against members: a square of cosine similarities, the diagonal 1. Cosines between fine-tunes of one base are all very
 * near 1, so the colors are stretched between the smallest off-diagonal value and 1; the numbers in the cells are exact.
 */
export function SimilarityMatrix({ members, values, label }: { members: string[]; values: number[][]; label: string }) {
  const low = useMemo(() => {
    let lo = 1
    values.forEach((row, i) => row.forEach((v, j) => { if (i !== j && Number.isFinite(v)) lo = Math.min(lo, v) }))
    return lo >= 1 ? 0 : lo
  }, [values])
  const stretch = (v: number) => Math.max(0, Math.min(1, (v - low) / Math.max(1e-9, 1 - low)))
  const digits = low > 0.99 ? 5 : low > 0.9 ? 4 : 3
  return <figure className="inline-block max-w-full" aria-label={label}>
    <div className="grid items-center gap-1" style={{ gridTemplateColumns: `1.75rem repeat(${members.length}, minmax(3.25rem, 4.5rem))` }}>
      <span />
      {members.map((member) => <span key={member} className="flex justify-center"><SourceBadge id={member} size="sm" /></span>)}
      {members.map((row, i) => <div key={row} className="contents">
        <span className="flex justify-center"><SourceBadge id={row} size="sm" /></span>
        {members.map((col, j) => {
          const v = values[i]?.[j]
          const ok = v !== undefined && Number.isFinite(v)
          return <Tip key={col} label={ok ? `${row} · ${col}: ${label} ${v.toFixed(6)}` : `${row} · ${col}: not measured`}>
            <span className="flex h-9 items-center justify-center rounded-md border border-border/60 text-[11px] font-medium tabular-nums transition-transform duration-150 hover:scale-105"
              style={{ background: ok ? heatColor(i === j ? 1 : stretch(v), 'unit') : undefined }}>{ok ? v.toFixed(digits) : 'n/a'}</span>
          </Tip>
        })}
      </div>)}
    </div>
    <figcaption className="mt-1.5 text-[10px] text-muted-foreground">{label} · colors stretched from {low.toFixed(digits)} to 1</figcaption>
  </figure>
}
