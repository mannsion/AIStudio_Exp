import { cn } from '~/lib/utils'

export type BarItem = { key: string; label: string; color: string; value: number; detail?: string }

/** Ranked horizontal bars in the LoRA colors; with `checked` each row has a checkbox, and a click on the label selects it. */
export function RankedBars({ items, checked, onCheck, active, onActivate }: {
  items: readonly BarItem[]; checked?: ReadonlySet<string>; onCheck?: (key: string, on: boolean) => void; active?: string | null; onActivate?: (key: string) => void
}) {
  const max = items.reduce((top, item) => Math.max(top, item.value), 1e-9)
  return <ul className="space-y-0.5">
    {items.map((item) => <li key={item.key} className={cn('flex items-center gap-2 rounded px-1 py-0.5 text-small', active === item.key && 'bg-accent')}>
      {onCheck ? <input type="checkbox" aria-label={`Use ${item.label}`} checked={checked?.has(item.key) ?? false} onChange={(event) => onCheck(item.key, event.target.checked)} className="size-3.5 shrink-0" /> : null}
      <button type="button" onClick={() => onActivate?.(item.key)} className="w-32 shrink-0 truncate text-left font-mono text-[11px]" title={item.label}>{item.label}</button>
      <span className="h-3 min-w-0 flex-1 rounded-sm bg-muted"><span className="block h-full rounded-sm" style={{ width: `${Math.max(2, (item.value / max) * 100)}%`, background: item.color }} /></span>
      <span className="w-40 shrink-0 truncate text-right text-[10px] text-muted-foreground tabular-nums" title={item.detail}>{item.detail ?? item.value.toFixed(3)}</span>
    </li>)}
  </ul>
}
