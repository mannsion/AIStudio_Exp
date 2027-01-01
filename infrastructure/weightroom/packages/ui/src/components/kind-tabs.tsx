import type { Kind, KindInfo } from '../../../core/src/types.ts'
import { cn } from '../lib/utils.ts'
import { KindIcon } from './kind-icon.tsx'

export type KindTabsProps = {
  kinds: KindInfo[]
  /** how many installed models of each kind (kinds with none are left out) */
  counts: Partial<Record<Kind, number>>
  value: Kind | undefined
  onChange: (kind: Kind | undefined) => void
  className?: string
}

/** What's installed, by kind: "All" and one tab per kind that has models, each with its count; wraps onto more rows. */
export function KindTabs({ kinds, counts, value, onChange, className }: KindTabsProps) {
  const total = Object.values(counts).reduce((sum: number, count) => sum + (count ?? 0), 0)
  const present = kinds.filter((kind) => (counts[kind.id] ?? 0) > 0)
  const tab = (key: string, active: boolean, onClick: () => void, label: string, count: number, kind?: Kind) => (
    <button
      key={key}
      type="button"
      role="tab"
      aria-selected={active}
      onClick={onClick}
      className={cn(
        'flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-ui transition-colors',
        active ? 'border-ring bg-accent text-accent-foreground' : 'border-border text-muted-foreground hover:bg-accent/50 hover:text-foreground',
      )}
    >
      {kind && <KindIcon kind={kind} className="size-3.5" />}
      {label}
      <span className="text-small tabular-nums text-muted-foreground">{count}</span>
    </button>
  )
  return (
    <div role="tablist" aria-label="Kinds" className={cn('flex flex-wrap gap-1.5', className)}>
      {tab('all', value === undefined, () => onChange(undefined), 'All', total)}
      {present.map((kind) => tab(kind.id, value === kind.id, () => onChange(kind.id), kind.label, counts[kind.id] ?? 0, kind.id))}
    </div>
  )
}
