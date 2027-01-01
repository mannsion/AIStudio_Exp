import { ChevronDown, ChevronUp } from 'lucide-react'
import type { Fit, ModelSummary } from '../../../core/src/types.ts'
import { formatBytes } from '../lib/format.ts'
import { cn } from '../lib/utils.ts'
import { FamilyBadge } from './family-badge.tsx'
import { KindBadge } from './kind-badge.tsx'
import { PrecisionBadge } from './precision-badge.tsx'
import { TargetFit } from './target-fit.tsx'

export type LibrarySortKey = 'name' | 'kind' | 'family' | 'size' | 'precision' | 'updatedAt'

const COLUMNS: { key: LibrarySortKey; label: string; className?: string }[] = [
  { key: 'name', label: 'Name' },
  { key: 'kind', label: 'Kind' },
  { key: 'family', label: 'Family' },
  { key: 'size', label: 'Size', className: 'text-right' },
  { key: 'precision', label: 'Precision' },
]

export type LibraryTableProps = {
  items: ModelSummary[]
  sort?: LibrarySortKey
  sortDirection?: 'asc' | 'desc'
  onSortChange?: (key: LibrarySortKey) => void
  /** fit of each row against whichever one target the host has selected to check against */
  fits?: Record<string, Fit>
  onSelect?: (id: string) => void
  /** the row last opened (marked, so coming back shows where you were) */
  highlightedId?: string
  className?: string
}

export function LibraryTable({ items, sort, sortDirection = 'asc', onSortChange, fits, onSelect, highlightedId, className }: LibraryTableProps) {
  return (
    <div className={cn('overflow-x-auto rounded-md border border-border', className)}>
      <table className="w-full text-ui">
        <thead className="bg-muted/60 text-small text-muted-foreground">
          <tr>
            {COLUMNS.map((column) => (
              <th key={column.key} className={cn('px-2.5 py-1.5 text-left font-medium', column.className)}>
                <button
                  type="button"
                  onClick={() => onSortChange?.(column.key)}
                  className={cn('inline-flex items-center gap-1', onSortChange && 'cursor-pointer hover:text-foreground')}
                >
                  {column.label}
                  {sort === column.key && (sortDirection === 'asc' ? <ChevronUp className="size-3" /> : <ChevronDown className="size-3" />)}
                </button>
              </th>
            ))}
            {fits && <th className="px-2.5 py-1.5 text-left font-medium">Fit</th>}
          </tr>
        </thead>
        <tbody className="divide-y divide-border">
          {items.map((item) => (
            <tr
              key={item.id}
              onClick={() => onSelect?.(item.id)}
              className={cn(onSelect && 'cursor-pointer hover:bg-accent/50', item.id === highlightedId && 'bg-accent/60')}
            >
              <td className="max-w-64 truncate px-2.5 py-1.5 font-medium" title={item.name}>
                {item.name}{item.version && <span className="ml-1.5 font-normal text-muted-foreground">{item.version}</span>}
              </td>
              <td className="px-2.5 py-1.5"><KindBadge kind={item.kind} /></td>
              <td className="px-2.5 py-1.5">{item.family ? <FamilyBadge family={item.family} /> : <span className="text-muted-foreground">—</span>}</td>
              <td className="px-2.5 py-1.5 text-right text-muted-foreground">{formatBytes(item.size)}</td>
              <td className="px-2.5 py-1.5"><PrecisionBadge precision={item.precision} /></td>
              {fits && (
                <td className="px-2.5 py-1.5">
                  {fits[item.id] ? <TargetFit fit={fits[item.id]} /> : <span className="text-muted-foreground">—</span>}
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
      {items.length === 0 && <p className="p-4 text-center text-small text-muted-foreground">No models match these filters.</p>}
    </div>
  )
}
