import * as Popover from '@radix-ui/react-popover'
import { MemoryStick, Trash2 } from 'lucide-react'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { ago, plural } from '~/lib/format'
import { cn } from '~/lib/utils'
import type { MergeResidency } from '~/plugins/model-studio/contracts/merge'
import { formatBytes, Skeleton } from './theme'

type Entry = MergeResidency['entries'][number]

/** Other experiments' candidates take these colors, the open experiment's the primary one. */
const OTHER = ['#f97316', '#10b981', '#a855f7', '#14b8a6', '#eab308', '#ec4899']

function colorOf(entry: Entry, experiment: string | undefined): string {
  if (!entry.experiment) return 'var(--muted-foreground)'
  if (entry.experiment === experiment) return 'var(--primary)'
  let hash = 0
  for (const char of entry.experiment) hash = (hash * 31 + char.charCodeAt(0)) >>> 0
  return OTHER[hash % OTHER.length]!
}

/** The bar: one segment per resident candidate, sized by its share of the budget, on an empty track. */
function Segments({ residency, experiment, className }: { residency: MergeResidency; experiment: string | undefined; className?: string }) {
  const budget = Math.max(1, residency.budget)
  return <div role="img" aria-label={`${formatBytes(residency.used)} of ${formatBytes(residency.budget)} used`} className={cn('flex h-2 overflow-hidden rounded-full bg-muted', className)}>
    {[...residency.entries].sort((a, b) => b.bytes - a.bytes).map((entry) => <span key={entry.key} className="h-full border-r border-background/70 transition-[width] duration-300 last:border-r-0"
      style={{ width: `${Math.max(1.5, (entry.bytes / budget) * 100)}%`, background: colorOf(entry, experiment) }} />)}
  </div>
}

/**
 * The merge engine's RAM at a glance: one segment per resident candidate (the open experiment's in the primary color, the
 * others' in a color each). The popover lists what is resident, with Drop for one and Drop all; a dropped candidate is merged
 * again from its recipe the next time it is used.
 */
export function RamMeter({ residency, names, experiment, onDrop, onDropAll }: {
  residency: MergeResidency | null | undefined
  /** Candidate names of the open experiment, by id (others show the engine's label). */
  names: Record<string, string>
  /** The open experiment, to tell its candidates from the others'. */
  experiment?: string
  onDrop: (entry: Entry) => void
  onDropAll: () => void
}) {
  if (!residency) return <span data-merge="ram" className="inline-flex h-7 items-center gap-1.5 text-small text-muted-foreground"><MemoryStick className="size-3.5" /><Skeleton className="h-2 w-16 rounded-full" /></span>
  if (!residency.available) {
    return <span data-merge="ram" title="The merge engine (the image engine's ComfyUI) is not running. Merging starts it." className="inline-flex h-7 items-center gap-1.5 rounded-md border border-dashed border-border px-2 text-small text-muted-foreground">
      <MemoryStick className="size-3.5" />Merge engine offline
    </span>
  }
  const share = residency.budget > 0 ? residency.used / residency.budget : 0
  return <Popover.Root>
    <Popover.Trigger asChild>
      <button type="button" aria-label="Merge RAM" data-merge="ram" className="group flex h-7 min-w-0 items-center gap-2 rounded-md border border-border bg-background px-2 text-small transition-colors duration-150 hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring/50 focus-visible:outline-none">
        <MemoryStick className={cn('size-3.5 shrink-0', share > 0.9 ? 'text-destructive' : share > 0.7 ? 'text-amber-500' : 'text-muted-foreground')} />
        <Segments residency={residency} experiment={experiment} className="w-14 @[66rem]/merge:w-20" />
        <span className="tabular-nums">{formatBytes(residency.used)} <span className="text-muted-foreground">/ {formatBytes(residency.budget)}</span></span>
      </button>
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Content align="end" sideOffset={6} className="z-50 w-[min(26rem,calc(100vw-2rem))] rounded-lg border border-border bg-popover p-3 text-popover-foreground shadow-lg">
        <div className="space-y-1">
          <p className="font-serif text-ui font-semibold">Merged candidates in RAM</p>
          <p className="text-small text-muted-foreground">
            {formatBytes(residency.used)} of the {formatBytes(residency.budget)} budget. The machine has {formatBytes(residency.hostAvailable)} free; {formatBytes(residency.reserve)} always stays free.
          </p>
        </div>
        <Segments residency={residency} experiment={experiment} className="mt-2.5 h-2.5" />
        {residency.entries.length
          ? <ul className="mt-3 max-h-64 space-y-0.5 overflow-y-auto">
            {[...residency.entries].sort((a, b) => b.lastUsed - a.lastUsed).map((entry) => <li key={entry.key} className="group/row flex items-center gap-2 rounded px-1.5 py-1 transition-colors hover:bg-accent/50">
              <span aria-hidden className="size-2 shrink-0 rounded-sm" style={{ background: colorOf(entry, experiment) }} />
              <div className="min-w-0 flex-1">
                <p className="truncate text-small font-medium">{entry.candidate && names[entry.candidate] ? names[entry.candidate] : entry.label || entry.tag}</p>
                <p className="text-[10px] text-muted-foreground tabular-nums">{formatBytes(entry.bytes)} · used {ago(entry.lastUsed * 1000)}{entry.experiment && entry.experiment !== experiment ? ' · another experiment' : ''}</p>
              </div>
              {entry.preview === 'int8' ? <Badge tone="accent" title="Held as a quantized INT8 copy for fast test renders">INT8</Badge> : null}
              <Button variant="ghost" size="icon-sm" aria-label="Drop from RAM" disabled={!entry.candidate} onClick={() => onDrop(entry)}><Trash2 className="size-3.5" /></Button>
            </li>)}
          </ul>
          : <p className="mt-3 rounded-md border border-dashed border-border px-3 py-3 text-small text-muted-foreground">Nothing is held. A merge stays here until you save it or the memory is needed.</p>}
        <div className={cn('mt-3 flex items-center justify-between gap-2', !residency.entries.length && 'hidden')}>
          <span className="text-[10px] text-muted-foreground">{plural(residency.entries.length, 'candidate')} resident</span>
          <Button variant="outline" size="xs" onClick={onDropAll}><Trash2 className="size-3" />Drop all</Button>
        </div>
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}
