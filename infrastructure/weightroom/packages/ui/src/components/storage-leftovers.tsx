import { useState } from 'react'
import type { StorageLeftover } from '../../../core/src/storage.ts'
import { formatBytes, formatRelativeTime } from '../lib/format.ts'
import { groupLeftovers } from '../lib/storage.ts'
import { cn } from '../lib/utils.ts'
import { Button } from '../primitives/button.tsx'

const SHOWN = 50

export type StorageLeftoversProps = {
  leftovers: readonly StorageLeftover[]
  selected: ReadonlySet<string>
  onToggle: (paths: readonly string[], on: boolean) => void
  onClean: () => void
  className?: string
}

/** What weightroom left behind that no model needs, by kind; the ones nothing still needs can be selected and cleaned up. */
export function StorageLeftovers({ leftovers, selected, onToggle, onClean, className }: StorageLeftoversProps) {
  const groups = groupLeftovers(leftovers)
  const [expanded, setExpanded] = useState<ReadonlySet<string>>(new Set())
  const chosenBytes = leftovers.filter((item) => selected.has(item.path)).reduce((sum, item) => sum + item.bytes, 0)
  const chosen = leftovers.filter((item) => selected.has(item.path)).length
  return (
    <section className={cn('flex flex-col gap-3', className)}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold">Weightroom's own leftovers</h2>
          <p className="text-small text-muted-foreground">Files weightroom made that no model needs. Pick what to clean up; you confirm before anything is deleted.</p>
        </div>
        <Button variant="outline" disabled={chosen === 0} onClick={onClean}>{chosen ? `Clean up ${chosen} selected… (${formatBytes(chosenBytes)})` : 'Clean up selected…'}</Button>
      </div>
      {groups.length === 0 && <p className="rounded-md border border-dashed border-border px-4 py-6 text-center text-small text-muted-foreground">No leftovers. Everything in the library folder belongs to a model.</p>}
      {groups.map((group) => {
        const removable = group.items.filter((item) => item.removable).map((item) => item.path)
        const all = removable.length > 0 && removable.every((path) => selected.has(path))
        const open = expanded.has(group.kind)
        const rows = open ? group.items : group.items.slice(0, SHOWN)
        return (
          <div key={group.kind} className="rounded-lg border border-border bg-card">
            <div className="flex flex-wrap items-center gap-3 border-b border-border px-3 py-2">
              <input type="checkbox" aria-label={`Select every removable item in ${group.label}`} disabled={removable.length === 0} checked={all} onChange={(event) => onToggle(removable, event.target.checked)} className="size-4 accent-primary" />
              <div className="min-w-0 flex-1">
                <h3 className="text-ui font-medium">{group.label} <span className="font-normal text-muted-foreground">· {group.items.length} · {formatBytes(group.bytes)}</span></h3>
                <p className="text-small text-muted-foreground">{group.hint}</p>
              </div>
            </div>
            <ul className="divide-y divide-border">
              {rows.map((item) => (
                <li key={item.path} className={cn('grid grid-cols-[1.5rem_minmax(0,1fr)_5.5rem_7rem] items-start gap-x-3 px-3 py-1.5 text-small', !item.removable && 'opacity-60')}>
                  <input type="checkbox" aria-label={`Select ${item.path}`} disabled={!item.removable} checked={selected.has(item.path)} onChange={(event) => onToggle([item.path], event.target.checked)} className="mt-0.5 size-4 accent-primary" />
                  <div className="min-w-0">
                    <div className="truncate font-mono text-ui" title={item.path}>{item.path}</div>
                    <div className="text-muted-foreground">{item.note}{!item.removable && ' Not removable now.'}</div>
                  </div>
                  <span className="text-right tabular-nums">{formatBytes(item.bytes)}</span>
                  <span className="text-muted-foreground" title={item.modifiedAt ?? undefined}>{formatRelativeTime(item.modifiedAt)}</span>
                </li>
              ))}
            </ul>
            {group.items.length > SHOWN && (
              <div className="border-t border-border px-3 py-1.5">
                <Button variant="ghost" size="xs" onClick={() => setExpanded((now) => { const next = new Set(now); if (open) next.delete(group.kind); else next.add(group.kind); return next })}>
                  {open ? 'Show fewer' : `Show all ${group.items.length}`}
                </Button>
              </div>
            )}
          </div>
        )
      })}
    </section>
  )
}
