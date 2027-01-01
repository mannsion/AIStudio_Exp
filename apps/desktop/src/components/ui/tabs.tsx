/**
 * One tab strip with arrow, Home and End keys and a roving tab stop.
 *
 * Replaces the hand-made `role="tablist"` rows: the pose editor's people, Hero Designer's dock tabs, Image Edit's quick actions,
 * Video Scratch's config dialog and row details. Swap in:
 *   <Tabs ariaLabel="Row details" variant="underline" value={tab} onChange={setTab}
 *     items={[{ id: 'takes', label: 'Takes', badge: takes }, { id: 'voices', label: 'Voices' }]} />
 * `segmented` is the boxed switch, `underline` the flat strip with the open tab underlined. Keys select as they move (automatic
 * activation). An item may be `disabled` (skipped by the keys); `value` may be null for no tab open (the first enabled tab then takes
 * the tab stop). The strip fills its own width only as far as its tabs; wrap it for placement.
 */
import type { LucideIcon } from 'lucide-react'
import { type KeyboardEvent, type ReactNode } from 'react'
import { cn } from '~/lib/utils'

export interface TabItem<Id extends string = string> { id: Id; label: ReactNode; icon?: LucideIcon; badge?: ReactNode; disabled?: boolean }

/** Where a navigation key moves from `index` among `count` tabs (wrapping); null when the key is not one of them. */
export function nextTabIndex(key: string, index: number, count: number): number | null {
  if (count <= 0) return null
  if (key === 'ArrowRight') return (index + 1) % count
  if (key === 'ArrowLeft') return (index - 1 + count) % count
  if (key === 'Home') return 0
  if (key === 'End') return count - 1
  return null
}

const STRIP = { segmented: 'inline-flex rounded-md border border-border bg-muted/40 p-0.5', underline: 'flex h-9 shrink-0 items-stretch gap-4 border-b border-border/70 px-3' }

export function Tabs<Id extends string>({ value, onChange, items, variant, ariaLabel, className }: {
  value: Id | null; onChange: (id: Id) => void; items: readonly TabItem<Id>[]; variant: 'segmented' | 'underline'; ariaLabel: string; className?: string
}) {
  const selected = items.findIndex((item) => item.id === value)
  const firstEnabled = items.findIndex((item) => !item.disabled)
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return
    // from no tab, Left starts at the end; disabled tabs are stepped over
    let to = nextTabIndex(event.key, selected, items.length)
    if (to === null) return
    if (selected < 0 && event.key === 'ArrowLeft') to = items.length - 1
    const forward = event.key !== 'ArrowLeft' && event.key !== 'End'
    for (let tries = 0; items[to]?.disabled && tries < items.length; tries++) to = (to + (forward ? 1 : -1) + items.length) % items.length
    if (items[to]?.disabled) return
    event.preventDefault()
    event.stopPropagation()
    onChange(items[to]!.id)
    event.currentTarget.querySelectorAll<HTMLElement>('[role="tab"]')[to]?.focus()
  }
  return <div role="tablist" aria-label={ariaLabel} onKeyDown={onKeyDown} className={cn(STRIP[variant], className)}>
    {items.map((item, index) => {
      const on = index === selected
      const Icon = item.icon
      return <button key={item.id} type="button" role="tab" aria-selected={on} tabIndex={on || (selected < 0 && index === firstEnabled) ? 0 : -1} disabled={item.disabled} onClick={() => onChange(item.id)}
        className={cn('inline-flex items-center gap-1.5 text-small outline-none focus-visible:ring-2 focus-visible:ring-ring/50 disabled:pointer-events-none disabled:opacity-45',
          variant === 'segmented'
            ? cn('rounded px-3 py-1', on ? 'bg-background font-medium shadow-sm' : 'text-muted-foreground hover:text-foreground')
            : cn('-mb-px border-b-2 px-0.5 focus-visible:ring-0 focus-visible:text-foreground', on ? 'border-primary font-medium text-foreground' : 'border-transparent text-muted-foreground hover:text-foreground'))}>
        {Icon ? <Icon className="size-3.5 shrink-0" /> : null}{item.label}
        {item.badge !== undefined && item.badge !== null && item.badge !== false ? <span className="text-muted-foreground tabular-nums">{item.badge}</span> : null}
      </button>
    })}
  </div>
}
