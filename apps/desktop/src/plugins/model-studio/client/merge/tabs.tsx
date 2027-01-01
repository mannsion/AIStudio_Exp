import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import { ChevronDown, GitFork, Grid3x3, Images, type LucideIcon, Microscope, Target, Workflow } from 'lucide-react'
import { type KeyboardEvent, type ReactNode } from 'react'
import { nextTabIndex } from '~/components/ui/tabs'
import { cn } from '~/lib/utils'
import type { MergeTab } from '~/plugins/model-studio/contracts/merge'

export const TAB_ORDER: MergeTab[] = ['build', 'analyze', 'test', 'plot', 'optimize', 'candidates']

/** Each tab's name, icon and what it is for (its tooltip). */
export const TAB_META: Record<MergeTab, { label: string; icon: LucideIcon; hint: string }> = {
  build: { label: 'Build', icon: Workflow, hint: 'The recipe graph, its weights and what goes in' },
  analyze: { label: 'Analyze', icon: Microscope, hint: 'Compare models, decompose a merge, see what a candidate kept' },
  test: { label: 'Pictures', icon: Images, hint: 'Your merge and the models it came from draw the same prompts, side by side' },
  plot: { label: 'XY Plot', icon: Grid3x3, hint: 'Sweep one or two settings across a grid of candidates' },
  optimize: { label: 'Optimize', icon: Target, hint: 'Let a judge search for the best settings' },
  candidates: { label: 'Candidates', icon: GitFork, hint: 'Every merge, its lineage, diff, save and export' },
}

export type TabCounts = Partial<Record<MergeTab, number>>

/**
 * The page's tabs: each with an icon, its name and a count (the count gives way on a narrow page, the name never does), its
 * key (1–6) in the tooltip. Too narrow for the strip, they become one menu named by the open tab. A pulse while that tab has work running; arrow, Home and End keys. The open tab is remembered with
 * the experiment. `children` sit at the right end.
 */
export function MergeTabs({ value, onChange, counts, running, children }: {
  value: MergeTab
  onChange: (tab: MergeTab) => void
  counts: TabCounts
  /** The tabs that have work in progress. */
  running: ReadonlySet<MergeTab>
  children?: ReactNode
}) {
  const selected = TAB_ORDER.indexOf(value)
  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    if (event.altKey || event.ctrlKey || event.metaKey) return
    const to = nextTabIndex(event.key, selected, TAB_ORDER.length)
    if (to === null) return
    event.preventDefault()
    onChange(TAB_ORDER[to]!)
    event.currentTarget.querySelectorAll<HTMLElement>('[role="tab"]')[to]?.focus()
  }
  const current = TAB_META[value]
  return <div className="flex h-10 shrink-0 items-stretch border-b border-border bg-card/60 px-1.5">
    {/* a narrow page: the open tab's name, and every tab in its menu */}
    <DropdownMenu.Root>
      <DropdownMenu.Trigger asChild>
        <button type="button" aria-label={`${current.label}: choose a tab`} className="my-1 flex items-center gap-1.5 rounded-md px-2 text-small font-medium outline-none hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring/50 @[42rem]/merge:hidden">
          <current.icon className="size-3.5 text-primary" />{current.label}{running.has(value) ? <span aria-label="working" className="size-1.5 animate-pulse rounded-full bg-primary" /> : null}<ChevronDown className="size-3.5 text-muted-foreground" />
        </button>
      </DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content align="start" sideOffset={4} className="z-50 min-w-52 rounded-md border border-border bg-popover p-1 text-popover-foreground shadow-lg">
          {TAB_ORDER.map((tab) => {
            const meta = TAB_META[tab]
            return <DropdownMenu.Item key={tab} onSelect={() => onChange(tab)} title={meta.hint}
              className={cn('flex cursor-default items-center gap-2 rounded px-2 py-1.5 text-ui outline-none select-none data-highlighted:bg-accent', tab === value && 'font-medium text-primary')}>
              <meta.icon className="size-3.5 shrink-0" /><span className="flex-1">{meta.label}</span>
              {running.has(tab) ? <span aria-label="working" className="size-1.5 animate-pulse rounded-full bg-primary" /> : null}
              {counts[tab] ? <span className="text-[10px] text-muted-foreground tabular-nums">{counts[tab]}</span> : null}
            </DropdownMenu.Item>
          })}
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
    <div role="tablist" aria-label="Merge Exp" onKeyDown={onKeyDown} className="hidden min-w-0 flex-1 items-stretch gap-0.5 @[42rem]/merge:flex">
      {TAB_ORDER.map((tab, index) => {
        const meta = TAB_META[tab]
        const on = tab === value
        const count = counts[tab]
        return <button key={tab} type="button" role="tab" id={`merge-tab-${tab}`} aria-selected={on} aria-controls="merge-tabpanel" tabIndex={on ? 0 : -1} data-merge={`tab:${tab}`} onClick={() => onChange(tab)}
          title={`${meta.label}${count ? ` (${count})` : ''}: ${meta.hint}. Key ${index + 1}`}
          className={cn('relative flex h-10 shrink-0 items-center gap-1.5 rounded-t-md px-2 text-small whitespace-nowrap outline-none transition-colors duration-150 focus-visible:bg-accent/60 @[54rem]/merge:px-2.5',
            on ? 'font-medium text-foreground' : 'text-muted-foreground hover:bg-accent/50 hover:text-foreground')}>
          <meta.icon className={cn('size-3.5 shrink-0 transition-colors', on && 'text-primary')} />
          <span>{meta.label}</span>
          {count ? <span className="hidden min-w-4 rounded-full bg-muted px-1 text-center text-[10px] leading-4 tabular-nums text-muted-foreground @[54rem]/merge:inline">{count}</span> : null}
          {running.has(tab) ? <span aria-label="working" className="size-1.5 shrink-0 animate-pulse rounded-full bg-primary" /> : null}
          <span aria-hidden className={cn('absolute inset-x-1.5 bottom-0 h-0.5 rounded-full bg-primary transition-opacity duration-150', on ? 'opacity-100' : 'opacity-0')} />
        </button>
      })}
    </div>
    <div className="ml-auto flex shrink-0 items-center gap-0.5 pl-1">{children}</div>
  </div>
}
