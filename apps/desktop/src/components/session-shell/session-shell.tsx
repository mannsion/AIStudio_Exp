import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import { Check, ChevronDown, PanelLeftClose, PanelLeftOpen } from 'lucide-react'
import { Fragment, type KeyboardEvent, memo, type RefObject, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Resizer } from '~/components/dock/resizer'
import type { SessionShellProps, ShellArea } from '~/components/studio-kit/types'
import { Button } from '~/components/ui/button'
import { nextTabIndex } from '~/components/ui/tabs'
import { Tip } from '~/components/ui/tooltip'
import { useHotkeys } from '~/lib/hooks/use-hotkeys'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import { useRememberedJson } from '~/store/app-store'
import { type AreaGroup, areaHotkeys, areaShortcut, clampRail, groupAreas, parseRail, RAIL_FALLBACK, railMax, SHELL_REVEAL_RAIL, type ShellTier, shownGroups, tabRuns, tierOf } from './layout'

/*
 * The session shell: the frame of a page that is one whole production (a Video page) and has many areas. One 44px toolbar
 * holds the title, the areas as one quiet row of tabs (groups apart by a thin divider, counts as small numbers after the names)
 * and `actions` at the right end; the left rail is resizable and foldable, its header lined up with the areas' own headers;
 * the open area fills the rest. Ctrl+1…9 (Ctrl+0 for the tenth) switch areas from anywhere. Areas in `hiddenTabs` have no tab:
 * the page opens them from its own button among `actions`, and they still name the open area.
 *
 * The shell's own width, not the window's, decides the layout (layout.ts `tierOf`), and the answer changes state only when it
 * crosses a boundary:
 * - wide: the tab row in the toolbar; the rail beside the area
 * - medium: the tabs fold into one menu; the rail stays
 * - narrow: the rail folds to an edge, and opens over the area from there
 * The page's `actions` can follow the same widths with container queries (the shell is the `@container/shell`).
 *
 * The rail's width and fold are remembered under `railKey` (the app's remembered state). Dragging its edge touches only the DOM;
 * the width is saved once when the drag ends.
 */

/** What the shell takes beyond the contract's props. */
export type SessionShellViewProps = SessionShellProps & {
  /** The rail's name, shown in its header and on its folded edge. */
  railLabel?: string
  /** Areas without a tab: the page opens them from its own button among `actions` (keep the list stable). */
  hiddenTabs?: readonly string[]
}

const NO_HIDDEN: readonly string[] = []

/** The shell's width class, and its width in a ref (the rail's drag reads it without a render). State changes only on a change of class. */
function useShellWidth(root: RefObject<HTMLDivElement | null>) {
  const width = useRef(0)
  const current = useRef<ShellTier>('wide')
  const [tier, setTier] = useState<ShellTier>('wide')
  useLayoutEffect(() => {
    const element = root.current
    if (!element) return
    const read = (next: number) => {
      width.current = next
      const nextTier = tierOf(next)
      if (nextTier === current.current) return
      current.current = nextTier
      setTier(nextTier)
    }
    read(element.clientWidth)
    const observer = new ResizeObserver(([entry]) => { if (entry) read(entry.contentRect.width) })
    observer.observe(element)
    return () => observer.disconnect()
  }, [root])
  return { tier, width }
}

/** The thin upright line between the title and the tabs, and between groups of tabs. */
const DIVIDER = 'h-4 w-px shrink-0 bg-border/70'

/** Every tab has the same weight, open or not, so opening one never moves the others. */
const TAB = 'inline-flex h-7 shrink-0 items-center gap-1.5 rounded-md px-2 text-[13px] font-medium whitespace-nowrap outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring/50'

/** An area's count after its name, small and quiet; nothing for none. */
function Count({ value }: { value: string | null | undefined }) {
  return value ? <span className="text-[11px] font-normal text-muted-foreground tabular-nums">{value}</span> : null
}

/** The areas as one row of tabs, runs of them apart by a divider. Arrow keys, Home and End move the focus; Enter or Space opens the area. */
const AreaTabs = memo(function AreaTabs({ runs, area, onArea }: { runs: AreaGroup<ShellArea>[]; area: string; onArea: (area: string) => void }) {
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return
    const tabs = [...event.currentTarget.querySelectorAll<HTMLElement>('[role="tab"]')]
    const from = tabs.indexOf(event.target as HTMLElement)
    if (from < 0) return
    const to = nextTabIndex(event.key, from, tabs.length)
    if (to === null) return
    event.preventDefault()
    tabs[to]?.focus()
  }
  const hasOpen = runs.some((run) => run.areas.some((item) => item.area.id === area))
  const first = runs[0]?.areas[0]?.area.id
  return <div role="tablist" aria-label="Areas" onKeyDown={onKeyDown} className="flex shrink-0 items-center gap-0.5">
    {runs.map((run, runIndex) => <Fragment key={run.group}>
      {runIndex ? <span aria-hidden className={cn(DIVIDER, 'mx-1.5')} /> : null}
      {run.areas.map(({ area: item, index }) => {
        const on = item.id === area
        const shortcut = areaShortcut(index)
        return <button key={item.id} type="button" role="tab" aria-selected={on} tabIndex={on || (!hasOpen && item.id === first) ? 0 : -1}
          title={shortcut ? `${item.label} · ${shortcut}` : item.label} onClick={() => onArea(item.id)}
          className={cn(TAB, on ? 'bg-accent text-foreground' : 'text-muted-foreground hover:text-foreground')}>
          {item.label}
          <Count value={item.badge} />
        </button>
      })}
    </Fragment>)}
  </div>
})

/** The same choice as one menu, for a shell too narrow for the tabs: the open area in the button, every area by group in the list. */
const AreaMenu = memo(function AreaMenu({ groups, current, area, onArea }: { groups: AreaGroup<ShellArea>[]; current: ShellArea | undefined; area: string; onArea: (area: string) => void }) {
  return <DropdownMenu.Root>
    <DropdownMenu.Trigger asChild>
      <button type="button" aria-label={current ? `Area: ${current.label}. Choose another` : 'Choose an area'} title="Choose an area (Ctrl+1…0)"
        className="inline-flex h-7 shrink-0 items-center gap-1.5 rounded-md bg-accent px-2 text-[13px] font-medium whitespace-nowrap text-foreground outline-none transition-colors hover:bg-accent/70 focus-visible:ring-2 focus-visible:ring-ring/50">
        <span>{current?.label ?? 'Areas'}</span>
        <Count value={current?.badge} />
        <ChevronDown className="size-3.5 text-muted-foreground" />
      </button>
    </DropdownMenu.Trigger>
    <DropdownMenu.Portal>
      <DropdownMenu.Content align="start" sideOffset={6} collisionPadding={8} className="z-50 min-w-56 rounded-lg border border-border/60 bg-popover p-1 text-popover-foreground shadow-lg">
        {groups.map((group, groupIndex) => <Fragment key={group.group}>
          {groupIndex ? <DropdownMenu.Separator className="mx-1 my-1 h-px bg-border/60" /> : null}
          <DropdownMenu.Label className="px-2 pt-1.5 pb-1 text-[10px] font-medium tracking-wider text-muted-foreground/70 uppercase">{group.group}</DropdownMenu.Label>
          {group.areas.map(({ area: item, index }) => {
            const shortcut = areaShortcut(index)
            return <DropdownMenu.Item key={item.id} onSelect={() => onArea(item.id)}
              className="flex h-8 cursor-default items-center gap-2 rounded-md px-2 text-[13px] outline-none select-none data-highlighted:bg-accent">
              <Check className={cn('size-3.5 shrink-0', item.id === area ? 'opacity-100' : 'opacity-0')} />
              <span className="flex-1">{item.label}</span>
              <Count value={item.badge} />
              {shortcut ? <kbd className="ml-3 font-sans text-[11px] text-muted-foreground/70">{shortcut}</kbd> : null}
            </DropdownMenu.Item>
          })}
        </Fragment>)}
      </DropdownMenu.Content>
    </DropdownMenu.Portal>
  </DropdownMenu.Root>
})

/** The rail's name and the button that folds it; as tall as an area's header, so their lines meet. */
function RailHeader({ label, onFold }: { label: string; onFold: () => void }) {
  const text = `Hide ${label.toLowerCase()}`
  return <div className="flex h-11 shrink-0 items-center gap-2 border-b border-border/60 pr-2 pl-4">
    <span className="min-w-0 flex-1 truncate text-[13px] font-semibold">{label}</span>
    <Tip label={text} side="bottom">
      <Button variant="ghost" size="icon-sm" aria-label={text} onClick={onFold} className="text-muted-foreground hover:text-foreground"><PanelLeftClose className="size-4" /></Button>
    </Tip>
  </div>
}

/** A folded rail: a slim edge with its name that opens it. */
function RailEdge({ label, onOpen }: { label: string; onOpen: () => void }) {
  const text = `Show ${label.toLowerCase()}`
  return <button type="button" onClick={onOpen} aria-label={text} title={text}
    className="flex w-8 shrink-0 flex-col items-center gap-3 border-r border-border/60 pt-3.5 pb-3 text-muted-foreground outline-none transition-colors hover:bg-accent/50 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50 focus-visible:ring-inset">
    <PanelLeftOpen className="size-4" />
    <span className="text-[12px] font-medium [writing-mode:vertical-rl]">{label}</span>
  </button>
}

export const SessionShell = memo(function SessionShell({ title, areas, area, onArea, actions, rail, railKey, railLabel = 'Side panel', hiddenTabs = NO_HIDDEN, children }: SessionShellViewProps) {
  const policy = usePolicies().ui.dock
  const root = useRef<HTMLDivElement>(null)
  const { tier, width: shellWidth } = useShellWidth(root)
  const narrow = tier === 'narrow'
  const groups = useMemo(() => shownGroups(groupAreas(areas), new Set(hiddenTabs)), [areas, hiddenTabs])
  const runs = useMemo(() => tabRuns(groups), [groups])
  const current = areas.find((item) => item.id === area)

  // Ctrl+1…9 (Ctrl+0) open the areas in order; an open dialog keeps the keyboard
  const hotkeys = useMemo(() => areaHotkeys(areas, (id, event) => {
    if (document.querySelector('[role="dialog"][data-state="open"]')) return
    event.preventDefault()
    onArea(id)
  }), [areas, onArea])
  useHotkeys(hotkeys, { ignoreInputs: false })

  // the rail: remembered width and fold; dragging moves the DOM only and saves once at the end
  const [saved, setSaved] = useRememberedJson(railKey, RAIL_FALLBACK, parseRail)
  const latest = useRef(saved)
  latest.current = saved
  const aside = useRef<HTMLElement>(null)
  const liveWidth = useRef(saved.w)
  useEffect(() => { liveWidth.current = saved.w }, [saved.w])
  const onDelta = useCallback((delta: number) => {
    const element = aside.current
    if (!element) return
    liveWidth.current = clampRail(liveWidth.current + delta, policy.sideMin, railMax(shellWidth.current))
    element.style.width = `${liveWidth.current}px`
  }, [policy.sideMin, shellWidth])
  const onEnd = useCallback(() => setSaved({ ...latest.current, w: liveWidth.current }), [setSaved])
  const fold = useCallback(() => setSaved({ ...latest.current, open: false }), [setSaved])
  const unfold = useCallback(() => setSaved({ ...latest.current, open: true }), [setSaved])

  // a narrow shell opens the rail over the area (it is never remembered as open)
  const [peek, setPeek] = useState(false)
  const openPeek = useCallback(() => setPeek(true), [])
  const closePeek = useCallback(() => setPeek(false), [])
  useHotkeys({ Escape: closePeek }, { enabled: narrow && peek })
  // widening the shell puts the rail back beside the area; it must not come back open over it later
  useEffect(() => { if (!narrow) setPeek(false) }, [narrow])
  // revealRail(railKey): unfolded beside the area, or open over it while narrow
  const narrowNow = useRef(narrow)
  narrowNow.current = narrow
  useEffect(() => {
    const reveal = (event: Event) => {
      if ((event as CustomEvent<string>).detail !== railKey) return
      if (narrowNow.current) setPeek(true)
      else if (!latest.current.open) setSaved({ ...latest.current, open: true })
    }
    window.addEventListener(SHELL_REVEAL_RAIL, reveal)
    return () => window.removeEventListener(SHELL_REVEAL_RAIL, reveal)
  }, [railKey, setSaved])

  return <div ref={root} className="@container/shell relative flex h-full min-h-0 flex-col">
    <header className="inset-3d flex h-11 shrink-0 items-center gap-2 pr-3 pl-2.5">
      <div className="flex min-w-0 shrink items-center gap-1">{title}</div>
      <span aria-hidden className={DIVIDER} />
      {tier === 'wide' ? <AreaTabs runs={runs} area={area} onArea={onArea} /> : <AreaMenu groups={groups} current={current} area={area} onArea={onArea} />}
      {actions ? <div className="ml-auto flex shrink-0 items-center gap-1">{actions}</div> : null}
    </header>
    <div className="relative flex min-h-0 flex-1">
      {rail == null ? null : narrow ? <RailEdge label={railLabel} onOpen={openPeek} />
        : saved.open ? <>
          <aside ref={aside} aria-label={railLabel} style={{ width: saved.w }} className="flex min-h-0 max-w-[45%] shrink-0 flex-col overflow-hidden border-r border-border/60">
            <RailHeader label={railLabel} onFold={fold} />
            <div className="min-h-0 flex-1 overflow-hidden">{rail}</div>
          </aside>
          {/* the drag edge lies over the hairline and takes no room of its own */}
          <Resizer orientation="x" onDelta={onDelta} onEnd={onEnd} className="-mx-0.5" />
        </>
          : <RailEdge label={railLabel} onOpen={unfold} />}
      <section aria-label={current?.label ?? 'Area'} className="relative min-h-0 min-w-0 flex-1 overflow-hidden">{children}</section>
      {rail != null && narrow && peek
        ? <aside aria-label={railLabel} style={{ width: saved.w }} className="absolute inset-y-0 left-0 z-30 flex max-w-[90%] flex-col overflow-hidden border-r border-border/60 bg-background shadow-xl">
          <RailHeader label={railLabel} onFold={closePeek} />
          <div className="min-h-0 flex-1 overflow-hidden">{rail}</div>
        </aside>
        : null}
    </div>
  </div>
})
