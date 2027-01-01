import { useQuery } from '@tanstack/react-query'
import { useBootHold } from '~/components/startup/boot-cover'
import { useNavigate, useRouterState } from '@tanstack/react-router'
import { ArrowLeftToLine, ArrowRightToLine, PanelRightClose, PanelRightOpen, Pin, Settings, X, XCircle } from 'lucide-react'
import { useEffect, useRef, useState, type DragEvent, type MouseEvent, type ReactNode } from 'react'
import { ContextMenu, type ContextMenuItem } from '~/components/ui/context-menu'
import { useTabSettings } from '~/hooks/use-tab-settings'
import { workspaceSessionQuery } from '~/lib/workspaces/api'
import { saveWorkspaceTabs, workspaceTabsQuery } from '~/lib/tabs/api'
import { nextTab } from '~/lib/tabs/model'
import type { CenterTab } from '~/lib/tabs/types'
import { cn } from '~/lib/utils'
import { APP_TAB_GROUP, sectionForPath, sections, tabGroupOf, type Section } from '~/sections'
import { getSettingsSection } from '~/settings/registry'
import { setViewPanel, useApp, viewPanel } from '~/store/app-store'
import { accentStyle } from '~/lib/accent'
import { workspaceHasPlugin, workspaceQuery, type WorkspaceFile } from '~/lib/workspace'
import { closeCenterTab, keepCenterTab, loadTabs, moveCenterTab, setTabGroups, tabStore, useTabs, visitTab } from '~/store/tab-store'
import { useSectionDocks } from './section-docks'
import { usePolicies } from '~/lib/policies/context'
import { PluginSlot } from '~/components/plugins/slots'
import { usePictureDragActive, usePictureRest } from '~/components/pictures/drag'
import { getPluginManifest } from '~/plugins/registry/manifests'
import { movedPluginRoute } from '~/plugins/registry/client'

/** Routes that are not a section's but still open as tabs: settings pages (not retired settings paths, which redirect). */
function isTabbable(path: string) {
  const bare = pathOnly(path)
  return path !== '/' && (Boolean(sectionForPath(bare)) || (bare.startsWith('/settings/') && Boolean(getSettingsSection(bare.slice('/settings/'.length)))))
}

const pathOnly = (path: string) => path.split('?')[0]!

/** A tab shows while the workspace includes its plugin (tabs outside a plugin, like Settings, always show). */
function isShown(tab: CenterTab, workspace: WorkspaceFile | null | undefined) {
  const section = sectionForPath(pathOnly(tab.path))
  return section ? workspaceHasPlugin(workspace, section.pluginId) : true
}

/**
 * A tab's text. Truncated with an ellipsis; while the tab is hovered or focused (and motion is allowed) the full text
 * scrolls sideways, and returns to the start afterwards (`.tab-text` in styles/app.css). Any label, whatever its length.
 */
function TabText({ children }: { children: ReactNode }) {
  return <span className="tab-text min-w-0"><span className="tab-text-inner">{children}</span></span>
}

function TabLabel({ path }: { path: string }) {
  const section = sectionForPath(pathOnly(path))
  if (section) {
    const Icon = section.icon
    return <><Icon className="size-3.5 shrink-0" /><TabText>{section.pluginId ? <PluginSlot pluginId={section.pluginId} kind="tab-label" path={path} inline /> : section.label}</TabText></>
  }
  const bare = pathOnly(path)
  if (bare === '/settings/plugins') {
    const plugin = getPluginManifest(new URL(path, 'http://aistudio.local').searchParams.get('plugin') ?? '')
    return <><Settings className="size-3.5 shrink-0" /><TabText>{plugin ? `Plugin setup · ${plugin.label}` : 'Settings · Plugins'}</TabText></>
  }
  const settings = getSettingsSection(bare.slice('/settings/'.length))
  return <><Settings className="size-3.5 shrink-0" /><TabText>Settings{settings ? ` · ${settings.label}` : ''}</TabText></>
}

/**
 * The center's tab bar shows one feature at a time: the tabs of the feature the current location belongs to (its
 * group), led by that feature's home (its own page, e.g. every hero) as a pinned icon tab, on a bar tinted with the
 * feature's color. The rail switches features and returns to each one's most recent tab; settings have their own
 * group. Every opened location gets a tab (or reuses its group's preview tab); tabs reorder by dragging. The list
 * belongs to the open workspace and is saved inside it.
 */
setTabGroups(tabGroupOf)

/** The workspace this page last showed tabs for; kept while gates unmount the center (lock, picker). */
let shownWorkspace: string | null = null

export function CenterTabs() {
  const navigate = useNavigate()
  const location = useRouterState({ select: (state) => state.location })
  const path = `${location.pathname}${location.searchStr ?? ''}`
  const settings = useTabSettings()
  const policies = usePolicies()
  const workspaceFile = useQuery(workspaceQuery).data
  const workspaceRef = useRef(workspaceFile)
  workspaceRef.current = workspaceFile
  const session = useQuery(workspaceSessionQuery).data
  const workspaceId = session?.active?.storeId ?? null
  const stored = useQuery({ ...workspaceTabsQuery(workspaceId ?? ''), enabled: Boolean(workspaceId) })
  const tabs = useTabs((state) => state.tabs)
  const loadedFor = useTabs((state) => state.workspace)
  const docks = useSectionDocks()
  const panelOpen = useApp((state) => docks.owner ? viewPanel(state, docks.owner).open : false)
  const panel = docks.owner && docks.right ? { owner: docks.owner, open: panelOpen } : null

  useBootHold(Boolean(workspaceId) && loadedFor !== workspaceId)
  const shown = (tab: CenterTab) => isShown(tab, workspaceFile)

  // load the workspace's tabs once per workspace
  const restoring = useRef<string | null>(null)
  useEffect(() => {
    if (!workspaceId && loadedFor !== null) loadTabs(null, [])
    if (!workspaceId || !stored.data || loadedFor === workspaceId || restoring.current === workspaceId) return
    // saved tabs of moved locations open where they moved (a plugin's `legacyRoutes`); retired ones (an old settings document tab) are left behind
    const current = stored.data.map((tab) => { const path = movedPluginRoute(tab.path); return path ? { ...tab, path } : tab })
    const list = current.filter((tab, at) => isTabbable(tab.path) && current.findIndex((other) => other.path === tab.path) === at)
    const moved = shownWorkspace !== null && shownWorkspace !== workspaceId
    shownWorkspace = workspaceId
    // The same workspace again (unlock, reopen, a deep link) keeps its route.
    if (!moved && location.pathname !== '/') { loadTabs(workspaceId, list); return }
    // Another workspace's route means nothing here and an empty center shows nothing: open this workspace's last
    // tab, then load its list, so the previous route is never recorded as one of its tabs.
    const last = nextTab(list, (tab) => isShown(tab, workspaceRef.current), '')
    restoring.current = workspaceId
    void navigate({ href: last?.path ?? '/', replace: true }).finally(() => { restoring.current = null; loadTabs(workspaceId, list) })
  }, [workspaceId, stored.data, loadedFor, location.pathname, navigate])

  // the current location is a tab (once per navigation, not per render)
  const settingsRef = useRef(settings)
  settingsRef.current = settings
  useEffect(() => {
    if (loadedFor === workspaceId && isTabbable(path) && settingsRef.current) visitTab(path, settingsRef.current)
  }, [path, loadedFor, workspaceId, settings])

  // a plugin the workspace leaves out can't stay in front
  const current = sectionForPath(location.pathname)
  const currentHidden = Boolean(current && workspaceFile && !workspaceHasPlugin(workspaceFile, current.pluginId))
  useEffect(() => {
    if (!currentHidden) return
    const next = nextTab(tabStore.state.tabs, (tab) => isShown(tab, workspaceRef.current), path)
    void navigate({ href: next?.path ?? '/' })
  }, [currentHidden, path, navigate])

  // save the list inside the workspace, shortly after it settles
  const saving = useRef<ReturnType<typeof setTimeout> | null>(null)
  useEffect(() => {
    if (!workspaceId || !loadedFor || loadedFor !== workspaceId) return
    if (saving.current) clearTimeout(saving.current)
    saving.current = setTimeout(() => void saveWorkspaceTabs({ data: { storeId: workspaceId, tabs } }).catch(() => {}), policies.ui.tabsAutosaveMs)
    return () => {
      if (saving.current) clearTimeout(saving.current)
    }
  }, [tabs, loadedFor, workspaceId, policies.ui.tabsAutosaveMs])

  const group = isTabbable(path) ? tabGroupOf(path) : null
  const section = sections.find((item) => item.id === group)
  const home = section?.to ?? null
  const accent = section?.accent ?? APP_TAB_GROUP.accent
  const own = tabs.filter((tab) => shown(tab) && tabGroupOf(tab.path) === group && pathOnly(tab.path) !== home)

  /** Close tabs; when the current one goes, show `stay`, else this feature's most recent tab, else its home. */
  function closeMany(closing: CenterTab[], stay?: CenterTab) {
    const gone = new Set(closing.map((tab) => tab.path))
    if (gone.has(path)) {
      const remaining = tabStore.state.tabs.filter((tab) => !gone.has(tab.path))
      const next = stay && !gone.has(stay.path) ? stay.path
        : nextTab(remaining, (tab) => shown(tab) && tabGroupOf(tab.path) === group && pathOnly(tab.path) !== home, path)?.path
        ?? home ?? nextTab(remaining, shown, path)?.path ?? '/'
      void navigate({ href: next })
    }
    for (const tab of closing) closeCenterTab(tab.path)
  }

  if (!settings || !group || (!home && !own.length)) return null
  return <div style={accentStyle(accent)} className="inset-3d flex shrink-0 items-stretch bg-[color-mix(in_srgb,var(--group)_8%,var(--sidebar))]">
    <TabRow path={path}>
      {section && home ? <HomeTab section={section} active={pathOnly(path) === home} onOpen={() => void navigate({ href: tabs.find((tab) => pathOnly(tab.path) === home)?.path ?? home })} /> : null}
      <OwnTabs tabs={own} path={path} onOpen={(tab) => void navigate({ href: tab.path })} onCloseMany={closeMany} />
    </TabRow>
    <GroupSwitcher sections={sections.filter((item) => item.id !== group && workspaceHasPlugin(workspaceFile, item.pluginId))} onOpen={(target) => {
      // the feature's most recent tab, else its home
      const recent = nextTab(tabStore.state.tabs, (tab) => shown(tab) && tabGroupOf(tab.path) === target.id, path)
      void navigate({ href: recent?.path ?? target.to })
    }} />
    {panel ? <div className="flex shrink-0 items-center px-1">
      <button type="button" aria-label={panel.open ? 'Hide side panel' : 'Show side panel'} aria-pressed={panel.open} title={panel.open ? 'Hide side panel' : 'Show side panel'}
        onClick={() => setViewPanel(panel.owner, 'toggle')}
        className="grid size-7 place-items-center rounded-md text-muted-foreground hover:bg-accent hover:text-foreground aria-pressed:text-foreground">
        {panel.open ? <PanelRightClose className="size-4" /> : <PanelRightOpen className="size-4" />}
      </button>
    </div> : null}
  </div>
}

/** The scrolling row (a vertical wheel scrolls it sideways); the active tab is kept in view. */
function TabRow({ path, children }: { path: string; children: ReactNode }) {
  const scroller = useRef<HTMLDivElement>(null)
  useEffect(() => {
    scroller.current?.querySelector<HTMLElement>('[role="tab"][aria-selected="true"]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }, [path])
  return <div ref={scroller} role="tablist" aria-label="Open views" aria-orientation="horizontal"
    onWheel={(event) => { if (event.deltaY && !event.deltaX) event.currentTarget.scrollLeft += event.deltaY }}
    className="scrollbar-none flex min-w-0 flex-1 items-end gap-0.5 overflow-x-auto px-1.5 pt-1.5">
    {children}
  </div>
}

const TAB = 'group/tab relative flex h-8 shrink-0 cursor-pointer items-center text-small select-none outline-none transition-colors rounded-t-lg border border-b-0 focus-visible:ring-2 focus-visible:ring-ring/50 focus-visible:ring-inset'
const TAB_ACTIVE = 'z-10 -mb-px border-border bg-background text-foreground'
const TAB_IDLE = 'border-transparent text-muted-foreground hover:bg-[color-mix(in_srgb,var(--group)_14%,transparent)] hover:text-foreground'

/** The feature's home: its own page (every hero, every session), always first, pinned, never closed. */
function HomeTab({ section, active, onOpen }: { section: Section; active: boolean; onOpen: () => void }) {
  const Icon = section.icon
  // a picture drag resting on it opens the feature's home
  const rest = usePictureRest(onOpen, active)
  return <div role="tab" aria-selected={active} aria-label={section.label} title={section.label} tabIndex={active ? 0 : -1} {...rest.props}
    onClick={() => !active && onOpen()} onKeyDown={(event) => { if (event.key === 'Enter') onOpen() }}
    className={cn(TAB, 'w-10 justify-center', active ? TAB_ACTIVE : TAB_IDLE, rest.resting && 'bg-primary/10 ring-1 ring-primary/30 ring-inset')}>
    {active ? <span aria-hidden className="absolute inset-x-1.5 top-0 h-0.5 rounded-b-full bg-[var(--group)]" /> : null}
    <Icon className="size-4 text-[var(--group)]" />
  </div>
}

type DropAt = { path: string; side: 'before' | 'after' } | null
const TAB_DRAG = 'application/x-aistudio-tab'
/** The tab being dragged (dataTransfer contents cannot be read while dragging over). */
let dragging: string | null = null

/** The feature's open locations, in the order they were opened or dragged into. */
function OwnTabs({ tabs, path, onOpen, onCloseMany }: {
  tabs: CenterTab[]; path: string; onOpen: (tab: CenterTab) => void; onCloseMany: (closing: CenterTab[], stay?: CenterTab) => void
}) {
  const [drop, setDrop] = useState<DropAt>(null)
  function move(event: DragEvent, target: CenterTab) {
    const dragged = event.dataTransfer.getData(TAB_DRAG)
    setDrop(null)
    if (!dragged || dragged === target.path || !tabs.some((tab) => tab.path === dragged)) return
    event.preventDefault()
    const index = tabs.indexOf(target)
    if (drop?.side !== 'after') return moveCenterTab(dragged, target.path)
    // after the last of them: right after it in the whole list, so the order among other features' tabs is kept
    const all = tabStore.state.tabs
    moveCenterTab(dragged, tabs[index + 1]?.path ?? all[all.findIndex((tab) => tab.path === target.path) + 1]?.path ?? null)
  }
  return <>{tabs.map((tab, index) => <TabView key={tab.path} tab={tab} active={tab.path === path} drop={drop?.path === tab.path ? drop.side : null}
    onOpen={() => onOpen(tab)} onClose={() => onCloseMany([tab])}
    onDragOver={(event) => {
      if (!event.dataTransfer.types.includes(TAB_DRAG) || !tabs.some((item) => item.path === dragging)) return
      event.preventDefault()
      const box = event.currentTarget.getBoundingClientRect()
      const side = event.clientX < box.left + box.width / 2 ? 'before' : 'after'
      setDrop((current) => current?.path === tab.path && current.side === side ? current : { path: tab.path, side })
    }}
    onDragLeave={() => setDrop((current) => current?.path === tab.path ? null : current)}
    onDrop={(event) => move(event, tab)}
    menu={[
      { label: 'Close', icon: X, hint: 'Middle click', onSelect: () => onCloseMany([tab]) },
      { label: 'Close others', icon: XCircle, disabled: tabs.length < 2, onSelect: () => onCloseMany(tabs.filter((other) => other !== tab), tab) },
      { label: 'Close to the right', icon: ArrowRightToLine, disabled: index === tabs.length - 1, onSelect: () => onCloseMany(tabs.slice(index + 1), tab) },
      { label: 'Close to the left', icon: ArrowLeftToLine, disabled: index === 0, onSelect: () => onCloseMany(tabs.slice(0, index), tab) },
      { label: 'Close all', onSelect: () => onCloseMany(tabs) },
      ...(tab.preview ? [null, { label: 'Keep open', icon: Pin, hint: 'Double click', onSelect: () => keepCenterTab(tab.path) }] : []),
    ]} />)}</>
}

function TabView({ tab, active, drop, onOpen, onClose, onDragOver, onDragLeave, onDrop, menu }: {
  tab: CenterTab; active: boolean; drop: 'before' | 'after' | null; onOpen: () => void; onClose: () => void
  onDragOver: (event: DragEvent<HTMLDivElement>) => void; onDragLeave: () => void; onDrop: (event: DragEvent<HTMLDivElement>) => void; menu: ContextMenuItem[]
}) {
  // a picture drag resting on a tab switches to it
  const rest = usePictureRest(onOpen, active)
  return <ContextMenu items={menu}>
    <div
      role="tab"
      aria-selected={active}
      tabIndex={active ? 0 : -1}
      draggable
      title={tab.preview ? 'Preview: double-click to keep this tab' : undefined}
      onClick={() => !active && onOpen()}
      onDoubleClick={() => keepCenterTab(tab.path)}
      onAuxClick={(event: MouseEvent) => event.button === 1 && onClose()}
      onKeyDown={(event) => {
        if (event.key === 'Enter') onOpen()
        if (event.key === 'Delete') onClose()
        if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
          const all = [...(event.currentTarget.closest('[role="tablist"]')?.querySelectorAll<HTMLElement>('[role="tab"]') ?? [])]
          const next = all[all.indexOf(event.currentTarget) + (event.key === 'ArrowRight' ? 1 : -1)]
          if (next) { event.preventDefault(); next.focus(); next.click() }
        }
      }}
      onDragStart={(event) => { dragging = tab.path; event.dataTransfer.setData(TAB_DRAG, tab.path); event.dataTransfer.effectAllowed = 'move' }}
      onDragEnd={() => { dragging = null }}
      onDragEnter={rest.props.onDragEnter}
      onDragOver={(event) => { rest.props.onDragOver(event); onDragOver(event) }}
      onDragLeave={(event) => { rest.props.onDragLeave(event); onDragLeave() }}
      onDrop={(event) => { rest.props.onDrop(); onDrop(event) }}
      className={cn(TAB, 'max-w-56 min-w-0 gap-1.5 pr-1 pl-2.5', active ? TAB_ACTIVE : TAB_IDLE, tab.preview && 'italic', rest.resting && 'bg-primary/10 ring-1 ring-primary/30 ring-inset')}
    >
      {active ? <span aria-hidden className="absolute inset-x-2 top-0 h-0.5 rounded-b-full bg-[var(--group)]" /> : null}
      {drop ? <span aria-hidden className={cn('absolute inset-y-1.5 w-0.5 rounded-full bg-primary', drop === 'before' ? '-left-px' : '-right-px')} /> : null}
      <TabLabel path={tab.path} />
      <button
        type="button"
        aria-label="Close tab"
        tabIndex={-1}
        onClick={(event) => { event.stopPropagation(); onClose() }}
        className={cn('ml-0.5 grid size-5 shrink-0 place-items-center rounded-md text-muted-foreground hover:bg-accent hover:text-foreground', active ? 'opacity-100' : 'opacity-0 group-hover/tab:opacity-100 group-focus-visible/tab:opacity-100')}
      >
        <X className="size-3" />
      </button>
    </div>
  </ContextMenu>
}

/**
 * While a picture is dragged, the other features' icons appear at the end of the bar (the bar shows one feature at a
 * time): resting the drag on one switches to that feature, so a drop can reach tabs of any feature.
 */
function GroupSwitcher({ sections: groups, onOpen }: { sections: Section[]; onOpen: (section: Section) => void }) {
  const dragging = usePictureDragActive()
  if (!dragging || !groups.length) return null
  return <div role="group" aria-label="Switch feature" className="flex shrink-0 items-center gap-0.5 border-l border-border px-1.5">
    {groups.map((target) => <GroupChip key={target.id} section={target} onOpen={() => onOpen(target)} />)}
  </div>
}

function GroupChip({ section, onOpen }: { section: Section; onOpen: () => void }) {
  const Icon = section.icon
  const rest = usePictureRest(onOpen)
  return <span style={accentStyle(section.accent)} title={section.label} aria-label={section.label} {...rest.props}
    className={cn('grid size-7 place-items-center rounded-md text-[var(--group)]', rest.resting ? 'bg-primary/15 ring-1 ring-primary/40 ring-inset' : 'bg-[color-mix(in_srgb,var(--group)_12%,transparent)]')}>
    <Icon className="size-4" />
  </span>
}
