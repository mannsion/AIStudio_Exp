import { useSelector } from '@tanstack/react-store'
import { Store } from '@tanstack/store'
import { closeTab, keepTab, moveTab, openTab, type GroupOf } from '~/lib/tabs/model'
import type { TabSettings } from '~/lib/tabs/settings'
import type { CenterTab } from '~/lib/tabs/types'

/**
 * The open workspace's center tabs. `workspace` names the workspace they were loaded for, so a
 * workspace switch loads its own list (src/components/layout/center-tabs.tsx) and saving never
 * writes one workspace's tabs into another.
 */
export type TabState = { workspace: string | null; tabs: CenterTab[] }

export const tabStore = new Store<TabState>({ workspace: null, tabs: [] })
const pendingKept = new Set<string>()
/** Which group a location belongs to (the shell sets the sections'; tests use one group). */
let groupOf: GroupOf = () => ''

export function setTabGroups(next: GroupOf) { groupOf = next }

export function useTabs<T>(selector: (state: TabState) => T): T {
  return useSelector(tabStore, selector)
}

export function loadTabs(workspace: string | null, tabs: CenterTab[]) {
  pendingKept.clear()
  tabStore.setState(() => ({ workspace, tabs }))
}

export function visitTab(path: string, settings: TabSettings) {
  const keep = pendingKept.delete(path)
  tabStore.setState((state) => {
    const tabs = openTab(state.tabs, path, settings, Date.now(), groupOf)
    return { ...state, tabs: keep ? keepTab(tabs, path) : tabs }
  })
}

/** Application settings can open before a workspace; these tabs remain session-local. */
export function resetTabs() { loadTabs(null, []) }

export function keepCenterTab(path: string) {
  // Router navigation can settle before the center region's effect registers the new tab.
  if (!tabStore.state.tabs.some((tab) => tab.path === path)) { pendingKept.add(path); return }
  tabStore.setState((state) => ({ ...state, tabs: keepTab(state.tabs, path) }))
}

/** Drag and drop: put `path` right before `before` (null: last). */
export function moveCenterTab(path: string, before: string | null) {
  tabStore.setState((state) => ({ ...state, tabs: moveTab(state.tabs, path, before) }))
}

export function closeCenterTab(path: string) {
  pendingKept.delete(path)
  tabStore.setState((state) => ({ ...state, tabs: closeTab(state.tabs, path) }))
}

/** Close every tab of a location that no longer exists, whatever its query string. */
export function closeCenterTabsAt(pathname: string) {
  for (const path of pendingKept) if (path.split('?')[0] === pathname) pendingKept.delete(path)
  tabStore.setState((state) => ({ ...state, tabs: state.tabs.filter((tab) => tab.path.split('?')[0] !== pathname) }))
}
