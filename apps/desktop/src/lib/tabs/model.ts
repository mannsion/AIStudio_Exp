import type { TabSettings } from './settings'
import type { CenterTab } from './types'

/**
 * The tab list as pure functions over it, so the shell, the rail and tests share one behavior. Every location belongs
 * to a group (`groupOf`: the feature it belongs to); the shell shows one group's tabs at a time, and each group has its
 * own preview tab.
 */

export type GroupOf = (path: string) => string
const oneGroup: GroupOf = () => ''

/**
 * `path` became the current location: activate its tab, or open one (replacing its group's preview tab when previews
 * are on) after the last tab of its group.
 */
export function openTab(current: CenterTab[], path: string, settings: TabSettings, now = Date.now(), groupOf: GroupOf = oneGroup): CenterTab[] {
  // with previews off every tab is a kept one (including tabs opened while they were on)
  const tabs: CenterTab[] = settings.preview ? current : current.map(({ path, usedAt }) => ({ path, usedAt }))
  const existing = tabs.findIndex((tab) => tab.path === path)
  if (existing !== -1) return tabs.map((tab, index) => (index === existing ? { ...tab, usedAt: now } : tab))
  const opened: CenterTab = settings.preview ? { path, preview: true, usedAt: now } : { path, usedAt: now }
  const group = groupOf(path)
  const preview = settings.preview ? tabs.findIndex((tab) => tab.preview && groupOf(tab.path) === group) : -1
  if (preview !== -1) return limitTabs(tabs.map((tab, index) => (index === preview ? opened : tab)), settings.limit, path)
  const last = tabs.findLastIndex((tab) => groupOf(tab.path) === group)
  const next = last === -1 ? [...tabs, opened] : [...tabs.slice(0, last + 1), opened, ...tabs.slice(last + 1)]
  return limitTabs(next, settings.limit, path)
}

/** Keep at most `limit` tabs, closing the least recently used ones first (never `keep`). */
export function limitTabs(tabs: CenterTab[], limit: number, keep: string): CenterTab[] {
  if (tabs.length <= limit) return tabs
  const closing = new Set(
    tabs.filter((tab) => tab.path !== keep).sort((a, b) => a.usedAt - b.usedAt).slice(0, tabs.length - limit).map((tab) => tab.path),
  )
  return tabs.filter((tab) => !closing.has(tab.path))
}

/** Keep a preview tab (double-click): the next thing opened gets a tab of its own. */
export function keepTab(tabs: CenterTab[], path: string): CenterTab[] {
  return tabs.map((tab) => (tab.path === path && tab.preview ? { path: tab.path, usedAt: tab.usedAt } : tab))
}

export function closeTab(tabs: CenterTab[], path: string): CenterTab[] {
  return tabs.filter((tab) => tab.path !== path)
}

/** Where to go when the current tab closes or hides: the most recently used of the tabs still shown. */
export function nextTab(tabs: CenterTab[], shown: (tab: CenterTab) => boolean, leaving: string): CenterTab | undefined {
  return tabs.filter((tab) => tab.path !== leaving && shown(tab)).sort((a, b) => b.usedAt - a.usedAt)[0]
}

/** Move `path` to just before `before` (or to the end of the list when `before` is null). */
export function moveTab(tabs: CenterTab[], path: string, before: string | null): CenterTab[] {
  const moving = tabs.find((tab) => tab.path === path)
  if (!moving || path === before) return tabs
  const rest = tabs.filter((tab) => tab.path !== path)
  const at = before === null ? -1 : rest.findIndex((tab) => tab.path === before)
  return at === -1 ? [...rest, moving] : [...rest.slice(0, at), moving, ...rest.slice(at)]
}
