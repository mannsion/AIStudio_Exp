import { useSelector } from '@tanstack/react-store'
import { useCallback, useMemo } from 'react'
import { Store } from '@tanstack/store'
import { isDark, type ThemeMode } from '~/lib/theme'
import shippedUi from '../../defaultSettings/app/ui.json' with { type: 'json' }
import type { AppPolicies } from '~/lib/policies/schema'

export type DockScope = 'all' | 'center'

export type SelectedNode = {
  id: string
  label: string
}

export type AppState = {
  theme: ThemeMode
  left: { open: boolean; width: number }
  /** The default for a view's side panel: shown, at this width, until the view has its own entry in `views`. */
  right: { open: boolean; width: number }
  /** Each view's own side panel (by owner: the plugin whose route is in front). */
  views: Record<string, { open: boolean; width: number }>
  bottom: { open: boolean; height: number; scope: DockScope; maximized: boolean }
  selected: SelectedNode | null
  /** Small view choices kept in the global store's runtime state. */
  remembered: Record<string, string>
}

const defaults: AppState = {
  theme: shippedUi.value.theme as ThemeMode,
  left: shippedUi.value.dock.left,
  right: shippedUi.value.dock.right,
  views: shippedUi.value.dock.views,
  bottom: { ...shippedUi.value.dock.bottom, scope: shippedUi.value.dock.bottom.scope as DockScope },
  selected: null,
  remembered: {},
}

export const appStore = new Store<AppState>(defaults)

export function useApp<T>(selector: (state: AppState) => T): T {
  return useSelector(appStore, selector)
}

export function resetAppState() {
  appStore.setState(() => structuredClone(defaults))
}

export function uiSnapshot() {
  const state = appStore.state
  return {
    theme: state.theme,
    dock: { left: state.left, right: state.right, bottom: state.bottom, views: state.views }, remembered: state.remembered,
  }
}

export function applyUiState(ui: {
  theme?: ThemeMode
  dock?: Partial<Pick<AppState, 'left' | 'right' | 'bottom' | 'views'>>
  remembered?: Record<string, string>
}) {
  appStore.setState((state) => ({
    ...state,
    remembered: { ...(ui.remembered ?? {}) },
    theme: ui.theme ?? defaults.theme,
    left: { ...defaults.left, ...(ui.dock?.left ?? {}) },
    right: { ...defaults.right, ...(ui.dock?.right ?? {}) },
    views: { ...(ui.dock?.views ?? defaults.views) },
    bottom: { ...defaults.bottom, ...(ui.dock?.bottom ?? {}) },
  }))
}

export function toggleLeft() {
  appStore.setState((state) => ({
    ...state,
    left: { ...state.left, open: !state.left.open },
  }))
}

export function resizeLeft(delta: number, policy: AppPolicies['ui']['dock']) {
  appStore.setState((state) => ({
    ...state,
    left: {
      ...state.left,
      width: Math.max(policy.sideMin, state.left.width + delta),
    },
  }))
}

/** A view's side panel: its own entry, else the shared default (views with a panel start with it shown). */
export function viewPanel(state: Pick<AppState, 'right' | 'views'>, owner: string) {
  return state.views[owner] ?? { open: true, width: state.right.width }
}

/** Show, hide (`open`) or toggle (`'toggle'`) one view's side panel. */
export function setViewPanel(owner: string, open: boolean | 'toggle') {
  appStore.setState((state) => {
    const current = viewPanel(state, owner)
    const next = open === 'toggle' ? !current.open : open
    return next === current.open && state.views[owner] ? state : { ...state, views: { ...state.views, [owner]: { ...current, open: next } } }
  })
}

export function resizeViewPanel(owner: string, delta: number, policy: AppPolicies['ui']['dock']) {
  appStore.setState((state) => {
    const current = viewPanel(state, owner)
    return { ...state, views: { ...state.views, [owner]: { ...current, width: Math.max(policy.sideMin, current.width + delta) } } }
  })
}

export function toggleBottom() {
  appStore.setState((state) => ({
    ...state,
    bottom: {
      ...state.bottom,
      open: !state.bottom.open,
      maximized: state.bottom.open ? false : state.bottom.maximized,
    },
  }))
}

export function resizeBottom(delta: number, policy: AppPolicies['ui']['dock']) {
  appStore.setState((state) => ({
    ...state,
    bottom: {
      ...state.bottom,
      height: Math.max(policy.bottomMin, state.bottom.height + delta),
    },
  }))
}

export function setBottomScope(scope: DockScope) {
  appStore.setState((state) => ({
    ...state,
    bottom: { ...state.bottom, scope },
  }))
}

export function toggleBottomScope() {
  appStore.setState((state) => ({
    ...state,
    bottom: {
      ...state.bottom,
      scope: state.bottom.scope === 'all' ? 'center' : 'all',
    },
  }))
}

export function toggleBottomMaximized() {
  appStore.setState((state) => ({
    ...state,
    bottom: { ...state.bottom, maximized: !state.bottom.maximized },
  }))
}

export function setTheme(theme: ThemeMode) {
  appStore.setState((state) => ({ ...state, theme }))
}

export function toggleTheme() {
  appStore.setState((state) => ({
    ...state,
    theme: isDark(state.theme) ? 'light' : 'dark',
  }))
}

export function setSelected(selected: SelectedNode | null) {
  appStore.setState((state) => ({ ...state, selected }))
}

/** Keep a view choice under `key` (namespaced by feature, e.g. 'models.page'); '' forgets it. */
export function remember(key: string, value: string) {
  appStore.setState((state) => {
    if ((state.remembered[key] ?? '') === value) return state
    const remembered = { ...state.remembered }
    if (value) remembered[key] = value
    else delete remembered[key]
    return { ...state, remembered }
  })
}

/** A remembered view choice and its setter; `fallback` until one is kept. */
export function useRemembered(key: string, fallback = ''): [string, (value: string) => void] {
  const value = useApp((state) => state.remembered[key]) ?? fallback
  return [value, (next: string) => remember(key, next)]
}

/** A remembered yes/no choice ('1' / '0' in the store) and its setter; `fallback` until one is kept. Re-renders only when the flag flips. */
export function useRememberedBool(key: string, fallback: boolean): [boolean, (value: boolean) => void] {
  const stored = useApp((state) => state.remembered[key])
  const value = stored === undefined ? fallback : stored === '1'
  const set = useCallback((next: boolean) => remember(key, next ? '1' : '0'), [key])
  return [value, set]
}

/** A remembered JSON value and its setter; `fallback` when nothing is kept, the text does not parse or `parse` rejects it (throw to reject).
 *  Memoized on the stored string, so the value keeps its identity until that text changes; keep `fallback` and `parse` module-level. */
export function useRememberedJson<T>(key: string, fallback: T, parse?: (value: unknown) => T): [T, (value: T) => void] {
  const stored = useApp((state) => state.remembered[key])
  const value = useMemo(() => {
    if (stored === undefined) return fallback
    try {
      const raw: unknown = JSON.parse(stored)
      return parse ? parse(raw) : raw as T
    } catch { return fallback }
  }, [stored, fallback, parse])
  const set = useCallback((next: T) => remember(key, JSON.stringify(next)), [key])
  return [value, set]
}
