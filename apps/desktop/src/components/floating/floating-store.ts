import { useSelector } from '@tanstack/react-store'
import { Store } from '@tanstack/store'
import type { LucideIcon } from 'lucide-react'
import type { ReactNode } from 'react'
import type { AppPolicies } from '~/lib/policies/schema'

export type FloatingGeometry = { x: number; y: number; width: number; height: number }

export type FloatingWindowOptions = {
  /** Stable key. Opening an id that is already open replaces its content/title and brings it to the front (keeps its geometry). */
  id: string
  title: string
  icon?: LucideIcon
  /** Rendered inside the window body. */
  content: ReactNode
  /** Extra header controls, left of the window's own buttons. */
  actions?: ReactNode
  /** Windows in the same group open where the last one of that group was closed or moved (same size), cascaded by 24px when another window of the group is open at that spot. */
  group?: string
  /** Size for the first window of a group (default 520×640), clamped to the viewport. */
  size?: { width: number; height: number }
  minSize?: { width: number; height: number } // default 280×200
}

export type FloatingWindow = FloatingWindowOptions & FloatingGeometry & { z: number; maximized: boolean }

type FloatingState = { windows: FloatingWindow[]; nextZ: number; groups: Record<string, FloatingGeometry> }
type ViewportSize = { width: number; height: number }

export type FloatingPolicy = AppPolicies['ui']['floating']

const clampValue = (value: number, min: number, max: number) => Math.min(Math.max(value, min), max)

/** Keeps a window's header reachable and its size within [minSize, viewport], regardless of how the geometry got here (drag, resize, or a shrunk viewport). */
export function clampGeometry(
  geometry: FloatingGeometry,
  viewport: ViewportSize,
  policy: FloatingPolicy,
  minSize: { width: number; height: number } = { width: policy.minWidth, height: policy.minHeight },
): FloatingGeometry {
  const width = clampValue(geometry.width, minSize.width, Math.max(viewport.width, minSize.width))
  const height = clampValue(geometry.height, minSize.height, Math.max(viewport.height, minSize.height))
  const minVisible = Math.min(policy.headerVisible, width)
  const x = clampValue(geometry.x, minVisible - width, Math.max(viewport.width - minVisible, 0))
  const y = clampValue(geometry.y, 0, Math.max(viewport.height - policy.headerHeight, 0))
  return { x, y, width, height }
}

/**
 * Where a new window of this id should appear: centered at its default/requested size the first
 * time its group is used, or at the group's remembered spot afterward — cascaded by 24px while
 * another open window of the group already sits there.
 */
export function placeFloatingWindow(
  options: Pick<FloatingWindowOptions, 'group' | 'size' | 'minSize'>,
  groups: Record<string, FloatingGeometry>,
  openWindows: FloatingWindow[],
  viewport: ViewportSize,
  policy: FloatingPolicy,
): FloatingGeometry {
  const minSize = options.minSize ?? { width: policy.minWidth, height: policy.minHeight }
  const remembered = options.group ? groups[options.group] : undefined
  if (remembered) {
    let geometry = remembered
    const occupied = (candidate: FloatingGeometry) =>
      openWindows.some((entry) => entry.group === options.group && entry.x === candidate.x && entry.y === candidate.y)
    while (occupied(geometry)) geometry = { ...geometry, x: geometry.x + policy.cascadeOffset, y: geometry.y + policy.cascadeOffset }
    return clampGeometry(geometry, viewport, policy, minSize)
  }
  const size = options.size ?? { width: policy.width, height: policy.height }
  const width = clampValue(size.width, minSize.width, Math.max(viewport.width, minSize.width))
  const height = clampValue(size.height, minSize.height, Math.max(viewport.height, minSize.height))
  return clampGeometry({ x: (viewport.width - width) / 2, y: (viewport.height - height) / 2, width, height }, viewport, policy, minSize)
}

/** Re-clamps every window after the viewport changes size, e.g. on window resize. */
export function reclampFloatingWindows(windows: FloatingWindow[], viewport: ViewportSize, policy: FloatingPolicy): FloatingWindow[] {
  return windows.map((entry) => ({ ...entry, ...clampGeometry(entry, viewport, policy, entry.minSize) }))
}

export const floatingStore = new Store<FloatingState>({ windows: [], nextZ: 1, groups: {} })

export function useFloatingWindows<T>(selector: (state: FloatingState) => T): T {
  return useSelector(floatingStore, selector)
}

// SSR has no viewport; the store actions below only run client-side anyway, but fall back to a
// reasonable desktop size rather than throw.
function currentViewport(policy: FloatingPolicy): ViewportSize {
  if (typeof window === 'undefined') return { width: policy.viewportWidth, height: policy.viewportHeight }
  return { width: window.innerWidth, height: window.innerHeight }
}

export function openFloatingWindow(options: FloatingWindowOptions, policy: FloatingPolicy) {
  floatingStore.setState((state) => {
    const z = state.nextZ
    const existingIndex = state.windows.findIndex((entry) => entry.id === options.id)
    if (existingIndex !== -1) {
      const windows = state.windows.slice()
      windows[existingIndex] = { ...windows[existingIndex]!, ...options, z }
      return { ...state, windows, nextZ: z + 1 }
    }
    const geometry = placeFloatingWindow(options, state.groups, state.windows, currentViewport(policy), policy)
    const created: FloatingWindow = { ...options, ...geometry, z, maximized: false }
    return { ...state, windows: [...state.windows, created], nextZ: z + 1 }
  })
}

export function closeFloatingWindow(id: string) {
  floatingStore.setState((state) => {
    const entry = state.windows.find((entry) => entry.id === id)
    if (!entry) return state
    const groups = entry.group
      ? { ...state.groups, [entry.group]: { x: entry.x, y: entry.y, width: entry.width, height: entry.height } }
      : state.groups
    return { ...state, groups, windows: state.windows.filter((candidate) => candidate.id !== id) }
  })
}

export function focusFloatingWindow(id: string) {
  floatingStore.setState((state) => {
    if (!state.windows.some((entry) => entry.id === id)) return state
    const z = state.nextZ
    return { ...state, nextZ: z + 1, windows: state.windows.map((entry) => entry.id === id ? { ...entry, z } : entry) }
  })
}

export function moveFloatingWindow(id: string, geometry: Partial<FloatingGeometry>, policy: FloatingPolicy) {
  floatingStore.setState((state) => {
    const entry = state.windows.find((entry) => entry.id === id)
    if (!entry) return state
    const next = clampGeometry({ ...entry, ...geometry }, currentViewport(policy), policy, entry.minSize)
    const groups = entry.group ? { ...state.groups, [entry.group]: next } : state.groups
    return { ...state, groups, windows: state.windows.map((candidate) => candidate.id === id ? { ...candidate, ...next } : candidate) }
  })
}

export function toggleFloatingMaximized(id: string) {
  floatingStore.setState((state) => ({
    ...state,
    windows: state.windows.map((entry) => entry.id === id ? { ...entry, maximized: !entry.maximized } : entry),
  }))
}

export function closeFloatingWindows(predicate: (window: FloatingWindow) => boolean) {
  floatingStore.setState((state) => {
    const groups = { ...state.groups }
    for (const entry of state.windows) {
      if (predicate(entry) && entry.group) groups[entry.group] = { x: entry.x, y: entry.y, width: entry.width, height: entry.height }
    }
    return { ...state, groups, windows: state.windows.filter((entry) => !predicate(entry)) }
  })
}
