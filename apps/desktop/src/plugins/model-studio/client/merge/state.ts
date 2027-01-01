import { useCallback } from 'react'
import { usePluginHostSelector, usePluginRemembered, usePluginRememberedBool, usePluginRememberedJson } from '~/lib/plugins/host/context'

/** Every Merge Exp path: /studio/merge and /studio/merge/$experimentId. */
const MERGE_ROUTE = /^\/studio\/merge(?:\/|$)/
/** The experiment the route shows (/studio/merge/$experimentId). */
const MERGE_EXPERIMENT_ROUTE = /^\/studio\/merge\/([^/]+)\/?$/

/** Whether a path is a Merge Exp page (the right dock then shows the Merge agent). */
export const isMergePath = (pathname: string) => MERGE_ROUTE.test(pathname)

/** The experiment id of a path, or '' when the path names none. */
export function experimentOfPath(pathname: string): string {
  const id = MERGE_EXPERIMENT_ROUTE.exec(pathname.split('?')[0]!)?.[1]
  return id ? decodeURIComponent(id) : ''
}

/** The experiment the open page shows, '' elsewhere. */
export function useCurrentMergeExperimentId(): string {
  return experimentOfPath(usePluginHostSelector((state) => state.location.pathname))
}

/*
 * Remembered view state (plugin-remembered values, so every choice survives a reload and none is written to browser storage):
 * the experiment last opened in each workspace, which cards are open, pane sizes, the inspector's tab, the canvas zoom and
 * the plot and optimizer in view. What belongs to an experiment itself (its recipe, tests, the candidate in view, the open
 * tab, the selected operation, the overlay) is stored with it (`experiment.view`).
 */

export type MergeCardId = 'ingredients' | 'method' | 'weights' | 'components' | 'loras' | 'output'

const CARD_OPEN: Record<MergeCardId, boolean> = { ingredients: true, method: true, weights: true, components: false, loras: false, output: false }

/** Whether a card of the recipe column is open, and its setter. */
export function useCardOpen(card: MergeCardId): [boolean, (open: boolean) => void] {
  return usePluginRememberedBool(`merge.card.${card}`, CARD_OPEN[card])
}

/** The experiment last opened in this workspace (opened again from the tree item), and its setter. */
export function useRememberedExperiment(): [string, (id: string) => void] {
  const storeId = usePluginHostSelector((state) => state.workspace?.storeId) ?? ''
  return usePluginRemembered(`merge.experiment.${storeId}`, '')
}

/** The component the weights card edits ('model', 'text_encoder', 'vae'), and its setter. */
export function useWeightsComponent(): [string, (component: string) => void] {
  return usePluginRemembered('merge.weights.component', 'model')
}

/** A remembered number, clamped on the way out. */
export function useRememberedNumber(key: string, fallback: number, min = -Infinity, max = Infinity): [number, (value: number) => void] {
  const [stored, remember] = usePluginRemembered(key, '')
  const parsed = stored === '' ? NaN : Number(stored)
  const value = Number.isFinite(parsed) ? Math.min(max, Math.max(min, parsed)) : fallback
  const set = useCallback((next: number) => remember(String(Math.round(next * 100) / 100)), [remember])
  return [value, set]
}

export const INSPECTOR_WIDTH = { fallback: 460, min: 340, max: 760 }
export const INSPECTOR_HEIGHT = { fallback: 340, min: 200, max: 640 }

/** The Build tab's inspector width (three panes) and height (inspector under the canvas), each its own remembered size. */
export function useInspectorWidth() {
  return useRememberedNumber('merge.pane.inspector.width', INSPECTOR_WIDTH.fallback, INSPECTOR_WIDTH.min, INSPECTOR_WIDTH.max)
}
export function useInspectorHeight() {
  return useRememberedNumber('merge.pane.inspector.height', INSPECTOR_HEIGHT.fallback, INSPECTOR_HEIGHT.min, INSPECTOR_HEIGHT.max)
}

/** The ingredients strip as full cards or as slim pills. */
export function useIngredientsCompact() {
  return usePluginRememberedBool('merge.ingredients.compact', false)
}

/** The inspector's open tab (Operation, Weights, Rules, Tensors), per experiment. */
export function useInspectorTab(experiment: string): [string, (tab: string) => void] {
  return usePluginRemembered(`merge.inspector.tab.${experiment}`, 'operation')
}

/** The canvas zoom (percent), per experiment. */
export function useCanvasZoom(experiment: string) {
  return useRememberedNumber(`merge.canvas.zoom.${experiment}`, 100, 40, 200)
}

export type CanvasViewport = { x: number; y: number; z: number }
const isViewport = (value: unknown): value is CanvasViewport => typeof value === 'object' && value !== null && ['x', 'y', 'z'].every((key) => typeof (value as Record<string, unknown>)[key] === 'number')

/** Where the recipe canvas was left (pan and zoom), per experiment; null before it was ever moved. */
export function useCanvasViewport(experiment: string): [CanvasViewport | null, (viewport: CanvasViewport) => void] {
  return usePluginRememberedJson<CanvasViewport | null>(`merge.canvas.viewport.${experiment}`, null, (value): value is CanvasViewport | null => value === null || isViewport(value))
}

/** The plot in view in the XY Plot tab, per experiment ('' for none). */
export function usePlotSelection(experiment: string): [string, (plot: string) => void] {
  return usePluginRemembered(`merge.plot.selected.${experiment}`, '')
}

/** The optimizer run in view in the Optimize tab, per experiment ('' for none). */
export function useOptimizeSelection(experiment: string): [string, (run: string) => void] {
  return usePluginRemembered(`merge.optimize.selected.${experiment}`, '')
}

const RECENT_MAX = 8
const isStrings = (value: unknown): value is string[] => Array.isArray(value) && value.every((item) => typeof item === 'string')
const NO_RECENT: string[] = []

/** The command palette's recent actions, newest first, and a function that records one. */
export function useRecentActions(): [string[], (id: string) => void] {
  const [recent, setRecent] = usePluginRememberedJson<string[]>('merge.palette.recent', NO_RECENT, isStrings)
  const note = useCallback((id: string) => setRecent([id, ...recent.filter((item) => item !== id)].slice(0, RECENT_MAX)), [recent, setRecent])
  return [recent, note]
}

/**
 * Page-level commands the tabs may listen for (`window` event `merge:command`, detail `{ command }`): `compare` (open the compare
 * viewer on the two ticked test columns), `fit` (fit the canvas), `focus-search` (a tab focuses its search box; any element with
 * `data-merge-search` is focused first by the page). A listener that handles a command calls `event.preventDefault()`.
 */
export type MergeCommand = 'compare' | 'fit' | 'focus-search' | 'trace' | 'save'

/** Sends a command to the tabs; true when one handled it. */
export function sendMergeCommand(command: MergeCommand): boolean {
  const event = new CustomEvent('merge:command', { detail: { command }, cancelable: true })
  window.dispatchEvent(event)
  return event.defaultPrevented
}
