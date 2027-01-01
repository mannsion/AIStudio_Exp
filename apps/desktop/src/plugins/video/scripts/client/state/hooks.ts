import { useCallback, useContext, useMemo, useSyncExternalStore } from 'react'
import type { ImageJob } from '~/lib/image-runs/types'
import { usePluginHost } from '~/lib/plugins/host/context'
import type { EntityKind, ScriptsItem } from '../../contracts/types'
import type { DerivedShot } from '../../domain/derive'
import { SessionContext, type SessionContextValue, StateContext, type StateContextValue } from './context'
import { parseRemembered, readSessionKey, rememberedShape, writeSessionKey } from './remembered'
import { jobShape, liveJob, liveJobs, livePreview, NO_JOBS, subscribeJob, subscribeJobs, subscribeJobShape } from './stores'

export type { ScriptsActions } from './context'

/**
 * The hooks every part of the Scripts page uses, implemented against the contexts the provider fills (provider.tsx). They are the
 * whole surface: a view never reaches into the stores, the host or the server functions itself.
 */

function useSession(): SessionContextValue {
  const value = useContext(SessionContext)
  if (!value) throw new Error('Scripts views need an open script.')
  return value
}

/** The open script as the page reads it: the view, the session and its items, every shot derived, the actions and any load error. */
export function useScripts(): StateContextValue {
  const value = useContext(StateContext)
  if (!value) throw new Error('Scripts views need an open script.')
  return value
}

/** One shot's derivation (its states, inputs, prompt and readiness), or null. */
export function useDerived(shotId: string | null): DerivedShot | null {
  const { derived } = useScripts()
  return shotId ? derived.get(shotId) ?? null : null
}

/** One pool item by id, or null. */
export function useItem(itemId: string | null | undefined): ScriptsItem | null {
  const { index } = useScripts()
  return itemId ? index.byId.get(itemId) ?? null : null
}

// ---- Remembered view state ------------------------------------------------------------------------------------

/**
 * A remembered choice of this script, as JSON (`fallback` until one is kept: keep it at module level). The part redraws only when
 * its own key changes, never for another key of the script; the setter keeps its identity.
 */
export function useRemembered<T>(key: string, fallback: T): [T, (value: T) => void] {
  const { sessionId } = useSession()
  const host = usePluginHost()
  const read = () => readSessionKey(host, sessionId, key) ?? ''
  const text = useSyncExternalStore(host.subscribe, read, read)
  // the text is what changes; `fallback` is a constant at the call site
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const value = useMemo(() => rememberedShape(parseRemembered<unknown>(text, fallback), fallback), [text])
  const set = useCallback((next: T) => writeSessionKey(host, sessionId, key, JSON.stringify(next)), [host, sessionId, key])
  return [value, set]
}

export type ScriptsViewId = 'script' | 'shots' | 'world' | 'timeline' | 'film' | 'made' | 'focus'
const VIEW_IDS: readonly string[] = ['script', 'shots', 'world', 'timeline', 'film', 'made', 'focus']

/** The view in front, remembered per script (Script until one is chosen). */
export function useScriptsView(): [ScriptsViewId, (view: ScriptsViewId) => void] {
  const [stored, setStored] = useRemembered<string>('view', 'script')
  const view = VIEW_IDS.includes(stored) ? stored as ScriptsViewId : 'script'
  return useMemo<[ScriptsViewId, (view: ScriptsViewId) => void]>(() => [view, setStored], [view, setStored])
}

/** The selected shot (what Shot focus shows and the Outline marks), remembered per script. */
export function useSelectedShot(): [string | null, (shotId: string | null) => void] {
  const [stored, setStored] = useRemembered<string | null>('shot', null)
  const { session } = useScripts()
  // a shot that was deleted since reads as none
  const shotId = stored && session?.shots.some((shot) => shot.id === stored) ? stored : null
  return useMemo<[string | null, (shotId: string | null) => void]>(() => [shotId, setStored], [shotId, setStored])
}

/** Selects a shot and shows Shot focus (the Outline, the boards and the Script view's blocks all open a shot this way). */
export function useOpenShot(): (shotId: string) => void {
  const [, setShot] = useRemembered<string | null>('shot', null)
  const [, setView] = useRemembered<string>('view', 'script')
  return useCallback((shotId: string) => { setShot(shotId); setView('focus') }, [setShot, setView])
}

export type WorldFocus = { kind: EntityKind; entity: string | null }
const WORLD_FALLBACK: WorldFocus = { kind: 'character', entity: null }

/** The World view's tab and entity, remembered per script; the Outline and the chips open it. */
export function useWorldFocus(): [WorldFocus, (focus: WorldFocus) => void] {
  return useRemembered<WorldFocus>('world', WORLD_FALLBACK)
}

// ---- Live progress ----------------------------------------------------------------------------------------------

const unfollowed = () => {}

/** One item's live run (a drawing, a frame or a take being made), by the item's id, or null while none runs. Only the caller redraws as it moves. */
export function useJob(itemId: string | null | undefined): ImageJob | null {
  const { sessionId } = useSession()
  const subscribe = useCallback((listener: () => void) => itemId ? subscribeJob(sessionId, itemId, listener) : unfollowed, [sessionId, itemId])
  const read = useCallback(() => itemId ? liveJob(sessionId, itemId) : undefined, [sessionId, itemId])
  return useSyncExternalStore(subscribe, read, read) ?? null
}

/** One take's latest preview frame while it renders, as a `data:` URL, or null. Only the caller redraws as frames arrive. */
export function usePreview(itemId: string | null | undefined): { url: string } | null {
  const { sessionId } = useSession()
  const subscribe = useCallback((listener: () => void) => itemId ? subscribeJob(sessionId, itemId, listener) : unfollowed, [sessionId, itemId])
  const read = useCallback(() => itemId ? livePreview(sessionId, itemId) : undefined, [sessionId, itemId])
  const frame = useSyncExternalStore(subscribe, read, read)
  return useMemo(() => frame ? { url: `data:${frame.mime};base64,${frame.data}` } : null, [frame])
}

/**
 * Whether an item has a run going, as a function: it is a new function when a run starts, ends or changes stage (so what is
 * derived from it, a shot's status, is made again then), never for a run's progress.
 */
export function useRunning(): (itemId: string) => boolean {
  const { sessionId } = useSession()
  const subscribe = useCallback((listener: () => void) => subscribeJobShape(sessionId, listener), [sessionId])
  const read = useCallback(() => jobShape(sessionId), [sessionId])
  const runs = useSyncExternalStore(subscribe, read, read)
  return useCallback((itemId: string) => runs.some((job) => job.running && (job.ownerId === itemId || job.outputId === itemId)), [runs])
}

/** Every live run of the script, oldest first: a new list on every move of any of them (for a summary such as the work chip, never a grid). */
export function useJobs(): readonly ImageJob[] {
  const { sessionId } = useSession()
  const subscribe = useCallback((listener: () => void) => subscribeJobs(sessionId, listener), [sessionId])
  const read = useCallback(() => liveJobs(sessionId), [sessionId])
  return useSyncExternalStore(subscribe, read, () => NO_JOBS)
}
