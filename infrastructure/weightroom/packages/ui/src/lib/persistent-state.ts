import { type Dispatch, type RefCallback, type SetStateAction, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'

/**
 * View state that survives leaving, reloading and coming back (docs/design.md §10): every piece of
 * state a person sets while using a view — section, search text, filters, sort, toggles, view mode,
 * the open item and its version/files/image, drafts, scroll positions — goes through this module.
 * Storage is `localStorage` (per browser, a viewer convenience); storage that can't be read
 * (private window, blocked site data) just means starting fresh.
 *
 * - Keys are `<view>.<thing>` (`browse.query`, `library.selected`), stored as `weightroom:<key>`.
 * - Defaults are never written, so changing a default reaches everyone who never chose otherwise.
 * - A `scope` ties a value to what it belongs to (the open model, the active search): the value is
 *   kept only while the scope matches and starts fresh when it changes (another model, new filters).
 * - Every mounted hook with a key sees writes from the others (and from `writePersistentState`),
 *   so one view can open something in another ("Show in library").
 */

const PREFIX = 'aistudio:models:'

type Envelope = { scope: string; value: unknown }

const listeners = new Map<string, Set<() => void>>()

function load<T>(key: string, scope: string | undefined, initial: T): T {
  try {
    const raw = localStorage.getItem(PREFIX + key)
    if (raw === null) return initial
    const parsed = JSON.parse(raw) as unknown
    if (scope === undefined) return parsed as T
    const envelope = parsed as Envelope | null
    return envelope && typeof envelope === 'object' && envelope.scope === scope ? envelope.value as T : initial
  } catch {
    return initial
  }
}

function save(key: string, scope: string | undefined, value: unknown, except?: () => void) {
  try {
    if (value === undefined) localStorage.removeItem(PREFIX + key)
    else localStorage.setItem(PREFIX + key, JSON.stringify(scope === undefined ? value : { scope, value } satisfies Envelope))
  } catch {
    // storage unavailable: the state still works for this visit
  }
  for (const listener of listeners.get(key) ?? []) if (listener !== except) listener()
}

function subscribe(key: string, listener: () => void): () => void {
  let set = listeners.get(key)
  if (!set) listeners.set(key, set = new Set())
  set.add(listener)
  return () => { set.delete(listener) }
}

/** Read a persisted value outside React (e.g. before the first render). */
export function readPersistentState<T>(key: string, initial: T): T {
  return load(key, undefined, initial)
}

/** Write a persisted value from anywhere (under `scope` when the hook reading it is scoped); mounted
 *  `usePersistentState(key)` hooks pick it up at once. */
export function writePersistentState<T>(key: string, value: T | undefined, scope?: string): void {
  save(key, scope, value)
}

/** `useState` that survives leaving and reloading the page. See the module comment for keys and scopes. */
export function usePersistentState<T>(key: string, initial: T, options: { scope?: string } = {}): [T, Dispatch<SetStateAction<T>>] {
  const { scope } = options
  const initialRef = useRef(initial)
  const [state, setState] = useState(() => ({ key, scope, value: load(key, scope, initial) }))
  const dirty = useRef(false)

  // a different key or scope (another model opened): start from what was saved for it, else the default
  let current = state
  if (state.key !== key || state.scope !== scope) {
    current = { key, scope, value: load(key, scope, initialRef.current) }
    dirty.current = false
    setState(current)
  }

  const reload = useCallback(() => setState({ key, scope, value: load(key, scope, initialRef.current) }), [key, scope])

  useEffect(() => subscribe(key, reload), [key, reload])

  useEffect(() => {
    if (!dirty.current || state.key !== key || state.scope !== scope) return
    dirty.current = false
    save(key, scope, state.value, reload)
  }, [state, key, scope, reload])

  const set = useCallback<Dispatch<SetStateAction<T>>>((next) => {
    dirty.current = true
    setState((prev) => ({ ...prev, value: typeof next === 'function' ? (next as (value: T) => T)(prev.value) : next }))
  }, [])

  return [current.value, set]
}

const SCROLL_RESTORE_MS = 5000
const SCROLL_SAVE_MS = 150
const STOP_EVENTS = ['wheel', 'touchstart', 'pointerdown', 'keydown'] as const

/** The element that scrolls `node`: the nearest ancestor with `overflow-y: auto|scroll`, else the document. */
function scrollParent(node: HTMLElement): HTMLElement {
  for (let parent = node.parentElement; parent; parent = parent.parentElement) {
    const overflow = getComputedStyle(parent).overflowY
    if (overflow === 'auto' || overflow === 'scroll' || overflow === 'overlay') return parent
  }
  return (document.scrollingElement ?? document.documentElement) as HTMLElement
}

/**
 * Remember a view's scroll position. Attach the returned ref to the view's root element; the
 * position of whatever scrolls it (the app's main pane, or the page) is saved under
 * `scroll.<key>` (with `scope`, like `usePersistentState`), and restored once `ready` (its data has
 * arrived). Content that is still growing — images, the next page of an infinite grid — is
 * followed until the saved position is reachable or the person scrolls themselves. A view with
 * nothing saved (or a new scope) starts at the top.
 */
export function usePersistentScroll<E extends HTMLElement = HTMLDivElement>(key: string, options: { ready: boolean; scope?: string }): RefCallback<E> {
  // a callback ref held in state: the listener follows the element being mounted, not just the key
  const [node, setNode] = useState<E | null>(null)
  const { ready, scope } = options
  const storageKey = `scroll.${key}`

  // Layout effects: the position is set before the first paint, and the listener is gone before the
  // scroll events a view switch causes (content swapped, position clamped) can reach it.
  useLayoutEffect(() => {
    if (!ready || !node) return
    const scroller = scrollParent(node)
    const events: EventTarget = scroller === document.scrollingElement || scroller === document.documentElement ? window : scroller
    const target = load<number>(storageKey, scope, 0)
    let restoring = true
    const apply = () => {
      scroller.scrollTop = target
      if (Math.abs(scroller.scrollTop - target) <= 1) restoring = false
    }
    const stop = () => { restoring = false }
    apply()

    const growth = new ResizeObserver(() => { if (restoring) apply() })
    growth.observe(node)
    const deadline = setTimeout(stop, SCROLL_RESTORE_MS)

    let pending: ReturnType<typeof setTimeout> | undefined
    let last: number | undefined
    const flush = () => {
      clearTimeout(pending)
      pending = undefined
      if (last !== undefined) save(storageKey, scope, last || undefined)
      last = undefined
    }
    const onScroll = () => {
      if (restoring) return
      last = Math.round(scroller.scrollTop)
      clearTimeout(pending)
      pending = setTimeout(flush, SCROLL_SAVE_MS)
    }
    events.addEventListener('scroll', onScroll, { passive: true })
    for (const type of STOP_EVENTS) events.addEventListener(type, stop, { passive: true })
    return () => {
      flush()
      growth.disconnect()
      clearTimeout(deadline)
      events.removeEventListener('scroll', onScroll)
      for (const type of STOP_EVENTS) events.removeEventListener(type, stop)
    }
  }, [storageKey, scope, ready, node])

  return setNode
}
