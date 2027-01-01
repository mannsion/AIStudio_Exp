import { createContext, useCallback, useContext, useEffect } from 'react'
import { usePersistentState } from './persistent-state.ts'

/**
 * History-aware view state (docs/design.md §10). A connected view keeps what it shows (the open
 * model, the open record) with `useRoutedState`: it is remembered like any persistent state, and
 * when the host provides a `ViewRoute` (apps/web: the hash `#/<section>/<route>`) it is also the
 * view's route — opening something pushes a history entry, Back/Forward and links set it.
 *
 * A route that says nothing (a bare `#/browse`: a host page switching to the view, a fresh load,
 * a sidebar click) shows the view as it was left and writes that back as the route, so switching
 * sections or reloading never resets anything. Each view routes one value; everything else it
 * remembers goes through `usePersistentState`.
 */
export type ViewRoute = {
  /** the view's part of the location; '' at its root */
  route: string
  /** the route was written by this app (or is a deep link), so it is what to show — even when '' */
  canonical: boolean
  /** go to a route of this view: a new history entry, or `replace` the current one */
  navigate(route: string, options?: { replace?: boolean }): void
}

const ViewRouteContext = createContext<ViewRoute | null>(null)

/** Provided by a host that has a location (apps/web); views without one just remember their state. */
export const ViewRouteProvider = ViewRouteContext.Provider

/** How a routed value is written in, and read from, a route. `format(parse(r))` must be stable. */
export type RouteCodec<T> = {
  format(value: T): string
  parse(route: string): T
  /** what to remember of a value (default: all of it); null: nothing — for a route that belongs to one tab, not to the view */
  persist?(value: T): T | null
}

export type RouteDecision<T> = {
  /** what the view shows */
  value: T
  /** the route changed what is shown (Back, a link): remember it */
  remember: boolean
  /** the route said nothing: write the remembered value back as the route (replacing the entry) */
  canonicalize?: string
}

/** The rule `useRoutedState` follows, as a pure function (see the module comment). */
export function decideRoute<T>(location: Pick<ViewRoute, 'route' | 'canonical'> | null, remembered: T, codec: RouteCodec<T>): RouteDecision<T> {
  if (!location) return { value: remembered, remember: false }
  if (location.canonical || location.route !== '') {
    const value = codec.parse(location.route)
    return { value, remember: codec.format(value) !== codec.format(remembered) }
  }
  const route = codec.format(remembered)
  return { value: remembered, remember: false, canonicalize: route }
}

export function useRoutedState<T>(key: string, initial: T, codec: RouteCodec<T>): [T, (value: T, options?: { replace?: boolean }) => void] {
  const location = useContext(ViewRouteContext)
  const [remembered, setRemembered] = usePersistentState(key, initial)
  const decision = decideRoute(location, remembered, codec)

  useEffect(() => {
    const kept = codec.persist ? codec.persist(decision.value) : decision.value
    if (decision.remember && kept !== null) setRemembered(kept)
    if (decision.canonicalize !== undefined) location?.navigate(decision.canonicalize, { replace: true })
    // the decision only changes with the location or the remembered value
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [location?.route, location?.canonical, codec.format(remembered)])

  const set = useCallback((value: T, options?: { replace?: boolean }) => {
    const kept = codec.persist ? codec.persist(value) : value
    if (kept !== null) setRemembered(kept)
    location?.navigate(codec.format(value), options)
  }, [location, codec, setRemembered])

  return [decision.value, set]
}
