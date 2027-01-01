/**
 * A plugin's center-tab label from a list of routes.
 *
 * Swap in, in the plugin module: `TabLabel: defineTabLabel([...], 'Boards')`.
 *   const BoardTabLabel = defineTabLabel([
 *     { match: (path) => /^\/image\/edit\/bulk\/([^/?]+)/.exec(path)?.[1] ?? null,
 *       useName: (id) => useQuery(editBoardsQuery).data?.find((board) => board.id === id)?.name, fallback: 'Board' },
 *   ], 'Boards')
 * The first route whose `match` returns an id wins (use '' for a route with no id); `useName` is a hook, called only by that
 * route's own component, so routes may use different hooks. `fallback` shows while the name is unknown; `defaultLabel` when no
 * route matches.
 * `title` is the tooltip: a fixed text, or a function of the id and the name (the label then shows it as a hover title). `path` arrives with its query string: `match` strips it if it needs to.
 */
import type { LucideIcon } from 'lucide-react'
import type { ComponentType } from 'react'

export interface TabLabelRoute {
  /** The id in this path, or null when the route is not this one. */
  match: (path: string) => string | null
  /** A hook: the name for the id, undefined while unknown. Omit for a fixed label. */
  useName?: (id: string) => string | undefined
  fallback: string
  /** The label's tooltip. */
  title?: string | ((id: string, name: string | undefined) => string)
  icon?: LucideIcon
}

function RouteLabel({ route, id }: { route: TabLabelRoute; id: string }) {
  const name = route.useName?.(id)
  const Icon = route.icon
  const title = typeof route.title === 'function' ? route.title(id, name) : route.title
  return <span title={title}>{Icon ? <Icon className="mr-1 inline size-3.5 shrink-0 align-text-bottom" /> : null}{name || route.fallback}</span>
}

export function defineTabLabel(routes: readonly TabLabelRoute[], defaultLabel = ''): ComponentType<{ path: string }> {
  return function TabLabel({ path }: { path: string }) {
    for (let index = 0; index < routes.length; index++) {
      const id = routes[index]!.match(path)
      // keyed by position, so a route's hook always runs in the same component
      if (id !== null) return <RouteLabel key={index} route={routes[index]!} id={id} />
    }
    return <>{defaultLabel}</>
  }
}
