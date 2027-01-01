import type { Query } from '@tanstack/react-query'
import type { HubEvent } from './events/contract'

/**
 * Every query states where it belongs and how it stays current:
 *
 * - `scope: 'app'` marks state that belongs to the app, not to the open workspace (a workspace switch keeps it).
 * - `reads` lists the resources it reads (src/lib/events/resources.ts); an event changing one refreshes it.
 * - `apply` brings its data up to date from the event itself when it can (live progress), returning the new
 *   data (the same object when nothing changed); `undefined` means refetch.
 */
export type QueryMeta = {
  scope?: 'app'
  reads?: readonly string[]
  apply?: (data: unknown, event: HubEvent) => unknown
}

declare module '@tanstack/react-query' {
  interface Register {
    queryMeta: QueryMeta
  }
}

/** Queries declare app scope where they are defined; everything else belongs to the open workspace. */
export const APP_SCOPE = { scope: 'app' } as const

/** A workspace switch drops only workspace-scoped data, so app-level gates keep their state. */
export function workspaceScoped(query: Query): boolean {
  return query.meta?.scope !== 'app'
}

/** An `apply` for a query whose data is one value of a typed event payload. */
export function applying<T>(apply: (data: T, event: HubEvent) => T | undefined): QueryMeta['apply'] {
  return apply as QueryMeta['apply']
}
