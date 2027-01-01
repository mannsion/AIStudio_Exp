import { queryOptions } from '@tanstack/react-query'
import type { HubEvent } from '~/lib/events/contract'
import { withTabSession } from '~/lib/session/tab-session'
import type { LiveState } from '../contracts/types'
import { charactersApi } from './api'

/**
 * The plugin's queries, refreshed by the hub's `characters.changed` and `characters.live` events (backplane contract), never polled.
 * The events name these resources (src/lib/events/resources.ts `changedBy`): `characters.changed` changes `characters:<id>/`,
 * `characters.live` changes `characters-live:<id>/`. The list reads every character; a character and its live state read their own.
 */
export const characterResource = (id: string) => `characters:${id}/`
export const liveResource = (id: string) => `characters-live:${id}/`

export const listQuery = () => queryOptions({
  queryKey: ['characters', 'list'], queryFn: () => charactersApi.list(), meta: { reads: ['characters:'] },
})

export const characterQuery = (id: string) => queryOptions({
  queryKey: ['characters', 'character', id], queryFn: () => charactersApi.get(id), meta: { reads: [characterResource(id)] },
})

export const liveQuery = (id: string) => queryOptions({
  queryKey: ['characters', 'live', id], queryFn: () => charactersApi.live(id),
  meta: {
    reads: [liveResource(id)],
    // the event carries the whole live state: it replaces the cached one without a refetch
    apply: (_data: unknown, event: HubEvent) =>
      event.topic === 'characters.live' && event.payload.characterId === id ? event.payload as unknown as LiveState : undefined,
  },
})

/**
 * A live preview's address as the browser loads it, picture or GLB alike: the server sends the bare file route (a run's `live/`
 * file), so the tab session is added here; a `#node=` part stays after it.
 */
export function previewUrl(url: string): string {
  if (!url.startsWith('/') || /[?&]session=/.test(url)) return url
  const at = url.indexOf('#')
  return at < 0 ? withTabSession(url) : `${withTabSession(url.slice(0, at))}${url.slice(at)}`
}
