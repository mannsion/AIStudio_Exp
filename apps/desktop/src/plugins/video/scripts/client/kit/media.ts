import { withTabSession } from '~/lib/session/tab-session'
import { itemSideUrl, itemUrl } from '../../contracts/storage'
import type { ScriptsItem } from '../../contracts/types'

/**
 * Where the browser reads an item's picture: a drawing, frame or upload is its own file (`thumb`: the small copy), a take is its
 * poster. Null for an item without a file yet (queued, running or failed) and for sound.
 */
export function itemSrc(sessionId: string, item: ScriptsItem | null, thumb = false): string | null {
  if (!item?.media || item.state !== 'ready') return null
  if (item.media.type === 'audio') return null
  if (item.media.type === 'video') return withTabSession(itemSideUrl(sessionId, item.id, item.rev, 'poster.jpg'))
  return withTabSession(itemUrl(sessionId, item.id, item.rev, thumb))
}

/** An item's own file as the browser reads it (a take's video, a drawing at full size), for this tab's workspace. */
export const itemFileUrl = (sessionId: string, item: Pick<ScriptsItem, 'id' | 'rev'>, thumb = false) => withTabSession(itemUrl(sessionId, item.id, item.rev, thumb))

/** One side of an item (a take's poster or end frame) as the browser reads it. */
export const itemSideSrc = (sessionId: string, item: Pick<ScriptsItem, 'id' | 'rev'>, side: Parameters<typeof itemSideUrl>[3]) => withTabSession(itemSideUrl(sessionId, item.id, item.rev, side))

/** The newest take of a shot that is queued or running: its run gives the shot a real percent. */
export function makingTake(items: readonly ScriptsItem[], shotId: string): ScriptsItem | null {
  let found: ScriptsItem | null = null
  for (const item of items) {
    if (item.kind !== 'take' || item.for.shot !== shotId) continue
    if (item.state !== 'queued' && item.state !== 'running') continue
    if (!found || item.createdAt > found.createdAt) found = item
  }
  return found
}

/** A run's real percent (0 to 100), or null while it reports none (bytes are downloads, not progress). */
export const jobPercent = (job: { progress?: { value: number; max: number; unit?: string } | null } | null | undefined): number | null =>
  job?.progress && job.progress.unit !== 'bytes' && job.progress.max > 0 ? Math.round(Math.min(1, job.progress.value / job.progress.max) * 100) : null
