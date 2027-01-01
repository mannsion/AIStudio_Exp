import { createFileRoute } from '@tanstack/react-router'
import * as v from 'valibot'
import { itemFile } from '~/plugins/video/scripts/contracts/storage'

/** Ids name folders and files (pool/<item>/…): letters, digits, dashes and underscores only, as the page's server functions take them. */
const idSchema = v.pipe(v.string(), v.regex(/^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$/))

/** A parsed `Range: bytes=…` header against a file of `size` bytes: the inclusive range, 'all', or 'bad' (unsatisfiable). */
function parseRange(header: string | null, size: number): { start: number; end: number } | 'all' | 'bad' {
  if (!header) return 'all'
  const match = /^bytes=(\d*)-(\d*)$/.exec(header.trim())
  if (!match || (match[1] === '' && match[2] === '')) return 'all'
  let start: number
  let end: number
  if (match[1] === '') {
    // a suffix: the last N bytes
    const length = Number(match[2])
    if (length <= 0) return 'bad'
    start = Math.max(0, size - length)
    end = size - 1
  } else {
    start = Number(match[1])
    end = match[2] === '' ? size - 1 : Math.min(Number(match[2]), size - 1)
  }
  return start >= size || start > end ? 'bad' : { start, end }
}

/**
 * A Scripts pool item's media, by `?rev=<n>` (a revision the item has; any other value means its current one).
 * Streamed with HTTP Range so a player can seek. `?thumb=<edge>` sends a picture as a gallery thumbnail fitting that many pixels
 * (a JPEG, or a PNG with transparency, through the shared thumbnail cache) and a clip as its poster; `?download=1` sends the
 * file as a download. A revision that was named never changes, so the browser keeps it.
 */
export const Route = createFileRoute('/api/scripts/$sessionId/items/$itemId')({
  server: {
    handlers: {
      GET: async ({ params, request }) => {
        if (![params.sessionId, params.itemId].every((id) => v.is(idSchema, id))) return new Response('Not found', { status: 404 })
        const { sessionId, itemId } = params
        try {
          const { scriptsStore } = await import('~/plugins/video/scripts/server/store')
          const item = await scriptsStore.item(sessionId, itemId)
          const media = item?.media
          if (!item || !media) return new Response('Not found', { status: 404, headers: { 'cache-control': 'no-store' } })
          const query = new URL(request.url).searchParams
          const asked = Number(query.get('rev'))
          const named = query.has('rev') && Number.isInteger(asked) && asked >= 0 && asked <= item.rev
          const rev = named ? asked : item.rev
          const cache = named ? 'private, max-age=31536000, immutable' : 'private, no-cache'

          if (query.has('thumb')) {
            if (media.type === 'video') {
              const poster = await scriptsStore.readItemSide(sessionId, itemId, rev, 'poster.jpg')
              if (!poster) return new Response('Not found', { status: 404, headers: { 'cache-control': 'no-store' } })
              return new Response(poster as Uint8Array<ArrayBuffer>, { headers: { 'content-type': 'image/jpeg', 'cache-control': cache } })
            }
            if (media.type !== 'image') return new Response('Not found', { status: 404 })
            const [{ readPolicies }, { thumbnail, thumbnailCache }, { activeFileStore }] = await Promise.all([
              import('~/server/policies/store'), import('~/server/image-runs/thumbnail'), import('~/server/workspaces/session'),
            ])
            const { edges, quality, cacheBytes } = (await readPolicies()).ui.gallery.thumbnails
            // a thumbnail is the smallest edge the policy offers (`?thumb=<edge>` asks for a larger one)
            const edge = Number(query.get('thumb')) || 1
            const size = edges.find((value) => value >= edge) ?? edges.at(-1)!
            const workspace = activeFileStore()
            const key = `${workspace.key}\n${workspace.incarnation ?? ''}\nscripts:${sessionId}/${itemId}@${rev}@${size}`
            const made = await thumbnailCache.get(key, cacheBytes, () => scriptsStore.readItemMedia(sessionId, itemId, rev),
              // a picture the codec cannot read (not an 8-bit PNG) goes out as it is
              (png) => thumbnail(png, size, quality) ?? { bytes: png, type: media.contentType === 'image/jpeg' ? 'image/jpeg' : 'image/png' })
            if (!made) return new Response('Not found', { status: 404, headers: { 'cache-control': 'no-store' } })
            return new Response(made.bytes as Uint8Array<ArrayBuffer>, { headers: { 'content-type': made.type, 'cache-control': cache } })
          }

          const path = itemFile(sessionId, itemId, rev, media.ext)
          const info = await scriptsStore.stat(path)
          if (!info) return new Response('Not found', { status: 404, headers: { 'cache-control': 'no-store' } })
          const name = item.label.replace(/[^\w.\- ]+/g, '_') || 'item'
          const headers: Record<string, string> = {
            'content-type': media.contentType, 'accept-ranges': 'bytes', 'cache-control': cache,
            ...query.get('download') === '1' ? { 'content-disposition': `attachment; filename="${name}.${media.ext}"` } : {},
          }
          const range = parseRange(request.headers.get('range'), info.size)
          if (range === 'bad') return new Response(null, { status: 416, headers: { ...headers, 'content-range': `bytes */${info.size}` } })
          const body = await scriptsStore.open(path, range === 'all' ? undefined : range)
          if (!body) return new Response('Not found', { status: 404, headers: { 'cache-control': 'no-store' } })
          if (range === 'all') return new Response(body, { status: 200, headers: { ...headers, 'content-length': String(info.size) } })
          return new Response(body, { status: 206, headers: { ...headers, 'content-length': String(range.end - range.start + 1), 'content-range': `bytes ${range.start}-${range.end}/${info.size}` } })
        } catch (error) {
          const { StorageLockedError } = await import('~/server/storage/file-store')
          return new Response(error instanceof Error ? error.message : 'Unreadable file', { status: error instanceof StorageLockedError ? 423 : 500 })
        }
      },
    },
  },
})
