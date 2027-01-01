import { createFileRoute } from '@tanstack/react-router'
import * as v from 'valibot'
import { mediaData, mediaThumb } from '~/plugins/video/scratch/contracts/storage'
import { scratchIdSchema } from '~/plugins/video/scratch/contracts/validation'

/**
 * A media item's file, streamed with HTTP Range so the player can seek; `?thumb=1` sends its poster or thumbnail (the file
 * itself when it has none), `?download=1` sends it as a file. With `?v=<n>` the answer never changes, so the browser keeps it.
 */
export const Route = createFileRoute('/api/video/$sessionId/media/$mediaId')({
  server: {
    handlers: {
      GET: async ({ params, request }) => {
        if (![params.sessionId, params.mediaId].every((id) => v.is(scratchIdSchema, id))) return new Response('Not found', { status: 404 })
        try {
          const [{ scratchStore }, { serveFile }] = await Promise.all([import('~/plugins/video/scratch/server/store'), import('~/plugins/video/scratch/server/stream')])
          const item = await scratchStore.mediaItem(params.sessionId, params.mediaId)
          if (!item?.file) return new Response('Not found', { status: 404 })
          const query = new URL(request.url).searchParams
          const cache = query.has('v') ? 'private, max-age=31536000, immutable' : 'private, no-cache'
          if (query.get('thumb') === '1') {
            const thumb = mediaThumb(params.sessionId, params.mediaId)
            if (await scratchStore.stat(thumb)) return await serveFile(scratchStore, thumb, request, { type: 'image/jpeg', cache })
            // a picture without a thumbnail shows as itself; a video or sound has no picture to show
            if (item.kind !== 'picture') return new Response('Not found', { status: 404 })
          }
          const download = query.get('download') === '1'
          return await serveFile(scratchStore, mediaData(params.sessionId, params.mediaId, item.file.ext), request, {
            type: item.file.type, download: download ? `${item.label.replace(/[^\w.\- ]+/g, '_') || 'media'}.${item.file.ext}` : null, cache,
          })
        } catch (error) {
          const { StorageLockedError } = await import('~/server/storage/file-store')
          return new Response(error instanceof Error ? error.message : 'Unreadable file', { status: error instanceof StorageLockedError ? 423 : 500 })
        }
      },
    },
  },
})
