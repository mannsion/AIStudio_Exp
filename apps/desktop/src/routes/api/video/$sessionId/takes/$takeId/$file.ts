import { createFileRoute } from '@tanstack/react-router'
import * as v from 'valibot'
import { TAKE_FILES, takeClip, takeLast, takePoster, takeSheet, type TakeFileKind } from '~/plugins/video/scratch/contracts/storage'
import { scratchIdSchema } from '~/plugins/video/scratch/contracts/validation'

const FILES: Record<TakeFileKind, { path: (sessionId: string, takeId: string) => string; type: string }> = {
  clip: { path: takeClip, type: 'video/mp4' }, poster: { path: takePoster, type: 'image/jpeg' }, last: { path: takeLast, type: 'image/png' }, sheet: { path: takeSheet, type: 'image/png' },
}

/**
 * A take's clip (MP4, streamed with HTTP Range so the player can seek), poster, last frame or contact sheet; `?download=1` sends
 * the file as a download. The last frame is made on first request (the media service cuts it from the clip) and kept beside it.
 */
export const Route = createFileRoute('/api/video/$sessionId/takes/$takeId/$file')({
  server: {
    handlers: {
      GET: async ({ params, request }) => {
        const file = params.file as TakeFileKind
        if (![params.sessionId, params.takeId].every((id) => v.is(scratchIdSchema, id)) || !(TAKE_FILES as readonly string[]).includes(file)) return new Response('Not found', { status: 404 })
        try {
          const [{ scratchStore }, { scratchJobs }, { serveFile }] = await Promise.all([
            import('~/plugins/video/scratch/server/store'), import('~/plugins/video/scratch/server/jobs'), import('~/plugins/video/scratch/server/stream'),
          ])
          const { path, type } = FILES[file]
          const target = path(params.sessionId, params.takeId)
          if (!await scratchStore.stat(target)) {
            if (file === 'last') await scratchJobs.lastFrame(params.sessionId, params.takeId)
            else if (file === 'poster') await scratchJobs.poster(params.sessionId, params.takeId)
            else if (file === 'sheet') await scratchJobs.sheets(params.sessionId, params.takeId)
          }
          const query = new URL(request.url).searchParams
          const download = query.get('download') === '1'
          return await serveFile(scratchStore, target, request, {
            type, download: download ? `take-${params.takeId.slice(0, 8)}.${type === 'video/mp4' ? 'mp4' : type === 'image/jpeg' ? 'jpg' : 'png'}` : null,
            cache: query.has('v') ? 'private, max-age=31536000, immutable' : 'private, no-cache',
          })
        } catch (error) {
          const { StorageLockedError } = await import('~/server/storage/file-store')
          return new Response(error instanceof Error ? error.message : 'Unreadable file', { status: error instanceof StorageLockedError ? 423 : 500 })
        }
      },
    },
  },
})
