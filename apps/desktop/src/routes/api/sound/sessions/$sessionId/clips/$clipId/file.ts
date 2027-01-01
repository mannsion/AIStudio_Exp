import { createFileRoute } from '@tanstack/react-router'

/** Streams one clip's canonical WAV or exported audio file (`?format=mp3|flac|ogg|m4a`, `?download=1`) with HTTP Range support. */
export const Route = createFileRoute('/api/sound/sessions/$sessionId/clips/$clipId/file')({
  server: {
    handlers: {
      GET: async ({ params, request }) => {
        const [{ serveClipFile }, { soundService }] = await Promise.all([
          import('~/plugins/sound/server/files'),
          import('~/plugins/sound/server/service'),
        ])
        try {
          return await serveClipFile(await soundService.store(), params.sessionId, params.clipId, request)
        } catch {
          return new Response('Not found', { status: 404 })
        }
      },
      HEAD: async ({ params, request }) => {
        const [{ serveClipFile }, { soundService }] = await Promise.all([
          import('~/plugins/sound/server/files'),
          import('~/plugins/sound/server/service'),
        ])
        try {
          return await serveClipFile(await soundService.store(), params.sessionId, params.clipId, request)
        } catch {
          return new Response('Not found', { status: 404 })
        }
      },
    },
  },
})
