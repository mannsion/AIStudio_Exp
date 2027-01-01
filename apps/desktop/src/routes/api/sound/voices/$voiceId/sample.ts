import { createFileRoute } from '@tanstack/react-router'

/** Streams one saved Voice Bank voice's canonical `sample.wav` with HTTP Range support. */
export const Route = createFileRoute('/api/sound/voices/$voiceId/sample')({
  server: {
    handlers: {
      GET: async ({ params, request }) => {
        const [{ serveVoiceSample }, { soundService }] = await Promise.all([
          import('~/plugins/sound/server/files'),
          import('~/plugins/sound/server/service'),
        ])
        try {
          return await serveVoiceSample(await soundService.store(), params.voiceId, request)
        } catch {
          return new Response('Not found', { status: 404 })
        }
      },
      HEAD: async ({ params, request }) => {
        const [{ serveVoiceSample }, { soundService }] = await Promise.all([
          import('~/plugins/sound/server/files'),
          import('~/plugins/sound/server/service'),
        ])
        try {
          return await serveVoiceSample(await soundService.store(), params.voiceId, request)
        } catch {
          return new Response('Not found', { status: 404 })
        }
      },
    },
  },
})
