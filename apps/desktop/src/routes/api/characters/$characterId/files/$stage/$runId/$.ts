import { createFileRoute } from '@tanstack/react-router'

/** One file of a character's run, streamed with Range support (server/files.ts checks every part of the address). */
export const Route = createFileRoute('/api/characters/$characterId/files/$stage/$runId/$')({
  server: {
    handlers: {
      GET: async ({ params, request }) => {
        const [{ routedPath, serveRunFile }, { charactersService }] = await Promise.all([
          import('~/plugins/characters/server/files'), import('~/plugins/characters/server/service'),
        ])
        const path = routedPath(params.characterId, params.stage, params.runId, params._splat ?? '')
        if (!path) return new Response('Not found', { status: 404 })
        try {
          return await serveRunFile(charactersService.store(), path, request)
        } catch {
          return new Response('Not found', { status: 404 })
        }
      },
    },
  },
})
