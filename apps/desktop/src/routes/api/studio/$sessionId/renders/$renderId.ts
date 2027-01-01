import { createFileRoute } from '@tanstack/react-router'
import * as v from 'valibot'
import { forgeIdSchema } from '~/plugins/model-studio/contracts/validation'

/**
 * A LoRA Forge render's picture (PNG), decrypted from the open workspace; with `?thumb=<edge>`, a gallery thumbnail that
 * fits that many pixels (session-store `thumbnail`).
 */
export const Route = createFileRoute('/api/studio/$sessionId/renders/$renderId')({
  server: {
    handlers: {
      GET: async ({ params, request }) => {
        if (!v.is(forgeIdSchema, params.sessionId) || !v.is(forgeIdSchema, params.renderId)) return new Response('Not found', { status: 404 })
        const { forgeStore } = await import('~/plugins/model-studio/server/session-store')
        try {
          const edge = Number(new URL(request.url).searchParams.get('thumb') ?? '')
          const image = Number.isInteger(edge) && edge > 0
            ? await forgeStore.thumbnail(params.sessionId, params.renderId, edge)
            : await forgeStore.readImage(params.sessionId, params.renderId).then((bytes) => bytes && { bytes, type: 'image/png' })
          if (!image) return new Response('Not found', { status: 404 })
          return new Response(image.bytes as Uint8Array<ArrayBuffer>, {
            headers: {
              'content-type': image.type,
              // A render's picture never changes once written, and neither does a thumbnail of it.
              'cache-control': 'private, max-age=31536000, immutable',
            },
          })
        } catch (error) {
          const { StorageLockedError } = await import('~/server/storage/file-store')
          return new Response(error instanceof Error ? error.message : 'Unreadable image', { status: error instanceof StorageLockedError ? 423 : 500 })
        }
      },
    },
  },
})
