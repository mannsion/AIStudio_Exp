import { createFileRoute } from '@tanstack/react-router'
import * as v from 'valibot'
import { imageIdSchema } from '~/plugins/image-edit/make/contracts/validation'

/**
 * An image scratchpad picture (PNG), decrypted from the open workspace; with `?thumb=<edge>`, a gallery thumbnail that
 * fits that many pixels (a JPEG, or a PNG with transparency; session-store `thumbnail`).
 */
export const Route = createFileRoute('/api/images/$sessionId/$imageId')({
  server: {
    handlers: {
      GET: async ({ params, request }) => {
        if (!v.is(imageIdSchema, params.sessionId) || !v.is(imageIdSchema, params.imageId)) {
          return new Response('Not found', { status: 404 })
        }
        const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
        try {
          const edge = Number(new URL(request.url).searchParams.get('thumb') ?? '')
          const image = Number.isInteger(edge) && edge > 0
            ? await imageSessionStore.thumbnail(params.sessionId, params.imageId, edge)
            : await imageSessionStore.readImage(params.sessionId, params.imageId).then((bytes) => bytes && { bytes, type: 'image/png' })
          if (!image) return new Response('Not found', { status: 404 })
          return new Response(image.bytes as Uint8Array<ArrayBuffer>, {
            headers: {
              'content-type': image.type,
              // Image files never change once written, and neither does a thumbnail of one.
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
