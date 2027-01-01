import { createFileRoute } from '@tanstack/react-router'
import * as v from 'valibot'
import { editIdSchema } from '~/plugins/image-edit/contracts/validation'

/**
 * An Image › Edit › Detail reference's picture (PNG) from the open workspace; with `?thumb=<edge>`, a thumbnail that fits that
 * many pixels (made from the picture and kept in memory; detail-store `thumbnail`).
 */
export const Route = createFileRoute('/api/detail/$sessionId/references/$referenceId')({
  server: {
    handlers: {
      GET: async ({ params, request }) => {
        if (!v.is(editIdSchema, params.sessionId) || !v.is(editIdSchema, params.referenceId)) return new Response('Not found', { status: 404 })
        const { detailStore } = await import('~/plugins/image-edit/server/detail/detail-store')
        try {
          const edge = Number(new URL(request.url).searchParams.get('thumb') ?? '')
          const image = Number.isInteger(edge) && edge > 0
            ? await detailStore.thumbnail(params.sessionId, 'reference', params.referenceId, edge)
            : await detailStore.readReferenceImage(params.sessionId, params.referenceId).then((bytes) => bytes && { bytes, type: 'image/png' })
          if (!image) return new Response('Not found', { status: 404 })
          return new Response(image.bytes as Uint8Array<ArrayBuffer>, {
            headers: {
              'content-type': image.type,
              // A reference's picture never changes once written, and neither does a thumbnail of it.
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
