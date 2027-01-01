import { createFileRoute } from '@tanstack/react-router'
import * as v from 'valibot'
import { forgeIdSchema } from '~/plugins/model-studio/contracts/validation'

/**
 * A Merge Exp test render's picture (PNG) from the open workspace; with `?thumb=<edge>`, a gallery thumbnail that fits that
 * many pixels (merge store `thumbnail`).
 */
export const Route = createFileRoute('/api/studio/merge/$experimentId/renders/$renderId')({
  server: {
    handlers: {
      GET: async ({ params, request }) => {
        if (!v.is(forgeIdSchema, params.experimentId) || !v.is(forgeIdSchema, params.renderId)) return new Response('Not found', { status: 404 })
        const { mergeStore } = await import('~/plugins/model-studio/server/merge/store')
        try {
          const edge = Number(new URL(request.url).searchParams.get('thumb') ?? '')
          const image = Number.isInteger(edge) && edge > 0
            ? await mergeStore.thumbnail(params.experimentId, params.renderId, edge)
            : await mergeStore.readImage(params.experimentId, params.renderId).then((bytes) => bytes && { bytes, type: 'image/png' })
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
