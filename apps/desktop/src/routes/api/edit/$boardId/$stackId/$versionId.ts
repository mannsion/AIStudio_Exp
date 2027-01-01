import { createFileRoute } from '@tanstack/react-router'
import * as v from 'valibot'
import { editIdSchema } from '~/plugins/image-edit/contracts/validation'

/**
 * An Image Edit version's picture (PNG), decrypted from the open workspace; with `?thumb=<edge>`, a gallery thumbnail
 * that fits that many pixels (the import's own JPEG when it is big enough, else made from the picture; edit-store `thumbnail`).
 */
export const Route = createFileRoute('/api/edit/$boardId/$stackId/$versionId')({
  server: {
    handlers: {
      GET: async ({ params, request }) => {
        if (!v.is(editIdSchema, params.boardId) || !v.is(editIdSchema, params.stackId) || !v.is(editIdSchema, params.versionId)) {
          return new Response('Not found', { status: 404 })
        }
        const { editStore } = await import('~/plugins/image-edit/server/edit-store')
        try {
          const edge = Number(new URL(request.url).searchParams.get('thumb') ?? '')
          const image = Number.isInteger(edge) && edge > 0
            ? await editStore.thumbnail(params.boardId, params.stackId, params.versionId, edge)
            : await editStore.readImage(params.boardId, params.stackId, params.versionId).then((bytes) => bytes && { bytes, type: 'image/png' })
          if (!image) return new Response('Not found', { status: 404 })
          return new Response(image.bytes as Uint8Array<ArrayBuffer>, {
            headers: {
              'content-type': image.type,
              // A version's picture never changes once written, and neither does a thumbnail of it.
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
