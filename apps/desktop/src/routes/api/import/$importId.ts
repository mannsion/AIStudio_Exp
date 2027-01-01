import { createFileRoute } from '@tanstack/react-router'
import * as v from 'valibot'
import { importIdSchema } from '~/plugins/image-edit/contracts/import'

/** An imported picture (PNG) from the open workspace; with `?thumb=<edge>`, a gallery thumbnail that fits that many pixels. */
export const Route = createFileRoute('/api/import/$importId')({
  server: {
    handlers: {
      GET: async ({ params, request }) => {
        if (!v.is(importIdSchema, params.importId)) return new Response('Not found', { status: 404 })
        const { importStore } = await import('~/plugins/image-edit/server/import/store')
        try {
          const edge = Number(new URL(request.url).searchParams.get('thumb') ?? '')
          const image = Number.isInteger(edge) && edge > 0
            ? await importStore.thumbnail(params.importId, edge)
            : await importStore.readImage(params.importId).then((bytes) => bytes && { bytes, type: 'image/png' })
          if (!image) return new Response('Not found', { status: 404 })
          return new Response(image.bytes as Uint8Array<ArrayBuffer>, {
            headers: { 'content-type': image.type, 'cache-control': 'private, max-age=31536000, immutable' },
          })
        } catch (error) {
          const { StorageLockedError } = await import('~/server/storage/file-store')
          return new Response(error instanceof Error ? error.message : 'Unreadable image', { status: error instanceof StorageLockedError ? 423 : 500 })
        }
      },
    },
  },
})
