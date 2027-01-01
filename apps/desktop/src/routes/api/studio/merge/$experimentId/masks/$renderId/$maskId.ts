import { createFileRoute } from '@tanstack/react-router'
import * as v from 'valibot'
import { forgeIdSchema } from '~/plugins/model-studio/contracts/validation'

/** A region of a Merge Exp render (PNG, white = the region): found by SAM 3 or drawn by hand. Revalidated on every use. */
export const Route = createFileRoute('/api/studio/merge/$experimentId/masks/$renderId/$maskId')({
  server: {
    handlers: {
      GET: async ({ params }) => {
        if (!v.is(forgeIdSchema, params.experimentId) || !v.is(forgeIdSchema, params.renderId) || !v.is(forgeIdSchema, params.maskId)) return new Response('Not found', { status: 404 })
        const { mergeStore } = await import('~/plugins/model-studio/server/merge/store')
        try {
          const mask = await (mergeStore as import('~/plugins/model-studio/server/merge/trace').TraceStore).readMask(params.experimentId, params.renderId, params.maskId)
          if (!mask) return new Response('Not found', { status: 404 })
          return new Response(mask as Uint8Array<ArrayBuffer>, { headers: { 'content-type': 'image/png', 'cache-control': 'private, no-cache' } })
        } catch (error) {
          const { StorageLockedError } = await import('~/server/storage/file-store')
          return new Response(error instanceof Error ? error.message : 'Unreadable mask', { status: error instanceof StorageLockedError ? 423 : 500 })
        }
      },
    },
  },
})
