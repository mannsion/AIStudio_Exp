import { createFileRoute } from '@tanstack/react-router'
import * as v from 'valibot'
import { forgeIdSchema } from '~/plugins/model-studio/contracts/validation'

/** A feature's mask on a LoRA Forge render (PNG, white = the feature). A feature segmented again replaces its mask, so it is revalidated on every use. */
export const Route = createFileRoute('/api/studio/$sessionId/renders/$renderId/masks/$featureId')({
  server: {
    handlers: {
      GET: async ({ params }) => {
        if (!v.is(forgeIdSchema, params.sessionId) || !v.is(forgeIdSchema, params.renderId) || !v.is(forgeIdSchema, params.featureId)) return new Response('Not found', { status: 404 })
        const { forgeStore } = await import('~/plugins/model-studio/server/session-store')
        try {
          const mask = await forgeStore.readMask(params.sessionId, params.renderId, params.featureId)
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
