import { createFileRoute } from '@tanstack/react-router'
import * as v from 'valibot'
import { forgeIdSchema } from '~/plugins/model-studio/contracts/validation'

/**
 * A LoRA Forge render's trace: the binary data (little-endian f16 arrays), or with `?header=1` its JSON header (names,
 * shapes and offsets, `TraceHeader`). A render traced again replaces both, so they are revalidated on every use.
 */
export const Route = createFileRoute('/api/studio/$sessionId/traces/$renderId')({
  server: {
    handlers: {
      GET: async ({ params, request }) => {
        if (!v.is(forgeIdSchema, params.sessionId) || !v.is(forgeIdSchema, params.renderId)) return new Response('Not found', { status: 404 })
        const { forgeStore } = await import('~/plugins/model-studio/server/session-store')
        try {
          if (new URL(request.url).searchParams.get('header') === '1') {
            const header = await forgeStore.readTraceHeader(params.sessionId, params.renderId)
            if (!header) return new Response('Not found', { status: 404 })
            return new Response(JSON.stringify(header), { headers: { 'content-type': 'application/json', 'cache-control': 'private, no-cache' } })
          }
          const data = await forgeStore.readTraceData(params.sessionId, params.renderId)
          if (!data) return new Response('Not found', { status: 404 })
          return new Response(data as Uint8Array<ArrayBuffer>, { headers: { 'content-type': 'application/octet-stream', 'cache-control': 'private, no-cache' } })
        } catch (error) {
          const { StorageLockedError } = await import('~/server/storage/file-store')
          return new Response(error instanceof Error ? error.message : 'Unreadable trace', { status: error instanceof StorageLockedError ? 423 : 500 })
        }
      },
    },
  },
})
