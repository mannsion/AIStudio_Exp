import { createFileRoute } from '@tanstack/react-router'
import * as v from 'valibot'
import { forgeIdSchema } from '~/plugins/model-studio/contracts/validation'

/**
 * A Merge Exp render's activation trace: the maps (little-endian f16, module after module, bucket after bucket), or with
 * `?header=1` its JSON header (`MergeTraceHeader`). A render traced again replaces both, so they are revalidated on every use.
 */
export const Route = createFileRoute('/api/studio/merge/$experimentId/traces/$renderId')({
  server: {
    handlers: {
      GET: async ({ params, request }) => {
        if (!v.is(forgeIdSchema, params.experimentId) || !v.is(forgeIdSchema, params.renderId)) return new Response('Not found', { status: 404 })
        const { mergeBackend } = await import('~/plugins/model-studio/server/merge/service')
        const { readTrace } = await import('~/plugins/model-studio/server/merge/trace')
        try {
          const trace = await readTrace(mergeBackend, { id: params.experimentId, render: params.renderId })
          if (!trace) return new Response('Not found', { status: 404 })
          if (new URL(request.url).searchParams.get('header') === '1') {
            return new Response(JSON.stringify(trace.header), { headers: { 'content-type': 'application/json', 'cache-control': 'private, no-cache' } })
          }
          return new Response(trace.bin as Uint8Array<ArrayBuffer>, { headers: { 'content-type': 'application/octet-stream', 'cache-control': 'private, no-cache' } })
        } catch (error) {
          const { StorageLockedError } = await import('~/server/storage/file-store')
          return new Response(error instanceof Error ? error.message : 'Unreadable trace', { status: error instanceof StorageLockedError ? 423 : 500 })
        }
      },
    },
  },
})
