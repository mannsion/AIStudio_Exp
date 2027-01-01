import { createFileRoute } from '@tanstack/react-router'

/**
 * `GET /api/vision/record?path=<store path of a picture>`: the picture's vision record (`VisionRecord`, the JSON kept beside it
 * as `<path>.vision.json`) from the open workspace; 404 when it has none.
 */
export const Route = createFileRoute('/api/vision/record')({
  server: {
    handlers: {
      GET: async ({ request }) => {
        const path = new URL(request.url).searchParams.get('path')
        if (!path) return new Response('Send ?path=<store path of the picture>.', { status: 400 })
        const [{ readVision }, { activeFileStore }, storage] = await Promise.all([
          import('~/server/vision'), import('~/server/workspaces/session'), import('~/server/storage/file-store'),
        ])
        try {
          const record = await readVision(activeFileStore(), storage.cleanStorePath(path))
          if (!record) return new Response('That picture has no vision record.', { status: 404 })
          return Response.json(record, { headers: { 'cache-control': 'no-store' } })
        } catch (error) {
          const message = error instanceof Error ? error.message : 'The record could not be read.'
          return new Response(message, { status: error instanceof storage.StorageLockedError ? 423 : /^Invalid workspace path/.test(message) ? 400 : 500 })
        }
      },
    },
  },
})
