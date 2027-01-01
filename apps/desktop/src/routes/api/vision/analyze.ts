import { createFileRoute } from '@tanstack/react-router'
import { VISION_PICTURE } from '~/lib/vision/types'

/** The most a posted picture may be before it is read whole (the service has its own limit too). */
const MAX_BYTES = 64 * 1024 * 1024

/**
 * `POST /api/vision/analyze`: analyses one picture and answers its `VisionResult` (objects, people, body, face and hand
 * points), without storing anything. Give it either the picture's bytes as the body (`Content-Type: image/png | image/jpeg |
 * image/webp`) or `?path=<store path>` of a picture in the open workspace. Failures answer a plain sentence: 400 for a bad
 * request, 413 for a picture over the limit, 423 while storage is locked, 502 when the vision service could not do it.
 */
export const Route = createFileRoute('/api/vision/analyze')({
  server: {
    handlers: {
      POST: async ({ request }) => {
        const path = new URL(request.url).searchParams.get('path')
        const [{ analyzePicture }, storage] = await Promise.all([import('~/server/vision'), import('~/server/storage/file-store')])
        try {
          let bytes: Uint8Array
          if (path) {
            if (!VISION_PICTURE.test(path)) return new Response('Only PNG, JPEG and WebP pictures are read.', { status: 400 })
            const { activeFileStore } = await import('~/server/workspaces/session')
            const stored = await activeFileStore().read(storage.cleanStorePath(path), MAX_BYTES)
            if (!stored) return new Response('That picture is not in this workspace.', { status: 404 })
            bytes = stored
          } else {
            if (!(request.headers.get('content-type') ?? '').toLowerCase().startsWith('image/')) return new Response('Send the picture as the body with an image/* content type, or ?path=<store path>.', { status: 415 })
            if (Number(request.headers.get('content-length')) > MAX_BYTES) return new Response('The picture is too large.', { status: 413 })
            bytes = new Uint8Array(await request.arrayBuffer())
            if (!bytes.length) return new Response('The body is empty.', { status: 400 })
            if (bytes.length > MAX_BYTES) return new Response('The picture is too large.', { status: 413 })
          }
          return Response.json(await analyzePicture(bytes, { signal: request.signal }), { headers: { 'cache-control': 'no-store' } })
        } catch (error) {
          const message = error instanceof Error ? error.message : 'The analysis failed.'
          const status = error instanceof storage.StorageLockedError ? 423 : /^Invalid workspace path/.test(message) ? 400 : /larger than|limit|too large/i.test(message) ? 413 : 502
          return new Response(message, { status })
        }
      },
    },
  },
})
