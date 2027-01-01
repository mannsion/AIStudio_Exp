import { createFileRoute } from '@tanstack/react-router'
import * as v from 'valibot'
import { scratchIdSchema } from '~/plugins/video/scratch/contracts/validation'

/**
 * Brings files into the session's bin: multipart form with one or more `file` parts (pictures, videos, audio). Each becomes a
 * media item; answers the new items. The size limits of `policies.video.scratch.mediaBytes` are checked here before a file is
 * read whole, and again with its kind by the service.
 */
export const Route = createFileRoute('/api/video/$sessionId/media')({
  server: {
    handlers: {
      POST: async ({ params, request }) => {
        if (!v.is(scratchIdSchema, params.sessionId)) return new Response('Not found', { status: 404 })
        const [{ readPolicies }, { scratchService }, storage] = await Promise.all([
          import('~/server/policies/store'), import('~/plugins/video/scratch/server/instance'), import('~/server/storage/file-store'),
        ])
        try {
          const { mediaBytes } = (await readPolicies()).video.scratch
          const biggest = Math.max(mediaBytes.picture, mediaBytes.video, mediaBytes.audio)
          const form = await request.formData()
          const parts = form.getAll('file').filter((part): part is File => part instanceof Blob)
          if (!parts.length) return new Response('Send the files as "file" parts.', { status: 400 })
          const files: { name: string; type: string; bytes: Uint8Array }[] = []
          for (const part of parts) {
            if (part.size > biggest) return new Response(`"${part.name}" is larger than the ${Math.floor(biggest / 1_000_000)} MB limit.`, { status: 413 })
            files.push({ name: part.name, type: part.type, bytes: new Uint8Array(await part.arrayBuffer()) })
          }
          return Response.json(await scratchService.importFiles(params.sessionId, files), { status: 201 })
        } catch (error) {
          const message = error instanceof Error ? error.message : 'The upload failed.'
          if (error instanceof storage.StorageLockedError) return new Response(message, { status: 423 })
          return new Response(message, { status: /no longer exists/.test(message) ? 404 : /larger than|limit/.test(message) ? 413 : 400 })
        }
      },
    },
  },
})
