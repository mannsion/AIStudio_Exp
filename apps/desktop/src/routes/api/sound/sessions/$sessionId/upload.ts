import { createFileRoute } from '@tanstack/react-router'

/** Uploads or records an audio file into a Sound › Make session (`audio` multipart blob + optional label/origin/refText/language). */
export const Route = createFileRoute('/api/sound/sessions/$sessionId/upload')({
  server: {
    handlers: {
      POST: async ({ params, request }) => {
        const [{ readPolicies }, { soundService }, storage] = await Promise.all([
          import('~/server/policies/store'),
          import('~/plugins/sound/server/service'),
          import('~/server/storage/file-store'),
        ])
        try {
          const policies = await readPolicies()
          const limit = policies.sound?.uploadMaxBytes ?? 50_000_000
          const declared = Number(request.headers.get('content-length') ?? '')
          if (Number.isFinite(declared) && declared > limit + 1_000_000) {
            return new Response(`Audio file exceeds the ${Math.floor(limit / 1_000_000)} MB limit.`, { status: 413 })
          }
          const form = await request.formData()
          const audio = form.get('audio')
          if (!(audio instanceof Blob)) return new Response('Send the audio file as "audio".', { status: 400 })
          if (audio.size > limit) return new Response(`Audio file exceeds the ${Math.floor(limit / 1_000_000)} MB limit.`, { status: 413 })
          const fileName = String(form.get('name') || (audio instanceof File ? audio.name : 'audio.wav'))
          const origin = String(form.get('origin') || 'upload') === 'record' ? 'record' as const : 'upload' as const
          const label = String(form.get('label') || '').trim() || undefined
          const refText = String(form.get('refText') || '').trim() || undefined
          const language = String(form.get('language') || '').trim() || undefined
          const bytes = new Uint8Array(await audio.arrayBuffer())
          const result = await soundService.uploadSessionAudio({
            sessionId: params.sessionId,
            fileName,
            bytes,
            origin,
            label,
            refText,
            language,
          })
          return Response.json(result, { status: 201 })
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Could not import audio.'
          if (error instanceof storage.StorageLockedError) return new Response(message, { status: 423 })
          return new Response(message, { status: /limit|large/i.test(message) ? 413 : 400 })
        }
      },
    },
  },
})
