import { createFileRoute } from '@tanstack/react-router'

/** Uploads or records a voice reference sample straight into the Workspace Voice Bank. */
export const Route = createFileRoute('/api/sound/voices/upload')({
  server: {
    handlers: {
      POST: async ({ request }) => {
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
          if (!(audio instanceof Blob)) return new Response('Send the voice sample as "audio".', { status: 400 })
          if (audio.size > limit) return new Response(`Audio file exceeds the ${Math.floor(limit / 1_000_000)} MB limit.`, { status: 413 })
          const name = String(form.get('name') || '').trim()
          if (!name) return new Response('Voice name is required.', { status: 400 })
          const fileName = String(form.get('fileName') || (audio instanceof File ? audio.name : 'voice.wav'))
          const origin = String(form.get('origin') || 'upload') === 'record' ? 'record' as const : 'upload' as const
          const description = String(form.get('description') || '').trim() || undefined
          const refText = String(form.get('refText') || '').trim() || undefined
          const language = String(form.get('language') || '').trim() || undefined
          const tags = String(form.get('tags') || '').split(',').map((t) => t.trim()).filter(Boolean)
          const notes = String(form.get('notes') || '').trim() || undefined
          const bytes = new Uint8Array(await audio.arrayBuffer())
          const result = await soundService.uploadVoice({
            name,
            description,
            origin,
            fileName,
            bytes,
            refText,
            language,
            tags: tags.length ? tags : undefined,
            notes,
          })
          return Response.json(result, { status: 201 })
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Could not save voice sample.'
          if (error instanceof storage.StorageLockedError) return new Response(message, { status: 423 })
          return new Response(message, { status: /limit|large/i.test(message) ? 413 : 400 })
        }
      },
    },
  },
})
