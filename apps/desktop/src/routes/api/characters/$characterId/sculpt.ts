import { createFileRoute } from '@tanstack/react-router'

/** The most a brought-in sculpt may be: a few million faces as GLB. */
const SCULPT_BYTES = 1024 ** 3

/**
 * A sculpt brought in (the request's body is the GLB; `x-file-name` its name): a new sculpt run that keeps it as `sculpt.glb` and
 * makes its mold, shown step by step like any run. Answers `{ runId }`.
 */
export const Route = createFileRoute('/api/characters/$characterId/sculpt')({
  server: {
    handlers: {
      POST: async ({ params, request }) => {
        const [{ isCharacterId }, { charactersService }, { importedSculpt }, storage] = await Promise.all([
          import('~/plugins/characters/server/store'), import('~/plugins/characters/server/service'),
          import('~/plugins/characters/server/stages/imported'), import('~/server/storage/file-store'),
        ])
        if (!isCharacterId(params.characterId) || !request.body) return new Response('Not found', { status: 404 })
        const declared = Number(request.headers.get('content-length') ?? 0)
        if (declared > SCULPT_BYTES) return new Response('The sculpt is larger than 1 GB.', { status: 413 })
        let name = 'sculpt.glb'
        try { name = decodeURIComponent(request.headers.get('x-file-name') ?? name).slice(0, 120) } catch { /* keep the default */ }
        try {
          const bytes = new Uint8Array(await request.arrayBuffer())
          if (bytes.byteLength > SCULPT_BYTES) return new Response('The sculpt is larger than 1 GB.', { status: 413 })
          // a GLB starts with "glTF"
          if (bytes.byteLength < 12 || new TextDecoder().decode(bytes.subarray(0, 4)) !== 'glTF') return new Response('Bring in a sculpt as a GLB file.', { status: 400 })
          return Response.json(await charactersService.runWith(params.characterId, 'sculpt', importedSculpt(bytes, name)), { status: 201 })
        } catch (error) {
          const message = error instanceof Error ? error.message : 'The sculpt could not be brought in.'
          if (error instanceof storage.StorageLockedError) return new Response(message, { status: 423 })
          return new Response(message, { status: /no longer exists/.test(message) ? 404 : 400 })
        }
      },
    },
  },
})
