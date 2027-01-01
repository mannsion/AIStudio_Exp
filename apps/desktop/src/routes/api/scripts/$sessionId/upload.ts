import { createFileRoute } from '@tanstack/react-router'
import * as v from 'valibot'

/** Ids name folders and files: letters, digits, dashes and underscores only, as the page's server functions take them. */
const idSchema = v.pipe(v.string(), v.regex(/^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$/))

const someId = v.nullable(v.pipe(v.string(), v.maxLength(200)))
/** What the files are for (a drawing slot, a voice, a shot's frame): the `target` part's JSON, as the page sends it. */
const targetSchema = v.strictObject({
  entity: someId, appearance: someId, drawing: someId,
  view: v.nullable(v.picklist(['front', 'three-quarter', 'side', 'back', 'face', 'detail', 'wide', 'close'])),
  shot: someId, role: v.nullable(v.picklist(['first', 'last', 'take-end'])),
})

/** The upload's target, null when the form names none; a target that is not one is refused, so the files never land unplaced. */
function targetOf(part: FormDataEntryValue | null): v.InferOutput<typeof targetSchema> | null {
  if (part === null) return null
  let parsed: unknown = null
  try {
    parsed = typeof part === 'string' ? JSON.parse(part) : null
  } catch {
    // not JSON: refused below
  }
  if (!v.is(targetSchema, parsed)) throw new Error('The upload names a target that is not one.')
  return parsed
}

/**
 * Brings files into the script's pool: multipart form with one or more `file` parts (pictures, videos, audio). Each becomes a
 * pool item that is probed and analysed on its own; answers the new items as JSON. The size limits of
 * `policies.video.scripts.uploadBytes` (the H3 upload limits) are checked here by the kind a file says it is, before it is read whole, and again with
 * its real kind by the service.
 */
export const Route = createFileRoute('/api/scripts/$sessionId/upload')({
  server: {
    handlers: {
      POST: async ({ params, request }) => {
        if (!v.is(idSchema, params.sessionId)) return new Response('Not found', { status: 404 })
        const [{ readPolicies }, { scriptsService }, storage] = await Promise.all([
          import('~/server/policies/store'), import('~/plugins/video/scripts/server/instance'), import('~/server/storage/file-store'),
        ])
        try {
          const { uploadBytes } = (await readPolicies()).video.scripts
          // a file that does not say what it is may be any kind: the biggest limit lets it through to the service, which probes it
          const biggest = Math.max(uploadBytes.picture, uploadBytes.video, uploadBytes.audio)
          const limitOf = (type: string) => type.startsWith('image/') ? uploadBytes.picture : type.startsWith('video/') ? uploadBytes.video : type.startsWith('audio/') ? uploadBytes.audio : biggest
          const form = await request.formData()
          const parts = form.getAll('file').filter((part): part is File => part instanceof Blob)
          if (!parts.length) return new Response('Send the files as "file" parts.', { status: 400 })
          const files: { name: string; type: string; bytes: Uint8Array }[] = []
          for (const part of parts) {
            const limit = limitOf(part.type)
            if (part.size > limit) return new Response(`"${part.name}" is larger than the ${Math.floor(limit / 1_000_000)} MB limit.`, { status: 413 })
            files.push({ name: part.name, type: part.type, bytes: new Uint8Array(await part.arrayBuffer()) })
          }
          return Response.json(await scriptsService.importFiles(params.sessionId, files, targetOf(form.get('target')), { by: 'user', area: null }), { status: 201 })
        } catch (error) {
          const message = error instanceof Error ? error.message : 'The upload failed.'
          if (error instanceof storage.StorageLockedError) return new Response(message, { status: 423 })
          return new Response(message, { status: /no longer exists/.test(message) ? 404 : /larger than|limit/.test(message) ? 413 : 400 })
        }
      },
    },
  },
})
