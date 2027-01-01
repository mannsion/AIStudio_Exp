import { createFileRoute } from '@tanstack/react-router'

/**
 * Brings one picture into Image › Import: multipart form with `image` (the PNG the browser made) and the original file's
 * facts (`name`, `folder`, `format`, `bytes`, `sha256`, `width`, `height`, `taken`, `camera`). Answers `{ status, picture }`:
 * 201 `added` (it waits in the queue as pending), or 200 `duplicate` (the same SHA-256 is already imported; `picture` is
 * that one). Limits are the `import` policy's.
 */
export const Route = createFileRoute('/api/import/upload')({
  server: {
    handlers: {
      POST: async ({ request }) => {
        const [{ readPolicies }, { importStore }, { importJobs }, { parseImportUpload }, storage] = await Promise.all([
          import('~/server/policies/store'),
          import('~/plugins/image-edit/server/import/store'),
          import('~/plugins/image-edit/server/import/queue'),
          import('~/plugins/image-edit/contracts/import'),
          import('~/server/storage/file-store'),
        ])
        try {
          const policies = await readPolicies()
          const limit = policies.import.maxBytes
          const declared = Number(request.headers.get('content-length') ?? '')
          if (Number.isFinite(declared) && declared > limit + 1_000_000) return new Response('The picture is too large.', { status: 413 })
          const form = await request.formData()
          const image = form.get('image')
          if (!(image instanceof Blob)) return new Response('Send the picture as the "image" file.', { status: 400 })
          if (image.size > limit) return new Response(`The picture is larger than the ${Math.floor(limit / 1_000_000)} MB limit.`, { status: 413 })
          let upload
          try { upload = parseImportUpload(form, policies) } catch (error) { return new Response(error instanceof Error ? error.message : 'Bad upload.', { status: 400 }) }
          const added = await importStore.add(new Uint8Array(await image.arrayBuffer()), upload)
          if (added.status === 'added') await importJobs.enqueue([added.picture.id])
          return Response.json(added, { status: added.status === 'added' ? 201 : 200 })
        } catch (error) {
          const message = error instanceof Error ? error.message : 'The picture could not be imported.'
          if (error instanceof storage.StorageLockedError) return new Response(message, { status: 423 })
          return new Response(message, { status: /limit|longer than/.test(message) ? 413 : 400 })
        }
      },
    },
  },
})
