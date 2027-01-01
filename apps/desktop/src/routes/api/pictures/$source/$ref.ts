import { createFileRoute } from '@tanstack/react-router'

/**
 * A picture of any plugin (PNG) from the open workspace, by its source and ref (`PictureRef`, the ref URI-encoded); with
 * `?thumb=<edge>`, a gallery thumbnail that fits that many pixels (a JPEG, or a PNG with transparency).
 */
export const Route = createFileRoute('/api/pictures/$source/$ref')({
  server: {
    handlers: {
      GET: async ({ params, request }) => {
        const [{ readPicture, pictureAdapter }, { activeFileStore }, { thumbnail, thumbnailCache }, { readPolicies }] = await Promise.all([
          import('~/server/pictures'), import('~/server/workspaces/session'), import('~/server/image-runs/thumbnail'), import('~/server/policies/store'),
        ])
        try {
          const ref = { source: params.source, ref: params.ref }
          if (!pictureAdapter(ref.source)) return new Response('Not found', { status: 404 })
          const store = activeFileStore()
          const edge = Number(new URL(request.url).searchParams.get('thumb') ?? '')
          let image: { bytes: Uint8Array; type: string } | null
          if (Number.isInteger(edge) && edge > 0) {
            const { edges, quality, cacheBytes } = (await readPolicies()).ui.gallery.thumbnails
            const size = edges.find((value) => value >= edge) ?? edges.at(-1)!
            const key = `${store.key}\n${store.incarnation ?? ''}\npicture:${ref.source}/${ref.ref}@${size}`
            image = await thumbnailCache.get(key, cacheBytes, async () => (await readPicture(store, ref))?.png ?? null, (png) => thumbnail(png, size, quality) ?? { bytes: png, type: 'image/png' })
          } else {
            const read = await readPicture(store, ref)
            image = read && { bytes: read.png, type: 'image/png' }
          }
          if (!image) return new Response('Not found', { status: 404 })
          return new Response(image.bytes as Uint8Array<ArrayBuffer>, {
            headers: {
              'content-type': image.type,
              // A picture's PNG never changes once written (its metadata does, not its pixels), and neither does a thumbnail of it.
              'cache-control': 'private, max-age=31536000, immutable',
            },
          })
        } catch (error) {
          const { StorageLockedError } = await import('~/server/storage/file-store')
          return new Response(error instanceof Error ? error.message : 'Unreadable image', { status: error instanceof StorageLockedError ? 423 : 500 })
        }
      },
    },
  },
})
