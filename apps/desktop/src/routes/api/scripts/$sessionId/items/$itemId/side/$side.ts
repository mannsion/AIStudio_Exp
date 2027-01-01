import { createFileRoute } from '@tanstack/react-router'
import * as v from 'valibot'
import type { ItemSide } from '~/plugins/video/scripts/contracts/storage'

/** Ids name folders and files (pool/<item>/…): letters, digits, dashes and underscores only, as the page's server functions take them. */
const idSchema = v.pipe(v.string(), v.regex(/^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$/))

/** The files made from an item (`ItemSide`) that a browser may read: a picture's thumbnail, a take's poster, a frame's start and end. */
const SIDES = /^(?:thumb\.jpg|poster\.jpg|start\.png|end\.png)$/

/**
 * A file made from a Scripts pool item, beside its media: `thumb.jpg`, `poster.jpg`, `start.png`, `end.png`. `?rev=<n>` names the
 * revision they were made from (without it, the item's current one); a named revision's files never change, so the browser keeps
 * them. A file not made yet is a 404 that is not kept.
 */
export const Route = createFileRoute('/api/scripts/$sessionId/items/$itemId/side/$side')({
  server: {
    handlers: {
      GET: async ({ params, request }) => {
        if (![params.sessionId, params.itemId].every((id) => v.is(idSchema, id)) || !SIDES.test(params.side)) return new Response('Not found', { status: 404 })
        const { sessionId, itemId } = params
        const side = params.side as ItemSide
        try {
          const { scriptsStore } = await import('~/plugins/video/scripts/server/store')
          const asked = Number(new URL(request.url).searchParams.get('rev'))
          const named = new URL(request.url).searchParams.has('rev') && Number.isInteger(asked) && asked >= 0
          let rev = asked
          if (!named) {
            const item = await scriptsStore.item(sessionId, itemId)
            if (!item) return new Response('Not found', { status: 404, headers: { 'cache-control': 'no-store' } })
            rev = item.rev
          }
          const bytes = await scriptsStore.readItemSide(sessionId, itemId, rev, side)
          if (!bytes) return new Response('Not found', { status: 404, headers: { 'cache-control': 'no-store' } })
          return new Response(bytes as Uint8Array<ArrayBuffer>, {
            headers: { 'content-type': side.endsWith('.png') ? 'image/png' : 'image/jpeg', 'cache-control': named ? 'private, max-age=31536000, immutable' : 'private, no-cache' },
          })
        } catch (error) {
          const { StorageLockedError } = await import('~/server/storage/file-store')
          return new Response(error instanceof Error ? error.message : 'Unreadable file', { status: error instanceof StorageLockedError ? 423 : 500 })
        }
      },
    },
  },
})
