import { createFileRoute } from '@tanstack/react-router'
import { processSingleton } from '~/server/process-singleton'

/**
 * A model library record's preview picture for Merge Exp's ingredient cards: the record's preview image from Weightroom
 * (`ModelView.media`), fetched with the app's Weightroom token and kept in memory for an hour. 404 when the record has none
 * (the card shows its letter instead) or when the workspace hides it (NSFW).
 */
const RECORD = /^[A-Za-z0-9][A-Za-z0-9._:@+-]{0,199}$/
const HOUR = 3_600_000
const MAX_ENTRIES = 200
const MAX_BYTES = 8_000_000

type Preview = { bytes: Uint8Array; type: string }
type Kept = { at: number; nsfw: boolean; image: Preview | null }

const kept = processSingleton('model-studio.merge.previews', () => new Map<string, Kept>())

async function load(record: string, nsfwAllowed: boolean): Promise<Kept> {
  const { weightroom, weightroomConfig } = await import('~/server/weightroom/client')
  const view = await weightroom().model(record)
  // the effective flag: the user's override, else the source's flag, else an explicit term in the name or tags
  const nsfw = view.nsfw.nsfw
  const media = view.media.filter((item) => item.kind === 'image' && (nsfwAllowed || item.nsfwLevel <= 1))
  const chosen = media.find((item) => item.role === 'preview') ?? media[0]
  if (!chosen) return { at: Date.now(), nsfw, image: null }
  const { baseUrl, token } = await weightroomConfig()
  const response = await fetch(`${baseUrl}/${chosen.url.replace(/^\/+/, '')}`, { headers: token ? { authorization: `Bearer ${token}` } : {}, signal: AbortSignal.timeout(15_000) })
  if (!response.ok) return { at: Date.now(), nsfw, image: null }
  const bytes = new Uint8Array(await response.arrayBuffer())
  const type = response.headers.get('content-type') ?? 'image/webp'
  return { at: Date.now(), nsfw, image: bytes.byteLength > 0 && bytes.byteLength <= MAX_BYTES && type.startsWith('image/') ? { bytes, type } : null }
}

export const Route = createFileRoute('/api/studio/merge/models/$recordId/preview')({
  server: {
    handlers: {
      GET: async ({ params }) => {
        if (!RECORD.test(params.recordId)) return new Response('Not found', { status: 404 })
        try {
          const { modelPolicy } = await import('~/server/models-policy/policy')
          const policy = await modelPolicy()
          const key = `${policy.nsfwAllowed ? 'nsfw' : 'sfw'}:${params.recordId}`
          let entry = kept.get(key)
          if (!entry || Date.now() - entry.at > HOUR) {
            entry = await load(params.recordId, policy.nsfwAllowed)
            if (kept.size >= MAX_ENTRIES) kept.delete(kept.keys().next().value!)
            kept.set(key, entry)
          }
          if (!entry.image || !policy.allowed({ nsfw: entry.nsfw })) return new Response('Not found', { status: 404 })
          return new Response(entry.image.bytes as Uint8Array<ArrayBuffer>, {
            headers: { 'content-type': entry.image.type, 'cache-control': 'private, max-age=3600' },
          })
        } catch (error) {
          const { WeightroomRequestError } = await import('~/server/weightroom/client')
          const { StorageLockedError } = await import('~/server/storage/file-store')
          if (error instanceof WeightroomRequestError && error.status === 404) return new Response('Not found', { status: 404 })
          return new Response(error instanceof Error ? error.message : 'Unreadable preview', { status: error instanceof StorageLockedError ? 423 : 502 })
        }
      },
    },
  },
})
