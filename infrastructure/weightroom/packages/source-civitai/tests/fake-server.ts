import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath as fromFileUrl } from 'node:url'

const FIXTURES = fromFileUrl(new URL('./fixtures/', import.meta.url))

export type FakeCivitaiOptions = {
  /** API key the server requires on every /models, /model-versions* route (the "primary origin"). */
  requireApiKey?: string
  /** modelId -> fixture file under tests/fixtures. `_search`/`_cursor` serve `GET /models`. */
  models?: Record<string, string>
  /** versionId -> fixture file */
  versions?: Record<string, string>
  /** sha256 -> fixture file */
  byHash?: Record<string, string>
  /** fixture file for `GET /enums` (omit: 404, as an unreachable Civitai) */
  enums?: string
  /** fileId -> status to force on that file's download (e.g. an Early Access 403) */
  downloadStatus?: Record<string, number>
  /**
   * When set, the storage host 403s the *first* hit to each signed path and 200s every hit after
   * — simulating a signed link that was expired when first resolved and fresh on the retry
   * (Civitai's own download endpoint re-mints the redirect on every hit, so calling `url()` again
   * naturally lands on "a fresh link" here too).
   */
  flakySignedLinks?: boolean
  /** records every request this server receives, for assertions */
  onRequest?: (req: Request) => void
}

/**
 * A fake Civitai API host plus a fake "storage" host, so tests exercise the real cross-origin
 * redirect/auth-drop/signed-URL-refresh behavior without touching the network. Fixtures are
 * recorded from the live API with real `https://civitai.com/...` download URLs baked in; this
 * server rewrites that origin to its own on the way out, so a resolved file's `downloadUrl`
 * actually redirects into the fake storage host instead of the real internet.
 */
export function startFakeCivitai(options: FakeCivitaiOptions = {}) {
  let apiOrigin = ''

  function loadFixture(name: string): unknown {
    const raw = readFileSync(join(FIXTURES, name), 'utf8')
    return JSON.parse(raw.replaceAll('https://civitai.com', apiOrigin))
  }

  const seenPaths = new Set<string>()
  const storage = Bun.serve({ port: 0, hostname: '127.0.0.1', fetch: (req) => {
    options.onRequest?.(req)
    if (req.headers.has('authorization')) return new Response('leaked auth to storage', { status: 400 })
    const url = new URL(req.url)
    if (url.pathname === '/expired-link') return new Response('expired', { status: 403 })
    if (options.flakySignedLinks) {
      const firstHit = !seenPaths.has(url.pathname)
      seenPaths.add(url.pathname)
      if (firstHit) return new Response('expired', { status: 403 })
    }
    return new Response('file-bytes', { status: 200 })
  } })
  const storageOrigin = `http://127.0.0.1:${storage.port}`

  const api = Bun.serve({ port: 0, hostname: '127.0.0.1', fetch: (req) => {
    options.onRequest?.(req)
    const url = new URL(req.url)
    if (options.requireApiKey) {
      const auth = req.headers.get('authorization')
      if (auth !== `Bearer ${options.requireApiKey}`) return new Response('unauthorized', { status: 401 })
    }

    const modelMatch = url.pathname.match(/^\/models\/(\d+)$/)
    if (modelMatch) {
      const file = options.models?.[modelMatch[1]]
      return file ? Response.json(loadFixture(file)) : new Response('not found', { status: 404 })
    }
    if (url.pathname === '/models') {
      // Civitai rejects `page` alongside a text `query` — the fake server enforces the same rule
      // so a client bug (accidentally sending both) fails loudly in tests.
      if (url.searchParams.has('query') && url.searchParams.has('page')) {
        return new Response('page not allowed with query', { status: 400 })
      }
      const key = url.searchParams.has('cursor') ? '_cursor' : '_search'
      const file = options.models?.[key]
      return file ? Response.json(loadFixture(file)) : new Response('not found', { status: 404 })
    }
    if (url.pathname === '/enums') {
      return options.enums ? Response.json(loadFixture(options.enums)) : new Response('not found', { status: 404 })
    }
    const versionMatch = url.pathname.match(/^\/model-versions\/(\d+)$/)
    if (versionMatch) {
      const file = options.versions?.[versionMatch[1]]
      return file ? Response.json(loadFixture(file)) : new Response('not found', { status: 404 })
    }
    const hashMatch = url.pathname.match(/^\/model-versions\/by-hash\/(.+)$/)
    if (hashMatch) {
      const file = options.byHash?.[hashMatch[1]]
      return file ? Response.json(loadFixture(file)) : new Response('not found', { status: 404 })
    }
    const downloadMatch = url.pathname.match(/^\/api\/download\/models\/(\d+)$/)
    if (downloadMatch) {
      const fileId = url.searchParams.get('fileId') ?? ''
      const forced = options.downloadStatus?.[fileId]
      if (forced) return new Response('denied', { status: forced })
      return new Response(null, { status: 302, headers: { location: `${storageOrigin}/signed-${fileId}` } })
    }
    return new Response('not found', { status: 404 })
  } })
  apiOrigin = `http://127.0.0.1:${api.port}`

  return {
    get apiOrigin() {
      return apiOrigin
    },
    storageOrigin,
    get baseUrl() {
      return apiOrigin
    },
    close: async () => {
      await api.stop(true)
      await storage.stop(true)
    },
  }
}
