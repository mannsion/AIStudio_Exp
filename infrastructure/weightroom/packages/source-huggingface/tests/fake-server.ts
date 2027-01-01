import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath as fromFileUrl } from 'node:url'
import { README_FIXTURES } from './fixtures/readmes.ts'

const FIXTURES = fromFileUrl(new URL('./fixtures/', import.meta.url))

function loadJson(name: string): unknown {
  return JSON.parse(readFileSync(join(FIXTURES, name), 'utf8'))
}

function loadText(name: string): string {
  return README_FIXTURES[name] ?? readFileSync(join(FIXTURES, name), 'utf8')
}

export type RepoFixture = {
  model: string // fixture file for GET /api/models/{repo}
  tree: string // fixture file for GET /api/models/{repo}/tree/{commit}
  readme?: string // fixture file for GET /{repo}/resolve/{commit}/README.md (omit => 404)
}

export type FakeHfOptions = {
  /** token the server requires on every /api/* route (the "huggingface.co origin") */
  requireToken?: string
  /** repo id ('org/repo') -> its fixtures */
  repos?: Record<string, RepoFixture>
  /** paginate `GET /api/models/{repo}/tree` into pages of this size (tests Link-header pagination) */
  treePageSize?: number
  /** paginate `GET /api/models` search results into pages of this size */
  searchPageSize?: number
  /** a recorded `GET /api/models` listing to serve instead of the repos' own fixtures */
  search?: string
  /** fixture for `GET /api/models-tags-by-type` (omit: 404, as an unreachable Hub) */
  tagsByType?: string
  /** force a status on a repo's file download (gated-repo style denial) */
  downloadStatus?: Record<string, number>
  /**
   * When set, an actual file download (not README.md) 302s to a separate fake "cdn-lfs" origin
   * instead of being served inline — matching how the real Hub redirects large/LFS files to a
   * cdn-lfs*.huggingface.co host. Lets tests assert the token is dropped on that cross-origin hop.
   */
  redirectDownloadsToCdn?: boolean
  onRequest?: (req: Request) => void
}

/** A fake huggingface.co: API routes + the bare `/{repo}/resolve/...` file routes on one origin,
 *  same as the real Hub, so auth-by-origin needs no special-casing in tests. */
export function startFakeHuggingFace(options: FakeHfOptions = {}) {
  let cdnOrigin = ''
  const cdn = Bun.serve({ port: 0, hostname: '127.0.0.1', fetch: (req) => {
    options.onRequest?.(req)
    if (req.headers.has('authorization')) return new Response('leaked token to cdn', { status: 400 })
    const url = new URL(req.url)
    const path = url.pathname.replace(/^\//, '')
    return new Response(`cdn-bytes:${path}`, { status: 200 })
  } })
  cdnOrigin = `http://127.0.0.1:${cdn.port}`

  const server = Bun.serve({ port: 0, hostname: '127.0.0.1', fetch: async (req) => {
    options.onRequest?.(req)
    const url = new URL(req.url)
    if (options.requireToken && url.pathname.startsWith('/api/')) {
      const auth = req.headers.get('authorization')
      if (auth !== `Bearer ${options.requireToken}`) return new Response('unauthorized', { status: 401 })
    }

    const modelMatch = url.pathname.match(/^\/api\/models\/([^/]+\/[^/]+)$/)
    if (modelMatch) {
      const repo = options.repos?.[modelMatch[1]]
      return repo ? Response.json(loadJson(repo.model)) : new Response('not found', { status: 404 })
    }

    const revisionMatch = url.pathname.match(/^\/api\/models\/([^/]+\/[^/]+)\/revision\/(.+)$/)
    if (revisionMatch) {
      const repo = options.repos?.[revisionMatch[1]]
      if (!repo) return new Response('not found', { status: 404 })
      const model = loadJson(repo.model) as { sha: string }
      return Response.json({ sha: model.sha })
    }

    const treeMatch = url.pathname.match(/^\/api\/models\/([^/]+\/[^/]+)\/tree\/(.+)$/)
    if (treeMatch) {
      const repo = options.repos?.[treeMatch[1]]
      if (!repo) return new Response('not found', { status: 404 })
      const all = loadJson(repo.tree) as unknown[]
      const pageSize = options.treePageSize ?? all.length
      const offset = Number(url.searchParams.get('_offset') ?? '0')
      const page = all.slice(offset, offset + pageSize)
      const headers = new Headers({ 'content-type': 'application/json' })
      if (offset + pageSize < all.length) {
        const next = new URL(req.url)
        next.searchParams.set('_offset', String(offset + pageSize))
        headers.set('link', `<${next.toString()}>; rel="next"`)
      }
      return new Response(JSON.stringify(page), { headers })
    }

    const downloadMatch = url.pathname.match(/^\/([^/]+\/[^/]+)\/resolve\/([^/]+)\/(.+)$/)
    if (downloadMatch) {
      const [, repoId, commit, path] = downloadMatch
      if (path === 'README.md') {
        const repo = options.repos?.[repoId]
        if (!repo?.readme) return new Response('not found', { status: 404 })
        return new Response(loadText(repo.readme), { headers: { 'content-type': 'text/markdown' } })
      }
      const forced = options.downloadStatus?.[`${repoId}/${path}`]
      if (forced) return new Response('denied', { status: forced })
      if (options.redirectDownloadsToCdn) {
        return new Response(null, { status: 302, headers: { location: `${cdnOrigin}/${repoId}/${commit}/${path}` } })
      }
      if (req.headers.has('range')) return new Response('partial-bytes', { status: 206, headers: { 'content-range': `bytes 0-12/13` } })
      return new Response(`bytes:${repoId}@${commit}:${path}`, { status: 200 })
    }

    if (url.pathname === '/api/models-tags-by-type') {
      return options.tagsByType ? Response.json(loadJson(options.tagsByType)) : new Response('not found', { status: 404 })
    }

    if (url.pathname === '/api/models') {
      // like the Hub: the next page is the same query plus an opaque `cursor` (here, an offset)
      const items = options.search
        ? loadJson(options.search) as unknown[]
        : (options.repos ? Object.values(options.repos) : []).map((r) => loadJson(r.model))
      const pageSize = options.searchPageSize ?? items.length
      const offset = Number(url.searchParams.get('cursor') ?? '0')
      const page = items.slice(offset, offset + pageSize)
      const headers = new Headers({ 'content-type': 'application/json' })
      if (offset + pageSize < items.length) {
        const next = new URL(req.url)
        next.searchParams.set('cursor', String(offset + pageSize))
        headers.set('link', `<${next.toString()}>; rel="next"`)
      }
      return new Response(JSON.stringify(page), { headers })
    }

    return new Response('not found', { status: 404 })
  } })
  const origin = `http://127.0.0.1:${server.port}`
  return {
    origin,
    baseUrl: origin,
    cdnOrigin,
    close: async () => {
      await server.stop(true)
      await cdn.stop(true)
    },
  }
}
