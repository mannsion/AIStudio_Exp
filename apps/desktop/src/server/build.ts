import { BUILD_HEADER, BUILD_ID, STALE_HEADER } from '~/lib/build'

/**
 * The server half of src/lib/build.ts. A server function call from another build is refused before it runs (the
 * caller reloads; an old bundle without the reload shows the message). Pages are never stored by the browser, so its
 * back/forward history cannot bring back a page of an earlier build.
 */
export function staleCallResponse(request: Request, build = BUILD_ID): Response | null {
  if (request.headers.get(BUILD_HEADER) === build) return null
  return new Response('AIStudio was updated. Reload the page.', {
    status: 409,
    headers: { 'content-type': 'text/plain; charset=utf-8', 'cache-control': 'no-store', [STALE_HEADER]: build },
  })
}

/** An HTML page marked not to be stored; other responses unchanged. */
export function withoutStorage(response: Response): Response {
  if (!response.headers.get('content-type')?.includes('text/html')) return response
  try {
    response.headers.set('cache-control', 'no-store')
    return response
  } catch {
    // immutable headers (a fetched response): a copy with the header
    const copy = new Response(response.body, response)
    copy.headers.set('cache-control', 'no-store')
    return copy
  }
}
