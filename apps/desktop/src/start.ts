import { createCsrfMiddleware, createMiddleware, createStart } from '@tanstack/react-start'
import { SESSION_HEADER, SESSION_QUERY } from './lib/events/contract'
import { BUILD_HEADER, BUILD_ID, STALE_HEADER } from './lib/build'

// Every request carries the requesting browser tab's session id (see `src/lib/session/tab-session.ts`
// and `src/server/workspaces/sessions.ts`); this must run first so every later middleware, server
// function and `activeFileStore()`/`activeWorkspace()` call sees the right tab session via AsyncLocalStorage.
const tabSessionContext = createMiddleware().server(async (context) => {
  const { runWithSession, touchSession, ensureSessionCleanup } = await import('./server/workspaces/sessions')
  // Requests the browser makes by itself (images, downloads) carry the id as a query parameter instead.
  const id = context.request.headers.get(SESSION_HEADER) ?? (context.handlerType === 'serverFn' ? null : new URL(context.request.url).searchParams.get(SESSION_QUERY))
  if (id) { touchSession(id); ensureSessionCleanup() }
  // The event bus (the hub socket to Conductor, storage bridge, Conductor live contexts) starts with the first request; idempotent.
  void import('./server/events/sources').then(({ startEventSources }) => startEventSources()).catch(() => {})
  return await runWithSession(id, () => context.next())
})

// A tab on a workspace with a password reaches it only with that workspace's unlock cookie; without it the tab leaves the
// workspace before the request runs (src/server/workspaces/password.ts, session.ts `enforceWorkspaceLock`).
const workspaceLock = createMiddleware().server(async (context) => {
  const { enforceWorkspaceLock } = await import('./server/workspaces/session')
  await enforceWorkspaceLock(context.request.headers.get('cookie'))
  return context.next()
})

// Server function calls from other app code than this server's are refused, and pages are never stored (server/build.ts).
const sameBuild = createMiddleware().server(async (context) => {
  const { staleCallResponse, withoutStorage } = await import('./server/build')
  if (context.handlerType === 'serverFn') return staleCallResponse(context.request) ?? context.next()
  const result = await context.next()
  if (result instanceof Response) return withoutStorage(result)
  return { ...result, response: withoutStorage(result.response) }
})

// The catch-all app must never render infrastructure URLs while gateway routes are warming up.
const infrastructureNamespaces = createMiddleware().server(async (context) => {
  const { infrastructureNamespaceResponse } = await import('./server/startup/namespace')
  return infrastructureNamespaceResponse(context.pathname) ?? context.next()
})

// Request middleware does not yet have server-function metadata in this TanStack version.
// API routes are checked here; functions are checked below once trusted compiler metadata exists.
const storageRequests = createMiddleware().server(async (context) => {
  if (context.handlerType === 'serverFn') return context.next()
  const { storageAccess } = await import('./server/global-store/access')
  const denied = await storageAccess({ kind: 'request', pathname: context.pathname })
  if (denied) return denied
  const { setupAccess } = await import('./server/setup/access')
  const setupDenied = await setupAccess({ kind: 'request', pathname: context.pathname })
  if (setupDenied) return setupDenied
  return context.next()
})

const storageFunctions = createMiddleware({ type: 'function' }).server(async (context) => {
  const { storageAccess, rejectStorageFunction } = await import('./server/global-store/access')
  const denied = await storageAccess({ kind: 'serverFn', meta: context.serverFnMeta })
  if (denied) {
    const { getRequest, setResponseStatus, setResponseHeader } = await import('@tanstack/react-start/server')
    rejectStorageFunction(denied, getRequest(), { setStatus: setResponseStatus, setHeader: setResponseHeader })
  }
  const { setupAccess, rejectSetupFunction } = await import('./server/setup/access')
  if (await setupAccess({ kind: 'serverFn', meta: context.serverFnMeta })) {
    const { getRequest, setResponseStatus, setResponseHeader } = await import('@tanstack/react-start/server')
    rejectSetupFunction(getRequest(), { setStatus: setResponseStatus, setHeader: setResponseHeader })
  }
  return context.next()
})

export const startInstance = createStart(() => ({
  requestMiddleware: [
    sameBuild,
    tabSessionContext,
    workspaceLock,
    infrastructureNamespaces,
    createCsrfMiddleware({
      filter: (ctx) => ctx.handlerType === 'serverFn',
    }),
    storageRequests,
  ],
  functionMiddleware: [storageFunctions],
  serverFns: {
    // Client-side only (see `CustomFetch` doc): attaches this tab's session id to every server
    // function call so the server middleware above can resolve its attached workspace.
    fetch: async (input, init) => {
      if (typeof window === 'undefined') return fetch(input, init)
      const { tabSessionId } = await import('./lib/session/tab-session')
      const headers = new Headers(init?.headers)
      headers.set(SESSION_HEADER, tabSessionId())
      headers.set(BUILD_HEADER, BUILD_ID)
      const response = await fetch(input, { ...init, headers })
      const server = response.headers.get(STALE_HEADER)
      if (server) {
        // This tab runs other code than the server: load the server's. Once per server build, so a page that still
        // gets old code (a proxy cache) shows the refusal instead of reloading forever.
        const key = 'aistudio.reloaded-for-build'
        let reloaded = false
        try { reloaded = sessionStorage.getItem(key) === server; sessionStorage.setItem(key, server) } catch {}
        if (!reloaded) window.location.reload()
      }
      return response
    },
  },
}))
