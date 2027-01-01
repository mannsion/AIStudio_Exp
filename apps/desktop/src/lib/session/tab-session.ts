import { SESSION_QUERY } from '~/lib/events/contract'

/**
 * The browser tab session: one id per tab, kept in that tab's sessionStorage (ids only; all state is server-side).
 * A duplicated tab copies sessionStorage; tabs announce their id on a BroadcastChannel and a copy that hears its
 * own id from an older tab takes a new one. Sent with every server function (SESSION_HEADER) and the WebSocket.
 */
const KEY = 'aistudio.session'
const CHANNEL = 'aistudio.session'
let current: string | null = null

function create() {
  const id = crypto.randomUUID()
  try { sessionStorage.setItem(KEY, id) } catch { /* private mode: the id lives for this page only */ }
  return id
}

/** This tab's session id (browser only). */
export function tabSessionId(): string {
  if (current) return current
  let stored: string | null = null
  try { stored = sessionStorage.getItem(KEY) } catch { /* unavailable */ }
  current = stored ?? create()
  if (typeof BroadcastChannel === 'function') {
    const bornAt = performance.timeOrigin
    const channel = new BroadcastChannel(CHANNEL)
    channel.onmessage = (event: MessageEvent<{ id: string; bornAt: number }>) => {
      if (event.data.id !== current) return
      // Two tabs share an id: the newer one (a duplicate) takes a fresh id; the older one keeps it.
      if (event.data.bornAt < bornAt) { current = create(); channel.postMessage({ id: current, bornAt }) }
      else channel.postMessage({ id: current, bornAt })
    }
    channel.postMessage({ id: current, bornAt })
  }
  return current
}

/**
 * A same-origin URL the browser loads by itself (an `<img>`, a download link), carrying this tab's session id as a
 * query parameter because such requests cannot send SESSION_HEADER (the event stream does the same).
 */
export function withTabSession(path: string): string {
  if (typeof window === 'undefined') return path
  return `${path}${path.includes('?') ? '&' : '?'}${SESSION_QUERY}=${encodeURIComponent(tabSessionId())}`
}

const WORKSPACE_KEY = 'aistudio.workspace'

/** The workspace this tab last had open (an id), so a server restart, which forgets tab sessions, reopens the same one. */
export function rememberTabWorkspace(storeId: string) {
  try { sessionStorage.setItem(WORKSPACE_KEY, storeId) } catch { /* unavailable: a restart falls back to the last workspace */ }
}

export function rememberedTabWorkspace(): string | null {
  try { return sessionStorage.getItem(WORKSPACE_KEY) } catch { return null }
}
