/**
 * The browser service's HTTP contract: a headless Chromium that agents (the AI
 * proxy's browser toolset) use to search the web and read pages as text. One
 * browser serves many agents at once: each session is its own isolated browser
 * context (cookies, storage, history) with one page, and sessions run in
 * parallel up to a limit; more wait their turn. Sessions live in memory only.
 *
 *   GET    /health                     (no auth) BrowserHealth
 *   GET    /sessions                   BrowserSessionInfo[]
 *   POST   /sessions/:id/search        SearchRequest → SearchResult
 *   POST   /sessions/:id/open          OpenRequest   → PageView
 *   POST   /sessions/:id/read          ReadRequest   → PageView
 *   POST   /sessions/:id/find          FindRequest   → FindResult
 *   POST   /sessions/:id/click         ClickRequest  → PageView
 *   POST   /sessions/:id/type          TypeRequest   → PageView
 *   POST   /sessions/:id/back          {}            → PageView
 *   DELETE /sessions/:id               { closed: boolean }
 *
 * Every route but /health needs `Authorization: Bearer <data/api.token>`.
 * Session ids are chosen by the caller (the proxy uses its agent run id,
 * 1–128 chars of [A-Za-z0-9._:-]); the first action on an unknown id opens the
 * session. Actions on one session run one at a time, in arrival order.
 * Errors answer `BrowserError` with the status given for each code.
 */

export type BrowserHealth = {
  ok: true
  version: string
  /** Chromium starts with the first session and stops after a while with none. */
  browser: 'stopped' | 'starting' | 'running'
  sessions: { open: number; waiting: number; max: number }
}

export type BrowserSessionInfo = {
  id: string
  url: string | null
  title: string | null
  createdAt: number
  lastUsedAt: number
  /** An action is running on it right now. */
  busy: boolean
}

export type SearchRequest = { query: string; limit?: number }
export type SearchResult = {
  query: string
  results: { title: string; url: string; snippet: string }[]
}

export type OpenRequest = { url: string }
/** Continue reading the current page; `offset` comes from the previous view's `nextOffset`. */
export type ReadRequest = { offset?: number; length?: number }
export type FindRequest = { text: string; limit?: number }
/** `ref` is a number shown in the page text, e.g. the 12 in `[Install][12]`. */
export type ClickRequest = { ref: number }
export type TypeRequest = { ref: number; text: string; submit?: boolean }

/**
 * The current page as plain text for a model, one slice at a time. Text keeps
 * headings (`#`), lists, tables and code blocks (fenced) of the main content;
 * navigation, scripts, styles and hidden elements are dropped. Links read
 * `[text][12]`, form fields `[input 13: placeholder]`, buttons `[button 14: label]`,
 * where the number is the `ref` for click/type. Refs change when the page does.
 */
export type PageView = {
  url: string
  title: string
  /** HTTP status of the main document, when there was one. */
  status: number | null
  content: string
  /** Where `content` starts in the page text, and the page text's full length. */
  offset: number
  total: number
  /** Pass to `read` for the next slice; null at the end. */
  nextOffset: number | null
}

export type FindResult = {
  url: string
  /** Where each match is in the page text, with the text around it. */
  matches: { offset: number; excerpt: string }[]
  total: number
}

export type BrowserErrorCode =
  | 'unauthorized' // 401
  | 'bad_request' // 400: invalid body, id or url
  | 'blocked_url' // 403: not http(s), or a local/private network address
  | 'bot_check' // 403: the site answered with a bot check or CAPTCHA (never bypassed: use another source)
  | 'no_page' // 409: read/find/click/type/back before anything is open
  | 'unknown_ref' // 404: the ref is not on the current page
  | 'not_found' // 404: unknown route
  | 'busy' // 503: every session slot stayed taken while this one waited
  | 'timeout' // 504: the page or action took too long
  | 'navigation_failed' // 502: DNS, TLS, connection or HTTP-level failure
  | 'browser_failed' // 500: Chromium crashed or could not start

export type BrowserError = { error: { code: BrowserErrorCode; message: string } }
