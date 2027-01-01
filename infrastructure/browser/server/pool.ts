import { browserPolicy } from './configuration.ts'
import { chromium, type Browser, type BrowserContext, type LaunchOptions, type Page, type Route } from 'playwright-core'
import type { UrlPolicy } from './policy.ts'
import type { SearchEngine } from './search.ts'
import type { BrowserErrorCode, BrowserHealth, BrowserSessionInfo } from './types.ts'

export const VERSION = '0.1.0'

const DEFAULT_SESSION_IDLE_MS = browserPolicy.pool.sessionIdleMs
const DEFAULT_BROWSER_IDLE_MS = browserPolicy.pool.browserIdleMs
const DEFAULT_SESSION_WAIT_MS = browserPolicy.pool.sessionWaitMs
/** Between two page loads on the same site, across all sessions: ordinary pacing, so busy agents do not trip rate limits. */
const DEFAULT_HOST_GAP_MS = browserPolicy.pool.hostGapMs
const BLOCKED_RESOURCE_TYPES = new Set(browserPolicy.pool.blockedResources)

/** Carries the HTTP status/code for `handler.ts` to map straight onto a `BrowserError`. */
export class BrowserHttpError extends Error {
  readonly status: number
  readonly code: BrowserErrorCode
  constructor(status: number, code: BrowserErrorCode, message: string) {
    super(message)
    this.status = status
    this.code = code
  }
}

function shortMessage(error: unknown): string {
  const message = error instanceof Error ? error.message : String(error)
  const firstLine = message.split('\n')[0] ?? message
  return firstLine.length > browserPolicy.page.errorChars ? `${firstLine.slice(0, browserPolicy.page.errorChars)}…` : firstLine
}

/** The last extracted view of a session's page; `null` until something has been opened. */
export type PageCache = { url: string; title: string; status: number | null; text: string }

export type SessionRecord = {
  id: string
  context: BrowserContext
  page: Page
  createdAt: number
  lastUsedAt: number
  busy: boolean
  /** Count of serialized actions queued or running, so `busy` only clears when the last one does. */
  pending: number
  /** The per-session promise chain: each action is appended to it so actions run one at a time. */
  chain: Promise<unknown>
  idleTimer: ReturnType<typeof setTimeout> | undefined
  cache: PageCache | null
  /** Frees this session's pool slot; called once, from `closeSession`. */
  release: () => void
}

/** Runs `fn` after any action already queued on `session`, and only after; never concurrently. */
export function serialize<T>(session: SessionRecord, fn: () => Promise<T>): Promise<T> {
  session.pending += 1
  session.busy = true
  const run = session.chain.then(fn, fn)
  session.chain = run.then(
    () => undefined,
    () => undefined,
  )
  // `run` itself is returned for the caller to await/catch; this bookkeeping copy must not
  // become a second, unobserved rejection, so it swallows the error after noting it ran.
  run
    .finally(() => {
      session.pending -= 1
      if (session.pending <= 0) session.busy = false
      session.lastUsedAt = Date.now()
    })
    .catch(() => {})
  return run
}

/** FIFO async semaphore: `acquire` resolves with a release callback, or rejects 503 busy on timeout. */
class Semaphore {
  private active = 0
  private readonly queue: { resolve: () => void; reject: (error: Error) => void; timer?: ReturnType<typeof setTimeout> }[] = []

  constructor(private readonly max: number) {}

  get waiting(): number {
    return this.queue.length
  }

  async acquire(timeoutMs: number): Promise<() => void> {
    if (this.active < this.max) {
      this.active += 1
      return () => this.release()
    }
    await new Promise<void>((resolve, reject) => {
      const entry: { resolve: () => void; reject: (error: Error) => void; timer?: ReturnType<typeof setTimeout> } = { resolve, reject }
      entry.timer = setTimeout(() => {
        const index = this.queue.indexOf(entry)
        if (index >= 0) {
          this.queue.splice(index, 1)
          reject(new BrowserHttpError(503, 'busy', 'Every session slot stayed taken while this one waited.'))
        }
      }, timeoutMs)
      this.queue.push(entry)
    })
    // Handed the slot directly by release(): `active` already accounts for it.
    return () => this.release()
  }

  private release() {
    const next = this.queue.shift()
    if (next) {
      if (next.timer !== undefined) clearTimeout(next.timer)
      next.resolve() // slot transferred to the waiter; `active` is unchanged
      return
    }
    this.active -= 1
  }
}

export type BrowserPoolOptions = {
  maxSessions: number
  policy: UrlPolicy
  /** Tried in order by `search` (search.ts). */
  searchEngines: SearchEngine[]
  launchOptions?: LaunchOptions
  sessionIdleMs?: number
  browserIdleMs?: number
  sessionWaitMs?: number
  /** Minimum time between page loads on one host (default 1s; tests use 0). */
  hostGapMs?: number
}

/**
 * Owns the one Chromium instance (launched lazily, closed after an idle period, relaunched on
 * crash) and the sessions (each its own context + page) drawn from it, up to `maxSessions` at
 * once.
 */
export class BrowserPool {
  readonly policy: UrlPolicy
  readonly searchEngines: SearchEngine[]
  private readonly options: BrowserPoolOptions
  private readonly semaphore: Semaphore
  private readonly sessions = new Map<string, SessionRecord>()
  private browser: Browser | null = null
  private launching: Promise<Browser> | null = null
  private status: 'stopped' | 'starting' | 'running' = 'stopped'
  private browserIdleTimer: ReturnType<typeof setTimeout> | undefined
  /** Chromium's own user agent with "Headless" removed: the real version and platform, as a person's Chromium sends it. */
  private userAgent: string | undefined
  private readonly nextVisit = new Map<string, number>()

  constructor(options: BrowserPoolOptions) {
    this.options = options
    this.policy = options.policy
    this.searchEngines = options.searchEngines
    this.semaphore = new Semaphore(options.maxSessions)
  }

  health(): BrowserHealth {
    return {
      ok: true,
      version: VERSION,
      browser: this.status,
      sessions: { open: this.sessions.size, waiting: this.semaphore.waiting, max: this.options.maxSessions },
    }
  }

  listSessions(): BrowserSessionInfo[] {
    return [...this.sessions.values()].map((session) => ({
      id: session.id,
      url: session.cache?.url ?? null,
      title: session.cache?.title ?? null,
      createdAt: session.createdAt,
      lastUsedAt: session.lastUsedAt,
      busy: session.busy,
    }))
  }

  /** Returns the session for `id`, creating it (and waiting for a free slot) if it is new. */
  async acquire(id: string): Promise<SessionRecord> {
    const existing = this.sessions.get(id)
    if (existing) {
      this.resetIdleTimer(existing)
      return existing
    }

    const release = await this.semaphore.acquire(this.options.sessionWaitMs ?? DEFAULT_SESSION_WAIT_MS)
    try {
      const browser = await this.ensureBrowser()
      const context = await browser.newContext({
        acceptDownloads: false,
        serviceWorkers: 'block',
        javaScriptEnabled: true,
        viewport: browserPolicy.pool.viewport,
        ...(this.userAgent ? { userAgent: this.userAgent } : {}),
        locale: browserPolicy.pool.locale,
      })
      await context.route('**/*', (route) => this.handleRoute(route))
      const page = await context.newPage()
      const session: SessionRecord = {
        id,
        context,
        page,
        createdAt: Date.now(),
        lastUsedAt: Date.now(),
        busy: false,
        pending: 0,
        chain: Promise.resolve(),
        idleTimer: undefined,
        cache: null,
        release,
      }
      this.sessions.set(id, session)
      this.cancelBrowserIdleClose()
      this.resetIdleTimer(session)
      return session
    } catch (error) {
      release()
      throw error
    }
  }

  /** Closes a session (DELETE route, or the idle timer); returns whether it existed. */
  async closeSession(id: string): Promise<boolean> {
    const session = this.sessions.get(id)
    if (!session) return false
    this.sessions.delete(id)
    if (session.idleTimer !== undefined) clearTimeout(session.idleTimer)
    try {
      await session.context.close()
    } catch {
      // already gone, e.g. the browser crashed first
    }
    session.release()
    if (this.sessions.size === 0) this.scheduleBrowserIdleClose()
    return true
  }

  /** Test/process teardown: closes every session and Chromium itself. */
  async shutdown(): Promise<void> {
    this.cancelBrowserIdleClose()
    for (const id of [...this.sessions.keys()]) await this.closeSession(id)
    const browser = this.browser
    this.browser = null
    this.status = 'stopped'
    if (browser) {
      try {
        await browser.close()
      } catch {
        // ignore
      }
    }
  }

  private resetIdleTimer(session: SessionRecord) {
    if (session.idleTimer !== undefined) clearTimeout(session.idleTimer)
    session.idleTimer = setTimeout(() => {
      void this.closeSession(session.id)
    }, this.options.sessionIdleMs ?? DEFAULT_SESSION_IDLE_MS)
  }

  private scheduleBrowserIdleClose() {
    if (this.browserIdleTimer !== undefined) clearTimeout(this.browserIdleTimer)
    this.browserIdleTimer = setTimeout(() => {
      void (async () => {
        if (this.sessions.size > 0) return
        const browser = this.browser
        this.browser = null
        this.status = 'stopped'
        if (browser) {
          try {
            await browser.close()
          } catch {
            // ignore
          }
        }
      })()
    }, this.options.browserIdleMs ?? DEFAULT_BROWSER_IDLE_MS)
  }

  private cancelBrowserIdleClose() {
    if (this.browserIdleTimer !== undefined) {
      clearTimeout(this.browserIdleTimer)
      this.browserIdleTimer = undefined
    }
  }

  /** Wait until this host may be loaded again (see DEFAULT_HOST_GAP_MS); reserves the next slot for the caller. */
  async pace(url: string): Promise<void> {
    const gap = this.options.hostGapMs ?? DEFAULT_HOST_GAP_MS
    if (gap <= 0) return
    let host: string
    try { host = new URL(url).hostname } catch { return }
    const now = Date.now()
    const at = Math.max(now, this.nextVisit.get(host) ?? 0)
    this.nextVisit.set(host, at + gap)
    if (this.nextVisit.size > browserPolicy.pool.hostCacheEntries) {
      for (const [key, until] of this.nextVisit) if (until < now) this.nextVisit.delete(key)
    }
    if (at > now) await new Promise((done) => setTimeout(done, at - now))
  }

  private async ensureBrowser(): Promise<Browser> {
    if (this.browser) return this.browser
    if (this.launching) return this.launching
    this.status = 'starting'
    this.launching = (async () => {
      const launchOptions = this.options.launchOptions ?? { channel: 'chromium', headless: true, args: ['--no-sandbox'] }
      const browser = await chromium.launch(launchOptions)
      const probe = await browser.newPage()
      this.userAgent = (await probe.evaluate(() => navigator.userAgent)).replace('HeadlessChrome', 'Chrome')
      await probe.close()
      browser.on('disconnected', () => this.handleDisconnected())
      this.browser = browser
      this.status = 'running'
      return browser
    })()
    try {
      return await this.launching
    } catch (error) {
      this.status = 'stopped'
      throw new BrowserHttpError(500, 'browser_failed', `Chromium failed to start: ${shortMessage(error)}`)
    } finally {
      this.launching = null
    }
  }

  /** Chromium crashed or otherwise disconnected: every session is gone with it. */
  private handleDisconnected() {
    this.status = 'stopped'
    this.browser = null
    this.cancelBrowserIdleClose()
    for (const session of this.sessions.values()) {
      if (session.idleTimer !== undefined) clearTimeout(session.idleTimer)
      try {
        session.release()
      } catch {
        // ignore
      }
    }
    this.sessions.clear()
  }

  private async handleRoute(route: Route): Promise<void> {
    const request = route.request()
    if (BLOCKED_RESOURCE_TYPES.has(request.resourceType())) {
      await route.abort().catch(() => {})
      return
    }
    try {
      const check = await this.policy(request.url())
      if (!check.allowed) {
        await route.abort().catch(() => {})
        return
      }
      await route.continue()
    } catch {
      await route.abort().catch(() => {})
    }
  }
}
