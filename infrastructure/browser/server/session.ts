import { browserPolicy } from './configuration.ts'
import type { Page, Response as PageResponse } from 'playwright-core'
import { botCheckReason } from './bot-check.ts'
import { extractPage } from './extract.ts'
import { BrowserHttpError, serialize, type BrowserPool, type PageCache, type SessionRecord } from './pool.ts'
import type { FindResult, PageView, SearchResult } from './types.ts'

const MAX_PAGE_CHARS = browserPolicy.page.maxChars
const MAX_TITLE_CHARS = browserPolicy.page.titleChars
const DEFAULT_READ_LENGTH = browserPolicy.page.readDefaultChars
const MAX_READ_LENGTH = browserPolicy.page.readMaxChars
const DEFAULT_FIND_LIMIT = browserPolicy.page.findDefaultResults
const MAX_FIND_LIMIT = browserPolicy.page.findMaxResults
const DEFAULT_SEARCH_LIMIT = browserPolicy.page.searchDefaultResults
const MAX_SEARCH_LIMIT = browserPolicy.page.searchMaxResults
const GOTO_TIMEOUT_MS = browserPolicy.page.navigationMs
const NETWORK_IDLE_MS = browserPolicy.page.networkIdleMs
const ACTION_TIMEOUT_MS = browserPolicy.page.actionMs

function shortMessage(error: unknown): string {
  const message = error instanceof Error ? error.message : String(error)
  const firstLine = message.split('\n')[0] ?? message
  return firstLine.length > browserPolicy.page.errorChars ? `${firstLine.slice(0, browserPolicy.page.errorChars)}…` : firstLine
}

function isTimeout(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error)
  return /timeout/i.test(message) && /exceeded/i.test(message)
}

function mapNavigationError(error: unknown): BrowserHttpError {
  if (isTimeout(error)) return new BrowserHttpError(504, 'timeout', 'Navigation timed out.')
  return new BrowserHttpError(502, 'navigation_failed', shortMessage(error))
}

function mapActionError(error: unknown): BrowserHttpError {
  if (isTimeout(error)) return new BrowserHttpError(504, 'timeout', 'The action timed out.')
  return new BrowserHttpError(502, 'navigation_failed', shortMessage(error))
}

async function waitForNetworkIdle(page: Page): Promise<void> {
  try {
    await page.waitForLoadState('networkidle', { timeout: NETWORK_IDLE_MS })
  } catch {
    // the page only needs to be interactive, not perfectly idle; ignore the timeout
  }
}

async function captureExtract(session: SessionRecord, status: number | null): Promise<PageCache> {
  const { title, text } = await session.page.evaluate(extractPage, MAX_PAGE_CHARS)
  const cache: PageCache = { url: session.page.url(), title: title.slice(0, MAX_TITLE_CHARS), status, text }
  session.cache = cache
  return cache
}

function sliceView(cache: PageCache, offset: number, length: number): PageView {
  const total = cache.text.length
  const start = Math.min(Math.max(Math.trunc(offset) || 0, 0), total)
  const end = Math.min(start + Math.max(Math.trunc(length) || 0, 0), total)
  return {
    url: cache.url,
    title: cache.title,
    status: cache.status,
    content: cache.text.slice(start, end),
    offset: start,
    total,
    nextOffset: end < total ? end : null,
  }
}

function requireCache(session: SessionRecord): PageCache {
  if (!session.cache) throw new BrowserHttpError(409, 'no_page', 'Nothing is open in this session yet; call open or search first.')
  return session.cache
}

async function requireLocator(session: SessionRecord, ref: number) {
  if (!Number.isInteger(ref) || ref < 1) throw new BrowserHttpError(400, 'bad_request', 'ref must be a positive integer.')
  const locator = session.page.locator(`[data-pbx-ref="${ref}"]`)
  if ((await locator.count()) === 0) throw new BrowserHttpError(404, 'unknown_ref', `No element with ref ${ref} on the current page.`)
  return locator.first()
}

/** Waits briefly for a navigation the action might trigger; returns its response, or null if none happened. */
async function withPossibleNavigation(page: Page, act: () => Promise<void>): Promise<PageResponse | null> {
  const [response] = await Promise.all([
    page.waitForNavigation({ waitUntil: 'domcontentloaded', timeout: ACTION_TIMEOUT_MS }).catch(() => null),
    act(),
  ])
  return response
}

/** A bot check is reported, never worked around: the agent gets `bot_check` and uses another source. */
async function refuseBotCheck(session: SessionRecord, response: PageResponse | null) {
  const reason = await botCheckReason(session.page, response)
  if (!reason) return
  let host = session.page.url()
  try { host = new URL(host).hostname } catch { /* keep the raw URL */ }
  throw new BrowserHttpError(403, 'bot_check', `${host} answered with ${reason} instead of the page. Try another source.`)
}

export async function runOpen(pool: BrowserPool, id: string, url: string): Promise<PageView> {
  const session = await pool.acquire(id)
  return await serialize(session, async () => {
    const check = await pool.policy(url)
    if (!check.allowed) throw new BrowserHttpError(403, 'blocked_url', check.reason)
    await pool.pace(url)
    let response
    try {
      response = await session.page.goto(url, { waitUntil: 'domcontentloaded', timeout: GOTO_TIMEOUT_MS })
    } catch (error) {
      throw mapNavigationError(error)
    }
    await waitForNetworkIdle(session.page)
    await refuseBotCheck(session, response)
    const cache = await captureExtract(session, response ? response.status() : null)
    return sliceView(cache, 0, DEFAULT_READ_LENGTH)
  })
}

export async function runRead(pool: BrowserPool, id: string, offset = 0, length = DEFAULT_READ_LENGTH): Promise<PageView> {
  const session = await pool.acquire(id)
  return await serialize(session, async () => {
    const cache = requireCache(session)
    const clampedLength = Math.min(Math.max(length, 0), MAX_READ_LENGTH)
    return sliceView(cache, offset, clampedLength)
  })
}

export async function runFind(pool: BrowserPool, id: string, text: string, limit = DEFAULT_FIND_LIMIT): Promise<FindResult> {
  const session = await pool.acquire(id)
  return await serialize(session, async () => {
    const cache = requireCache(session)
    const clampedLimit = Math.min(Math.max(limit, 1), MAX_FIND_LIMIT)
    const matches: { offset: number; excerpt: string }[] = []
    let total = 0
    const needle = text.toLowerCase()
    if (needle.length > 0) {
      const haystack = cache.text.toLowerCase()
      let index = haystack.indexOf(needle)
      while (index !== -1) {
        total += 1
        if (matches.length < clampedLimit) {
          const start = Math.max(0, index - browserPolicy.page.findContextChars)
          const end = Math.min(cache.text.length, index + needle.length + browserPolicy.page.findContextChars)
          matches.push({ offset: index, excerpt: cache.text.slice(start, end) })
        }
        index = haystack.indexOf(needle, index + needle.length)
      }
    }
    return { url: cache.url, matches, total }
  })
}

export async function runClick(pool: BrowserPool, id: string, ref: number): Promise<PageView> {
  const session = await pool.acquire(id)
  return await serialize(session, async () => {
    requireCache(session)
    const locator = await requireLocator(session, ref)
    let response
    try {
      response = await withPossibleNavigation(session.page, () => locator.click({ timeout: ACTION_TIMEOUT_MS }))
    } catch (error) {
      throw mapActionError(error)
    }
    await waitForNetworkIdle(session.page)
    await refuseBotCheck(session, response)
    const cache = await captureExtract(session, response ? response.status() : session.cache?.status ?? null)
    return sliceView(cache, 0, DEFAULT_READ_LENGTH)
  })
}

export async function runType(pool: BrowserPool, id: string, ref: number, text: string, submit?: boolean): Promise<PageView> {
  const session = await pool.acquire(id)
  return await serialize(session, async () => {
    requireCache(session)
    const locator = await requireLocator(session, ref)
    let response = null
    try {
      await locator.fill(text, { timeout: ACTION_TIMEOUT_MS })
      if (submit) {
        response = await withPossibleNavigation(session.page, () => locator.press('Enter', { timeout: ACTION_TIMEOUT_MS }))
      }
    } catch (error) {
      throw mapActionError(error)
    }
    await waitForNetworkIdle(session.page)
    await refuseBotCheck(session, response)
    const cache = await captureExtract(session, response ? response.status() : session.cache?.status ?? null)
    return sliceView(cache, 0, DEFAULT_READ_LENGTH)
  })
}

export async function runBack(pool: BrowserPool, id: string): Promise<PageView> {
  const session = await pool.acquire(id)
  return await serialize(session, async () => {
    requireCache(session)
    let response
    try {
      response = await session.page.goBack({ waitUntil: 'domcontentloaded', timeout: ACTION_TIMEOUT_MS })
    } catch (error) {
      throw mapActionError(error)
    }
    if (!response) throw new BrowserHttpError(409, 'no_page', 'No previous page in this session.')
    await waitForNetworkIdle(session.page)
    await refuseBotCheck(session, response)
    const cache = await captureExtract(session, response.status())
    return sliceView(cache, 0, DEFAULT_READ_LENGTH)
  })
}

/**
 * Search with the pool's engines in order (search.ts): an engine that refuses the request
 * (blocked, captcha, error status) or shows no results hands over to the next. The session's
 * current page is the results page of the engine that answered.
 */
export async function runSearch(pool: BrowserPool, id: string, query: string, limit = DEFAULT_SEARCH_LIMIT): Promise<SearchResult> {
  const session = await pool.acquire(id)
  return await serialize(session, async () => {
    const clampedLimit = Math.min(Math.max(limit, 1), MAX_SEARCH_LIMIT)
    const refused: string[] = []
    for (const engine of pool.searchEngines) {
      const searchUrl = engine.url(query)
      const check = await pool.policy(searchUrl)
      if (!check.allowed) throw new BrowserHttpError(403, 'blocked_url', check.reason)
      await pool.pace(searchUrl)
      let response
      try {
        response = await session.page.goto(searchUrl, { waitUntil: 'domcontentloaded', timeout: GOTO_TIMEOUT_MS })
      } catch (error) {
        refused.push(`${engine.id}: ${mapNavigationError(error).message}`)
        continue
      }
      const status = response ? response.status() : null
      if (status !== null && status !== 200) {
        refused.push(`${engine.id}: HTTP ${status}`)
        continue
      }
      await waitForNetworkIdle(session.page)
      const botCheck = await botCheckReason(session.page, response)
      if (botCheck) {
        refused.push(`${engine.id}: ${botCheck}`)
        continue
      }
      const results = engine.parse(await session.page.content(), clampedLimit)
      await captureExtract(session, status)
      if (results.length) return { query, results }
      refused.push(`${engine.id}: no results`)
    }
    if (refused.every((reason) => reason.endsWith('no results'))) return { query, results: [] }
    throw new BrowserHttpError(502, 'navigation_failed', `No search engine answered (${refused.join('; ')}).`)
  })
}
