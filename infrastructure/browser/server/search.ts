import { browserPolicy } from './configuration.ts'
import type { SearchResult } from './types.ts'

/**
 * Search engines for the session's `search`: each turns a query into a results-page URL and
 * parses that page's HTML into results. Parsing is plain string work (no DOM), identical in a
 * unit test and in the service. The service tries the engines in order
 * (BROWSER_SEARCH_ENGINES, default duckduckgo,bing): engines turn automated visitors away at
 * times (DuckDuckGo answers 202/403 with a challenge), and the next one takes over.
 */
export type SearchEngine = {
  id: string
  url: (query: string) => string
  parse: (html: string, limit: number) => SearchResult['results']
}

const MAX_TITLE_CHARS = browserPolicy.page.titleChars

// --- DuckDuckGo (HTML endpoint) -----------------------------------------------------------

function stripTags(html: string): string {
  const withoutTags = html.replace(/<[^>]+>/g, ' ')
  const decoded = withoutTags
    .replace(/&nbsp;/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#0?39;/g, "'")
    .replace(/&#(\d+);/g, (_match, code: string) => String.fromCodePoint(Number(code)))
  return decoded.replace(/\s+/g, ' ').trim()
}

function findResultBlocks(html: string): string[] {
  const starts: number[] = []
  const openTagRe = /<div\b[^>]*\bclass="([^"]*)"[^>]*>/gi
  let match: RegExpExecArray | null
  while ((match = openTagRe.exec(html))) {
    if (match[1].split(/\s+/).includes('result')) starts.push(match.index)
  }
  return starts.map((start, i) => html.slice(start, i + 1 < starts.length ? starts[i + 1] : html.length))
}

function extractByClass(html: string, className: string): { href?: string; text: string } | null {
  const openRe = new RegExp(`<(\\w+)([^>]*\\bclass="[^"]*\\b${className}\\b[^"]*"[^>]*)>`, 'i')
  const openMatch = openRe.exec(html)
  if (!openMatch) return null
  const [fullOpenTag, tagName, attrs] = openMatch
  const hrefMatch = /href="([^"]*)"/i.exec(attrs)
  const closeIndex = html.indexOf(`</${tagName}>`, openMatch.index + fullOpenTag.length)
  const innerHtml = closeIndex >= 0 ? html.slice(openMatch.index + fullOpenTag.length, closeIndex) : ''
  return { href: hrefMatch ? hrefMatch[1] : undefined, text: stripTags(innerHtml) }
}

function decodeDuckDuckGoUrl(href: string): string | null {
  try {
    const normalized = href.startsWith('//') ? `https:${href}` : href
    const url = new URL(normalized, 'https://duckduckgo.com')
    const uddg = url.searchParams.get('uddg')
    return uddg ? decodeURIComponent(uddg) : url.href
  } catch {
    return null
  }
}

/** Parses a DuckDuckGo HTML-endpoint results page. Exported so tests can feed it a hand-written snippet. */
export function parseDuckDuckGoResults(html: string, limit: number): SearchResult['results'] {
  const out: SearchResult['results'] = []
  for (const block of findResultBlocks(html)) {
    const classMatch = /<div\b[^>]*\bclass="([^"]*)"/i.exec(block)
    const classes = classMatch ? classMatch[1].split(/\s+/) : []
    if (classes.includes('result--ad')) continue

    const titleInfo = extractByClass(block, 'result__a')
    if (!titleInfo || !titleInfo.href) continue
    const url = decodeDuckDuckGoUrl(titleInfo.href)
    if (!url) continue

    const snippetInfo = extractByClass(block, 'result__snippet')
    out.push({ title: titleInfo.text.slice(0, MAX_TITLE_CHARS), url, snippet: snippetInfo ? snippetInfo.text : '' })
    if (out.length >= limit) break
  }
  return out
}

// --- Bing -----------------------------------------------------------------------------------

/** Bing wraps result links as bing.com/ck/a?...&u=a1<base64url of the target>; unwrap them. */
export function decodeBingUrl(href: string): string | null {
  try {
    const url = new URL(href.replace(/&amp;/g, '&'), 'https://www.bing.com')
    if (/(^|\.)bing\.com$/.test(url.hostname) && url.pathname === '/ck/a') {
      const wrapped = url.searchParams.get('u')
      if (!wrapped?.startsWith('a1')) return null
      const base64 = wrapped.slice(2).replace(/-/g, '+').replace(/_/g, '/')
      const target = new TextDecoder().decode(Uint8Array.from(atob(base64.padEnd(Math.ceil(base64.length / 4) * 4, '=')), (c) => c.charCodeAt(0)))
      return /^https?:\/\//.test(target) ? target : null
    }
    return url.protocol === 'http:' || url.protocol === 'https:' ? url.href : null
  } catch {
    return null
  }
}

/** Parses a Bing results page: `li.b_algo` blocks (ads are other `li`s), title link in its h2, snippet in its first paragraph. */
export function parseBingResults(html: string, limit: number): SearchResult['results'] {
  const out: SearchResult['results'] = []
  const starts: number[] = []
  const openRe = /<li\b[^>]*\bclass="([^"]*)"[^>]*>/gi
  let match: RegExpExecArray | null
  while ((match = openRe.exec(html))) {
    if (match[1].split(/\s+/).includes('b_algo')) starts.push(match.index)
  }
  for (let i = 0; i < starts.length && out.length < limit; i++) {
    const block = html.slice(starts[i], i + 1 < starts.length ? starts[i + 1] : html.length)
    const link = /<h2\b[^>]*>\s*<a\b[^>]*\bhref="([^"]+)"[^>]*>([\s\S]*?)<\/a>/i.exec(block)
    if (!link) continue
    const url = decodeBingUrl(link[1])
    if (!url) continue
    const afterTitle = block.slice(link.index + link[0].length)
    const paragraph = /<p\b[^>]*>([\s\S]*?)<\/p>/i.exec(afterTitle)
    out.push({ title: stripTags(link[2]).slice(0, MAX_TITLE_CHARS), url, snippet: paragraph ? stripTags(paragraph[1]) : '' })
  }
  return out
}

// --- Registry -------------------------------------------------------------------------------

export const SEARCH_ENGINES: Record<string, SearchEngine> = {
  duckduckgo: { id: 'duckduckgo', url: (query) => `https://html.duckduckgo.com/html/?q=${encodeURIComponent(query)}`, parse: parseDuckDuckGoResults },
  bing: { id: 'bing', url: (query) => `https://www.bing.com/search?q=${encodeURIComponent(query)}`, parse: parseBingResults },
}

/** The engines to try, in order, from a comma-separated list (unknown names are an error, not ignored). */
export function searchEngines(list = browserPolicy.search.engines.join(',')): SearchEngine[] {
  const engines = list.split(',').map((name) => name.trim()).filter(Boolean).map((name) => {
    const engine = SEARCH_ENGINES[name]
    if (!engine) throw new Error(`Unknown search engine "${name}" (known: ${Object.keys(SEARCH_ENGINES).join(', ')}).`)
    return engine
  })
  if (!engines.length) throw new Error('Name at least one search engine.')
  return engines
}
