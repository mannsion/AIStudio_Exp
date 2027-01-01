import { readFileSync } from 'node:fs'

export type BrowserPolicy = {
  version: 1
  pool: { maxSessions: number; sessionIdleMs: number; browserIdleMs: number; sessionWaitMs: number; hostGapMs: number; hostCacheEntries: number; blockedResources: string[]; viewport: { width: number; height: number }; locale: string }
  page: { maxChars: number; titleChars: number; readDefaultChars: number; readMaxChars: number; findDefaultResults: number; findMaxResults: number; searchDefaultResults: number; searchMaxResults: number; navigationMs: number; networkIdleMs: number; actionMs: number; errorChars: number; findContextChars: number; botCheckContentChars: number; botCheckTitleChars: number }
  request: { bodyBytes: number; sessionIdChars: number; queryChars: number; urlChars: number; findChars: number; typeChars: number }
  search: { engines: string[] }
  network: { dnsCacheMs: number; blockedHosts: string[]; blockedSuffixes: string[]; blockedIPv4: string[]; blockedIPv6: string[] }
}

function object(value: unknown, keys: string[], path: string): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error(`${path} must be an object.`)
  if (Object.keys(value).sort().join() !== [...keys].sort().join()) throw new Error(`${path} has missing or unknown fields.`)
  return value as Record<string, unknown>
}
function positive(value: unknown, path: string) {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value <= 0) throw new Error(`${path} must be a positive integer.`)
}
function strings(value: unknown, path: string) {
  if (!Array.isArray(value) || value.some((item) => typeof item !== 'string' || !item.trim()) || new Set(value).size !== value.length) throw new Error(`${path} must contain distinct strings.`)
}

export function parseBrowserPolicy(value: unknown): BrowserPolicy {
  const input = object(value, ['version', 'pool', 'page', 'request', 'search', 'network'], 'Browser policy')
  if (input.version !== 1) throw new Error('Unsupported browser policy version.')
  const pool = object(input.pool, ['maxSessions', 'sessionIdleMs', 'browserIdleMs', 'sessionWaitMs', 'hostGapMs', 'hostCacheEntries', 'blockedResources', 'viewport', 'locale'], 'pool')
  for (const [key, value] of Object.entries(pool)) if (!['blockedResources', 'viewport', 'locale'].includes(key)) positive(value, `pool.${key}`)
  strings(pool.blockedResources, 'pool.blockedResources')
  if (typeof pool.locale !== 'string' || !pool.locale.trim()) throw new Error('pool.locale must contain text.')
  const viewport = object(pool.viewport, ['width', 'height'], 'pool.viewport')
  for (const [key, value] of Object.entries(viewport)) positive(value, `pool.viewport.${key}`)
  const page = object(input.page, ['maxChars', 'titleChars', 'readDefaultChars', 'readMaxChars', 'findDefaultResults', 'findMaxResults', 'searchDefaultResults', 'searchMaxResults', 'navigationMs', 'networkIdleMs', 'actionMs', 'errorChars', 'findContextChars', 'botCheckContentChars', 'botCheckTitleChars'], 'page')
  const request = object(input.request, ['bodyBytes', 'sessionIdChars', 'queryChars', 'urlChars', 'findChars', 'typeChars'], 'request')
  for (const [key, value] of Object.entries({ ...page, ...request })) positive(value, key)
  for (const [minimum, maximum] of [['readDefaultChars', 'readMaxChars'], ['findDefaultResults', 'findMaxResults'], ['searchDefaultResults', 'searchMaxResults']]) if ((page[minimum] as number) > (page[maximum] as number)) throw new Error(`page.${minimum} exceeds ${maximum}.`)
  strings(object(input.search, ['engines'], 'search').engines, 'search.engines')
  const network = object(input.network, ['dnsCacheMs', 'blockedHosts', 'blockedSuffixes', 'blockedIPv4', 'blockedIPv6'], 'network')
  positive(network.dnsCacheMs, 'network.dnsCacheMs')
  for (const [key, value] of Object.entries(network)) if (key !== 'dnsCacheMs') strings(value, `network.${key}`)
  return input as unknown as BrowserPolicy
}

export const browserPolicy = parseBrowserPolicy(JSON.parse(readFileSync(
  process.env.BROWSER_POLICY ?? new URL('../../configuration/services/browser/policy.json', import.meta.url),
  'utf8',
)))
