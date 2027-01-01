import { resolve4, resolve6 } from 'node:dns/promises'
import { browserPolicy } from './configuration.ts'
/**
 * URL policy: which pages and subresources the browser service is allowed to reach. Pure
 * functions only (no Playwright) so they are unit-testable without a browser or the network.
 *
 * Blocks anything but http/https; `localhost` and the `.localhost`/`.local`/`.internal`/`.lan`/
 * `.home.arpa` suffixes; and IP literals that are loopback, private (RFC1918), link-local,
 * CGNAT (100.64/10), 0.0.0.0/8, multicast/reserved, or their IPv6 equivalents (::1, ::,
 * fc00::/7, fe80::/10) including IPv4-mapped forms (::ffff:a.b.c.d). Hostnames are resolved
 * with DNS and blocked if any resolved address is blocked; a DNS failure is not itself a
 * block — navigation is left to fail naturally (`navigation_failed`).
 */

export type PolicyResult = { allowed: true } | { allowed: false; reason: string }
export type UrlPolicy = (rawUrl: string) => Promise<PolicyResult>
export type DnsResolver = (hostname: string) => Promise<string[]>

const BLOCKED_HOSTNAME_SUFFIXES = browserPolicy.network.blockedSuffixes

/** Protocol and basic shape only; does not touch the network. */
export function checkUrlSyntax(rawUrl: string): { ok: true; url: URL } | { ok: false; reason: string } {
  let url: URL
  try {
    url = new URL(rawUrl)
  } catch {
    return { ok: false, reason: `"${rawUrl}" is not a valid URL.` }
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    return { ok: false, reason: `The ${url.protocol.replace(/:$/, '')} scheme is not allowed.` }
  }
  return { ok: true, url }
}

export function isBlockedHostname(hostname: string): boolean {
  const host = hostname.toLowerCase().replace(/\.$/, '')
  if (browserPolicy.network.blockedHosts.includes(host)) return true
  return BLOCKED_HOSTNAME_SUFFIXES.some((suffix) => host.endsWith(suffix))
}

function isIpLiteral(hostname: string): boolean {
  return hostname.includes(':') || /^\d{1,3}(\.\d{1,3}){3}$/.test(hostname)
}

function isBlockedIPv4(ip: string): boolean {
  const parts = ip.split('.').map((part) => Number(part))
  if (parts.length !== 4 || parts.some((part) => !Number.isInteger(part) || part < 0 || part > 255)) {
    return true // not a well-formed dotted quad: block rather than risk a malformed-address bypass
  }
  const address = parts.reduce((value, part) => (value << 8n) | BigInt(part), 0n)
  return blockedIPv4.some((range) => matchesRange(address, range))
}

/** Expands an IPv6 literal (with optional `::` compression and a zone id) to 8 16-bit groups. */
function parseIPv6Groups(ip: string): number[] | null {
  const withoutZone = ip.split('%')[0]
  const sides = withoutZone.split('::')
  if (sides.length > 2) return null

  function expandDottedTail(side: string): string[] {
    const segments = side === '' ? [] : side.split(':')
    const last = segments[segments.length - 1]
    if (last && last.includes('.')) {
      const octets = last.split('.').map(Number)
      if (octets.length !== 4 || octets.some((o) => !Number.isInteger(o) || o < 0 || o > 255)) return []
      const high = ((octets[0] << 8) | octets[1]).toString(16)
      const low = ((octets[2] << 8) | octets[3]).toString(16)
      segments.splice(segments.length - 1, 1, high, low)
    }
    return segments
  }

  const headSegments = expandDottedTail(sides[0])
  const tailSegments = sides.length === 2 ? expandDottedTail(sides[1]) : []
  if ([...headSegments, ...tailSegments].some((segment) => !/^[0-9a-f]{1,4}$/i.test(segment))) return null
  const head = headSegments.map((segment) => parseInt(segment, 16))
  const tail = tailSegments.map((segment) => parseInt(segment, 16))
  if (head.some(Number.isNaN) || tail.some(Number.isNaN)) return null

  if (sides.length === 1) {
    return head.length === 8 ? head : null
  }
  const missing = 8 - head.length - tail.length
  if (missing <= 0) return null
  return [...head, ...new Array(missing).fill(0), ...tail]
}

function isBlockedIPv6(ip: string): boolean {
  const groups = parseIPv6Groups(ip)
  if (!groups) return true // malformed: block rather than risk a bypass

  // IPv4-mapped ::ffff:a.b.c.d
  if (groups.slice(0, 5).every((g) => g === 0) && groups[5] === 0xffff) {
    const ipv4 = `${(groups[6] >> 8) & 0xff}.${groups[6] & 0xff}.${(groups[7] >> 8) & 0xff}.${groups[7] & 0xff}`
    return isBlockedIPv4(ipv4)
  }
  const address = groups.reduce((value, part) => (value << 16n) | BigInt(part), 0n)
  return blockedIPv6.some((range) => matchesRange(address, range))
}

type AddressRange = { prefix: bigint; shift: bigint }
function matchesRange(address: bigint, range: AddressRange): boolean { return address >> range.shift === range.prefix }
function parseRange(source: string, bits: 32 | 128): AddressRange {
  const [address, prefix, extra] = source.split('/')
  const length = Number(prefix)
  if (extra !== undefined || !/^\d+$/.test(prefix ?? '') || !Number.isInteger(length) || length < 0 || length > bits) throw new Error('Invalid browser network range.')
  const groups = bits === 128 ? parseIPv6Groups(address) : address.split('.').map(Number)
  if (!groups || groups.length !== (bits === 128 ? 8 : 4) || groups.some((value) => !Number.isInteger(value) || value < 0 || value > (bits === 128 ? 65535 : 255))) throw new Error('Invalid browser network range.')
  const value = groups.reduce((value, part) => (value << BigInt(bits === 128 ? 16 : 8)) | BigInt(part), 0n)
  const shift = BigInt(bits - length)
  return { prefix: value >> shift, shift }
}
const blockedIPv4 = browserPolicy.network.blockedIPv4.map((source) => parseRange(source, 32))
const blockedIPv6 = browserPolicy.network.blockedIPv6.map((source) => parseRange(source, 128))

/** Dispatches on whether `address` (brackets already stripped) looks like IPv4 or IPv6. */
export function isBlockedAddress(address: string): boolean {
  const clean = address.replace(/^\[|\]$/g, '')
  return clean.includes(':') ? isBlockedIPv6(clean) : isBlockedIPv4(clean)
}

async function resolveWithDefaultDns(hostname: string): Promise<string[]> {
  const addresses: string[] = []
  await Promise.all([
    resolve4(hostname).then((ips) => addresses.push(...ips)).catch(() => {}),
    resolve6(hostname).then((ips) => addresses.push(...ips)).catch(() => {}),
  ])
  return addresses
}

export type CreateUrlPolicyOptions = {
  /** Defaults to Node DNS resolution (`resolve4`/`resolve6`). Tests inject a fake resolver to avoid real DNS lookups. */
  resolveDns?: DnsResolver
  /** How long a hostname's resolved addresses are trusted before re-resolving. */
  cacheMs?: number
  /** Bypasses every other check for a given hostname — tests use it to allow a 127.0.0.1 fixture. */
  allowHost?: (hostname: string) => boolean
}

/**
 * Builds an async URL policy. Production uses `strictUrlPolicy` (no overrides); tests pass
 * `allowHost` to let a local fixture server through while keeping every other rule in force.
 */
export function createUrlPolicy(options: CreateUrlPolicyOptions = {}): UrlPolicy {
  const resolveDns = options.resolveDns ?? resolveWithDefaultDns
  const cacheMs = options.cacheMs ?? browserPolicy.network.dnsCacheMs
  const cache = new Map<string, { expiresAt: number; addresses: string[] }>()

  return async function checkUrl(rawUrl: string): Promise<PolicyResult> {
    const syntax = checkUrlSyntax(rawUrl)
    if (!syntax.ok) return { allowed: false, reason: syntax.reason }
    const hostname = syntax.url.hostname.replace(/^\[|\]$/g, '')

    if (options.allowHost?.(hostname)) return { allowed: true }

    if (isIpLiteral(hostname)) {
      if (isBlockedAddress(hostname)) return { allowed: false, reason: `${hostname} is a blocked address.` }
      return { allowed: true }
    }

    if (isBlockedHostname(hostname)) return { allowed: false, reason: `${hostname} is a blocked host.` }

    const now = Date.now()
    const cached = cache.get(hostname)
    let addresses: string[]
    if (cached && cached.expiresAt > now) {
      addresses = cached.addresses
    } else {
      try {
        addresses = await resolveDns(hostname)
      } catch {
        return { allowed: true } // let navigation fail naturally (DNS error, not a policy block)
      }
      cache.set(hostname, { expiresAt: now + cacheMs, addresses })
    }
    if (addresses.length === 0) return { allowed: true } // same: no records, let navigation fail naturally
    if (addresses.some((address) => isBlockedAddress(address))) {
      return { allowed: false, reason: `${hostname} resolves to a blocked address.` }
    }
    return { allowed: true }
  }
}

/** The production policy: every rule above, no allowlist. */
export const strictUrlPolicy: UrlPolicy = createUrlPolicy()
