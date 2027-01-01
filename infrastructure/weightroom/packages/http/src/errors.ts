/** Strips the query string so secrets passed as `?token=…` never land in an error message. */
function urlWithoutQuery(url: string): string {
  try {
    const u = new URL(url)
    u.search = ''
    return u.toString()
  } catch {
    // not a parseable absolute URL (shouldn't happen for our callers) — strip after the first '?'
    const i = url.indexOf('?')
    return i === -1 ? url : url.slice(0, i)
  }
}

/**
 * The reason an error body gives in JSON (`message`, `error`, or `error.message`: Civitai's "Invalid cursor: …", the
 * Hub's "Invalid credentials"), on one line and short; empty when the body is not such JSON (an HTML error page says
 * nothing useful). Anything shaped like a credential parameter is blanked, in case an API echoes its request.
 */
export function bodyReason(body: string): string {
  let parsed: unknown
  try {
    parsed = JSON.parse(body)
  } catch {
    return ''
  }
  if (!parsed || typeof parsed !== 'object') return ''
  const text = (value: unknown): string =>
    typeof value === 'string' ? value : value && typeof value === 'object' && typeof (value as { message?: unknown }).message === 'string' ? (value as { message: string }).message : ''
  const record = parsed as { message?: unknown; error?: unknown }
  const reason = text(record.message) || text(record.error)
  return reason.replace(/\b(token|key|api_key|apikey|access_token)=[^&\s]+/gi, '$1=…').replace(/\s+/g, ' ').trim().slice(0, 300)
}

/**
 * Thrown for non-OK responses the caller didn't explicitly accept. Never carries header values
 * (auth, Set-Cookie, …) or the query string, only a short body snippet for diagnostics; the message
 * ends with the reason the body gives, when it gives one (`bodyReason`).
 */
export class HttpError extends Error {
  readonly status: number
  readonly url: string
  readonly bodySnippet: string
  /** How long the server asked us to wait before trying again (its `Retry-After`, capped), when it said. */
  retryAfterMs: number | null = null

  constructor(status: number, url: string, bodySnippet: string, message?: string) {
    const cleanUrl = urlWithoutQuery(url)
    const reason = bodyReason(bodySnippet)
    super(message ?? `HTTP ${status} for ${cleanUrl}${reason ? `: ${reason}` : ''}`)
    this.name = 'HttpError'
    this.status = status
    this.url = cleanUrl
    this.bodySnippet = bodySnippet
  }
}

/** Reads up to `max` bytes of a response body as text, for error messages only. Never throws. */
export async function snippet(response: Response, max = 500): Promise<string> {
  try {
    const text = await response.clone().text()
    return text.length > max ? text.slice(0, max) + '…' : text
  } catch {
    return ''
  }
}
