import { HttpError } from '../../http/mod.ts'

/**
 * Whether a failed assistant call is worth trying again. A timeout, a network error, a 408/425/429 or a 5xx is transient;
 * anything else (a 400 such as a prompt over the context window, a 401/403/404, an answer that never submitted a profile)
 * is permanent: retrying changes nothing, so it is recorded and left for an explicit re-learn.
 */
export function isTransientFailure(error: unknown): boolean {
  if (error instanceof HttpError) return error.status >= 500 || error.status === 408 || error.status === 425 || error.status === 429
  if (error instanceof DOMException) return error.name === 'TimeoutError' || error.name === 'AbortError'
  if (error instanceof TypeError) return true // fetch's network failure
  return false
}
