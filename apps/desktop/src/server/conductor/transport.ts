import bootstrap from '../../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }
import { conductorServiceConfig, type LocalServiceConfig } from '../services/local-service'

export class ConductorUnavailableError extends Error {
  constructor(message = 'Conductor is starting or unavailable.', readonly status = 503) { super(message); this.name = 'ConductorUnavailableError' }
}

/** Server-only transport shared by control and setup. Browser requests never receive its token. */
export function createConductorTransport(config: () => LocalServiceConfig = conductorServiceConfig, fetcher: typeof fetch = fetch) {
  /** `timeoutMs` replaces the bootstrap request bound for a call that is slow by nature (Docker removing many images). */
  return async <T>(path: `/${string}`, body?: unknown, timeoutMs = bootstrap.timings.requestTimeoutMs): Promise<T> => {
    const service = config()
    if (!service.token) throw new ConductorUnavailableError()
    let response: Response
    try {
      response = await fetcher(`${service.baseUrl}${path}`, {
        method: body === undefined ? 'GET' : 'POST',
        headers: { authorization: `Bearer ${service.token}`, ...(body === undefined ? {} : { 'content-type': 'application/json' }) },
        body: body === undefined ? undefined : JSON.stringify(body), redirect: 'error',
        signal: AbortSignal.timeout(timeoutMs),
      })
    } catch { throw new ConductorUnavailableError() }
    if (!response.ok) {
      const result = await response.json().catch(() => null) as { error?: { message?: string } | string } | null
      const message = typeof result?.error === 'string' ? result.error : result?.error?.message
      throw new ConductorUnavailableError(message || 'Conductor could not complete the request.', response.status)
    }
    return await response.json() as T
  }
}
