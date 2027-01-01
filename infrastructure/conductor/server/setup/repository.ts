import type { ConfigureServiceRequest, SetupConfigurationRepository, SetupRepositorySnapshot } from '../../contracts/setup.ts'

export class ConfigurationUnavailableError extends Error {
  constructor(readonly status: number, message: string) { super(message); this.name = 'ConfigurationUnavailableError' }
}

/** Repository location and token are bootstrap dependencies, never supplied by a wizard request. */
export function createAppSetupRepository(options: { url: string; token: string; timeoutMs: number; fetch?: typeof fetch }): SetupConfigurationRepository {
  const fetcher = options.fetch ?? fetch
  async function request<T>(body?: unknown): Promise<T> {
    let response: Response
    try {
      response = await fetcher(options.url, { method: body ? 'POST' : 'GET', headers: { authorization: `Bearer ${options.token}`, ...(body ? { 'content-type': 'application/json' } : {}) }, body: body ? JSON.stringify(body) : undefined, redirect: 'error', signal: AbortSignal.timeout(options.timeoutMs) })
    } catch { throw new ConfigurationUnavailableError(503, 'The application configuration service is not ready.') }
    if (!response.ok) {
      if (response.status === 423) throw new ConfigurationUnavailableError(423, 'AIStudio is not ready to be configured yet. Retry once it has started.')
      const value = await response.json().catch(() => null) as { error?: string } | null
      throw new ConfigurationUnavailableError(response.status, value?.error || 'The application configuration service is unavailable.')
    }
    return await response.json() as T
  }
  return {
    snapshot: () => request<SetupRepositorySnapshot>(),
    configure: (input: ConfigureServiceRequest) => request<SetupRepositorySnapshot>({ action: 'configure', request: input }),
    configureWeightroom: (input) => request<SetupRepositorySnapshot>({ action: 'weightroom', request: input }),
    configureServices: (input) => request<SetupRepositorySnapshot>({ action: 'services', request: input }),
    complete: (fingerprint: string) => request<SetupRepositorySnapshot>({ action: 'complete', fingerprint }),
  }
}
