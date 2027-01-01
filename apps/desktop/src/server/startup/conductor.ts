import type { ControlStatus, StartServicesRequest } from '../../../../../infrastructure/conductor/server/control/types'
import { conductorServiceConfig, type LocalServiceConfig } from '../services/local-service'
import { createConductorTransport } from '../conductor/transport'
export { ConductorUnavailableError } from '../conductor/transport'

export function createConductorControlClient(config: () => LocalServiceConfig = conductorServiceConfig, fetcher: typeof fetch = fetch) {
  const request = createConductorTransport(config, fetcher)
  return { status: () => request<ControlStatus>('/control/status'), start: (input: StartServicesRequest) => request<ControlStatus>('/control/start', input) }
}

export const conductorControl = createConductorControlClient()
