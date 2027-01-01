import type { ConfigureRuntimeServicesRequest, ConfigureWeightroomRequest } from '../../../../../infrastructure/conductor/contracts/runtime-setup'
import type { ConfigureServiceRequest } from '../../../../../infrastructure/conductor/contracts/setup'
import type { SetupGpuStatus, SetupStatus } from '../../../../../infrastructure/conductor/contracts/setup-status'
import { createConductorTransport } from '../conductor/transport'

export function createConductorSetupClient(request = createConductorTransport()) {
  return {
    status: () => request<SetupStatus>('/setup/status'),
    access: () => request<{ complete: boolean; ready: boolean }>('/setup/access'),
    configureWeightroom: (input: ConfigureWeightroomRequest) => request<SetupStatus>('/setup/weightroom/configure', input),
    startWeightroom: () => request<SetupStatus>('/setup/weightroom/start', {}),
    configureServices: (input: ConfigureRuntimeServicesRequest) => request<SetupStatus>('/setup/services', input),
    install: () => request<SetupStatus>('/setup/install', {}),
    configure: (input: ConfigureServiceRequest) => request<SetupStatus>('/setup/configure', input),
    complete: (fingerprint: string) => request<SetupStatus>('/setup/complete', { fingerprint }),
    gpus: (input?: { prepare?: boolean; refresh?: boolean }) => request<SetupGpuStatus>('/setup/gpus', input),
  }
}
export const conductorSetup = createConductorSetupClient()
