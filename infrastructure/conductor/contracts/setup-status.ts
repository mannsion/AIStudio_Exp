import type { ConfigureRuntimeServicesRequest, ConfigureWeightroomRequest, RuntimeSetupStage, WeightroomSetupStatus } from './runtime-setup.ts'
import type { GpuInventory, GpuProbeProgress } from './gpu.ts'
import type { ConfigureServiceRequest, ServiceConnection, ServiceMode, SetupEvidence } from './setup.ts'
import type { ControlService } from '../server/control/types.ts'

export type SetupService = {
  id: string
  label: string
  allowedModes: ServiceMode[]
  connection: ServiceConnection
  hasCredential: boolean
  hardware: { allowed: ('nvidia' | 'cpu')[]; exclusive: boolean; computeBackends: import('./compute.ts').ComputeBackendDefinition[]; defaultBackend: string } | null
  readiness: ControlService | null
}

export type SetupInstallOperation = { state: 'running' | 'paused' | 'failed' | 'complete'; phase: 'checking' | 'services'; message: string; error: string | null; elapsedMs: number }

export type SetupStatus = SetupEvidence & {
  libraryServiceId: string
  stage: RuntimeSetupStage
  weightroom: WeightroomSetupStatus
  revision: string
  services: SetupService[]
  ready: boolean
  installOperation: SetupInstallOperation | null
}

export type CpuInventory = {
  model: string
  logical: number
  physical: number
  flags: { avx2: boolean; fma: boolean; avx512: boolean; vnni: boolean; bf16: boolean }
  capable: boolean
  reason: string | null
}

export type SetupGpuStatus = { inventory: GpuInventory | null; progress: GpuProbeProgress | null; cpu: CpuInventory | null }

export type SetupWorkflow = {
  invalidate(): void
  status(): Promise<SetupStatus>
  access(): Promise<{ complete: boolean; ready: boolean }>
  weightroomAccess(): Promise<{ routePath: string; token: string; home: string; identity: string }>
  configureWeightroom(input: ConfigureWeightroomRequest): Promise<SetupStatus>
  startWeightroom(): Promise<SetupStatus>
  configureServices(input: ConfigureRuntimeServicesRequest): Promise<SetupStatus>
  install(): Promise<SetupStatus>
  configure(input: ConfigureServiceRequest): Promise<SetupStatus>
  complete(fingerprint: string): Promise<SetupStatus>
  gpus(prepare?: boolean, refresh?: boolean): SetupGpuStatus
  /** GPU discovery as it stands, without starting one. */
  discovered(): SetupGpuStatus
  /** Changes whenever installation or model library progress changes (the `setup.state` revision). */
  progress(): string
  idle(): Promise<void>
}
