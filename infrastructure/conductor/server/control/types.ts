import type { SetupRepositorySnapshot, ServiceMode } from '../../contracts/setup.ts'

export type ServiceState = 'missing' | 'stopped' | 'starting' | 'healthy' | 'model-loading' | 'unhealthy' | 'unavailable' | 'disabled' | 'needs-configuration'

export type ControlService = {
  id: string
  label: string
  state: ServiceState
  detail: string
  model: string | null
  modelService: boolean
  mode: ServiceMode
  allowedModes: ServiceMode[]
  /** True only when a container for this service is running and matches the saved desired configuration (device and every model-file field); false for remote, disabled, missing or stale containers. */
  current: boolean
  /** False when the service's image was rebuilt or updated since its container started: a restart applies it. */
  imageCurrent: boolean
}

export type ControlOperation = {
  state: 'running' | 'failed'
  services: string[]
  error: string | null
}

/** Safe startup information only: no container IDs, environment, credentials, commands or logs. */
export type ControlStatus = {
  docker: { state: 'available' | 'unavailable'; message: string | null }
  services: ControlService[]
  operation: ControlOperation | null
  bootstrapServices: string[]
  pollMs: number
  network: { app: string; gateway: string; notice: string | null }
}

export type StartServicesRequest = { expected?: import('../../contracts/setup.ts').SetupConfigurationIdentity; services: string[]; configuration?: Record<string, Record<string, string>>; restart?: string[] }

export type ControlTransition = {
  readonly signal: AbortSignal
  reconcile(): Promise<void>
  stop(services: string[]): Promise<void>
  install(snapshot: SetupRepositorySnapshot): void
}

export type ControlPlane = {
  invalidate(): Promise<void>
  cancelStart(): Promise<void>
  status(): Promise<ControlStatus>
  start(request: StartServicesRequest): Promise<ControlStatus>
  stop(services: string[]): Promise<void>
  transition<T>(operation: (access: ControlTransition) => Promise<T>): Promise<T>
  idle(): Promise<void>
  /** True while a start, stop or configuration transition holds the reservation (or a lock cleanup runs). */
  busy(): boolean
}
