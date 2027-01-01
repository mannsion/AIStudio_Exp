export type ServiceMode = 'local' | 'remote' | 'disabled'
export type ComputeDevice = { kind: 'nvidia'; id: string } | { kind: 'cpu' }
export type ServiceConnection = { mode: ServiceMode; computeBackend: string | null; url: string; device: ComputeDevice | null; configuration: Record<string, string> }
export type ServiceSettings = { connections: Record<string, ServiceConnection> }
export type SetupIssue = { id: string; label: string; message: string; href: string }
export type SetupEvidence = {
  required: boolean
  complete: boolean
  issues: SetupIssue[]
  fingerprint: string
  requiredServices: string[]
}
export type SetupRepositorySnapshot = {
  evidence: SetupEvidence
  /** Optimistic concurrency baseline for the versioned service document. */
  revision: string
  connections: Record<string, ServiceConnection>
  /** Server-to-server only. Never return these values from wizard APIs. */
  credentials: Record<string, string | null>
  runtime: { libraryService: string; requiredCredentials: ('hf' | 'civitai')[] }
  /** Private bootstrap sources, kept only in RAM by Conductor. */
  sourceCredentials: import('./weightroom.ts').WeightroomSourceCredentials
}
export type ConfigureServiceRequest = {
  service: string
  connection: ServiceConnection
  revision: string
  /** Omitted preserves the saved credential; null clears it. */
  credential?: string | null
}
export type SetupConfigurationIdentity = { revision: string; fingerprint: string }
export type SetupConfigurationRepository = {
  snapshot(): Promise<SetupRepositorySnapshot>
  configure(input: ConfigureServiceRequest): Promise<SetupRepositorySnapshot>
  configureWeightroom(input: import('./runtime-setup.ts').ConfigureWeightroomRequest): Promise<SetupRepositorySnapshot>
  configureServices(input: import('./runtime-setup.ts').ConfigureRuntimeServicesRequest): Promise<SetupRepositorySnapshot>
  complete(fingerprint: string): Promise<SetupRepositorySnapshot>
}
