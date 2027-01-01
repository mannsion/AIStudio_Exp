import type { ServiceConnection } from './setup.ts'

/** Runtime setup covers the infrastructure only: the model library, then the local services and their compute devices.
 * LLMs are AI providers (Settings › AI Providers), chosen per agent; nothing in runtime setup depends on one. */
export type RuntimeSetupStage = 'weightroom' | 'services' | 'verify' | 'ready'

export type WeightroomSetupStatus = {
  /** User-selected native/daemon path, or null until explicitly accepted. */
  home: string | null
  /** Exact existing host resolver result; never inferred from the container's HOME. */
  defaultHome: string
  defaultSource: 'configured' | 'cache'
  ready: boolean
  credentials: { hf: boolean; civitai: boolean }
  requiredCredentials: ('hf' | 'civitai')[]
  error: string | null
  operation: { phase: 'validating' | 'preparing' | 'stopping' | 'starting' | 'launching' | 'checking'; message: string; elapsedMs: number } | null
  models: number | null
}

export type ConfigureWeightroomRequest = {
  revision: string
  home: string
  /** Omission preserves a saved token; null removes it. Values never appear in status responses. */
  credentials?: { hf?: string | null; civitai?: string | null }
}

export type ConfigureRuntimeServicesRequest = {
  revision: string
  /** Exact desired connections for the required compute services. */
  connections: Record<string, ServiceConnection>
  /** Changed remote service keys only; omission preserves saved credentials. */
  credentials?: Record<string, string | null>
}

/** Model requirements are caller-owned: plugins supply their manifest groups. */
export type ModelsRequirementSet = { groups: ('image' | 'mesh' | 'video')[] }
