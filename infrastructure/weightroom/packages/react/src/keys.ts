import type { RemovalRequest } from '../../core/src/storage.ts'
import type { JobsQuery, ModelsQuery, SearchParams } from '../../server/src/contract.ts'

/**
 * Query-key factory for every cached call, so a host can invalidate precisely
 * (`queryClient.invalidateQueries({ queryKey: weightroomKeys.models() })`) or exactly
 * (`weightroomKeys.model(id)`), and so `useServerEvents` can patch the cache in place.
 */
export const weightroomKeys = {
  all: ['weightroom'] as const,

  health: () => [...weightroomKeys.all, 'health'] as const,
  /** scoped by the host's configuration (`all`: bypass it) */
  taxonomy: (options?: { all?: boolean }) => [...weightroomKeys.all, 'taxonomy', options ?? {}] as const,
  configuration: () => [...weightroomKeys.all, 'configuration'] as const,

  search: (query: SearchParams) => [...weightroomKeys.all, 'search', query] as const,
  sourceModel: (source: string, id: string) => [...weightroomKeys.all, 'sourceModel', source, id] as const,
  /** a resolve preview (for a file selection, when one is picked); refreshed with the library (its `installed` map follows what is installed) */
  resolve: (ref: string, files?: readonly string[]) => (files ? [...weightroomKeys.all, 'resolve', ref, files] as const : [...weightroomKeys.all, 'resolve', ref] as const),
  /** what a source can be searched by; scoped by the host's configuration (`all`: bypass it) */
  vocabulary: (source: string, options?: { all?: boolean }) => [...weightroomKeys.all, 'vocabulary', source, options ?? {}] as const,

  jobs: (filter?: JobsQuery) => [...weightroomKeys.all, 'jobs', filter ?? {}] as const,
  job: (id: string) => [...weightroomKeys.all, 'job', id] as const,

  models: (query?: ModelsQuery) => [...weightroomKeys.all, 'models', query ?? {}] as const,
  /** scoped by the host's configuration (`all`: bypass it) */
  model: (id: string, options?: { all?: boolean }) => [...weightroomKeys.all, 'model', id, options ?? {}] as const,
  /** under `models`, so every library change refreshes it with the lists */
  installed: () => [...weightroomKeys.all, 'models', 'installed'] as const,

  /** the AI providers and the model assistant's settings (`aiModels` lists one provider's models) */
  ai: () => [...weightroomKeys.all, 'ai'] as const,
  aiModels: (providerId: string) => [...weightroomKeys.all, 'ai', 'models', providerId] as const,

  /** the disk-use report (scoped by the host's configuration; `all`: bypass it) and removal plans, both under `storage` */
  storage: (options?: { all?: boolean }) => [...weightroomKeys.all, 'storage', 'report', options ?? {}] as const,
  storagePlan: (request: RemovalRequest) => [...weightroomKeys.all, 'storage', 'plan', request] as const,

  views: () => [...weightroomKeys.all, 'views'] as const,
  /** scoped by the host's configuration (`all`: bypass it) */
  targets: (options?: { all?: boolean }) => [...weightroomKeys.all, 'targets', options ?? {}] as const,
  targetPlan: (id: string) => [...weightroomKeys.all, 'targetPlan', id] as const,
}
