import type { AgentServices } from '~/server/agents/services'
import { videoContext } from '../../server/context'
import type { ScriptsJobs } from './jobs'
import type { ScriptsService } from './service'
import type { ScriptsStore } from './store'

/** Video › Scripts' backend: the agent's tools reach everything through the service. */
export type ScriptsBackend = { store: ScriptsStore; jobs: ScriptsJobs; service: ScriptsService }

/** Scripts' part of the executing Video plugin's context (`../../server/context.ts`). */
export function scriptsBackend(services: AgentServices): ScriptsBackend {
  return videoContext(services).scripts
}
