import type { AgentServices } from '~/server/agents/services'
import type { ImageSessionStore } from './session-store'
import type { createScratchJobs } from './session-jobs'

/** Image › Make's part of the Image plugin's backend context (`make`): the sessions store and the image job queue. */
export type MakeBackend = { images: ImageSessionStore; scratchJobs: ReturnType<typeof createScratchJobs> }

/** Make's backend for its agents' tools; any owner other than the Image plugin is refused. */
export function makeBackend(services: AgentServices): MakeBackend {
  if (services.plugins.owner !== 'image-edit') throw new Error('Make tools require the Image plugin execution context.')
  const { make } = services.plugins.own<{ make?: MakeBackend }>()
  if (!make) throw new Error('Image › Make is not available in this context.')
  return make
}
