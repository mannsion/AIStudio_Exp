import type { AgentServices } from '~/server/agents/services'
import type { ScriptsBackend } from '../scripts/server/context'
import type { VideoBackend } from '../scratch/server/context'

/** What the Video plugin's agents and tools execute with: Scratch's sessions and Scripts' sessions (store, jobs, service). */
export type VideoPluginContext = { scratch: VideoBackend; scripts: ScriptsBackend }

/** The executing Video plugin's context; any other owner is refused. */
export function videoContext(services: AgentServices): VideoPluginContext {
  if (services.plugins.owner !== 'video') throw new Error('Video tools require the Video execution context.')
  return services.plugins.own<VideoPluginContext>()
}
