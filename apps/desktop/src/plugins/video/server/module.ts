import type { AppPolicies } from '~/lib/policies/schema'
import type { PluginBackend, PluginServerModule } from '~/server/plugins/backend'
import { scratchBackend } from '../scratch/server/backend'
import { videoScratchAgent } from '../scratch/server/agent/profile'
import { videoToolsets } from '../scratch/server/agent/toolsets'
import { scriptsAgent } from '../scripts/server/agent/profile'
import { scriptsToolsets } from '../scripts/server/agent/toolsets'
import { scriptsBackendPart } from '../scripts/server/backend'
import { serverCapability } from '~/server/plugins/backend'
import { videoH3TestServerCapability } from '~/lib/plugins/capabilities/video-h3test'
import { createVideoH3TestServer } from './h3test-capability'
import { registerPictureAdapter } from '~/server/pictures'
import { scratchMediaAdapter } from '../scratch/server/pictures'
import type { VideoPluginContext } from './context'

// Scratch's bin pictures are pictures of the app (a hot reload replaces them)
registerPictureAdapter(scratchMediaAdapter)

type Parts = {
  scratch?: Awaited<ReturnType<typeof scratchBackend>>
  scripts?: Awaited<ReturnType<typeof scriptsBackendPart>>
}

/** The Video plugin's backend: Scratch's sessions and Scripts' sessions side by side in one context (`./context.ts`). */
export async function createVideoBackend(policies?: AppPolicies, parts: Parts = {}): Promise<PluginBackend> {
  // H3Test's Auto runs are driven on the server from the moment the plugin is up (a restart resumes them)
  if (!parts.scratch) void import('../scratch/server/h3run')
  const [scratch, scripts] = await Promise.all([
    parts.scratch ?? scratchBackend(undefined, policies), parts.scripts ?? scriptsBackendPart(undefined, policies),
  ])
  return {
    id: 'video', context: { scratch: scratch.context, scripts: scripts.context } satisfies VideoPluginContext,
    subjects: [...scratch.subjects, ...scripts.subjects], capabilities: [serverCapability(videoH3TestServerCapability, createVideoH3TestServer(scratch.context.service))], attachments: {},
  }
}

export const videoServer: PluginServerModule = {
  id: 'video',
  profiles: { 'video-scratch': videoScratchAgent, 'video-scripts': scriptsAgent },
  toolsets: [...videoToolsets, ...scriptsToolsets],
  createBackend: (policies) => createVideoBackend(policies),
}
