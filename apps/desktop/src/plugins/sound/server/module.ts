import type { PluginServerModule } from '~/server/plugins/backend'
import { SOUND_LIBRARY_PROFILE, SOUND_MAKE_PROFILE } from '../contracts/targets'
import { createSoundBackend } from './agent/backend'
import { soundLibraryAgent, soundMakeAgent } from './agent/profile'
import { soundLibraryToolset, soundMakeToolset } from './agent/tools'
import { soundDiskUse } from './disk-use'

/** Sound plugin server module: registers Bit profiles, toolsets, subject adapters, and Disk Use tracking. */
export const soundServer: PluginServerModule = {
  id: 'sound',
  profiles: {
    [SOUND_MAKE_PROFILE]: soundMakeAgent,
    [SOUND_LIBRARY_PROFILE]: soundLibraryAgent,
  },
  toolsets: [soundMakeToolset, soundLibraryToolset],
  createBackend: (policies) => createSoundBackend(policies),
  diskUse: soundDiskUse,
}
