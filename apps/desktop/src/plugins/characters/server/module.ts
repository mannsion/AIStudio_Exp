import type { PluginServerModule } from '~/server/plugins/backend'
import { CHARACTERS_PROFILE } from '../contracts/targets'
import { createCharactersBackend } from './agent/backend'
import { charactersAgent } from './agent/profile'
import { charactersToolset } from './agent/tools'
import { charactersDiskUse } from './disk-use'

/** Characters' server half: Bit's profile (one agent for the home page and every studio), subject adapter, conversation store and toolset; the work runs in server/runner.ts. */
export const charactersServer: PluginServerModule = {
  id: 'characters',
  profiles: { [CHARACTERS_PROFILE]: charactersAgent },
  toolsets: [charactersToolset],
  createBackend: (policies) => createCharactersBackend(policies),
  diskUse: charactersDiskUse,
}
