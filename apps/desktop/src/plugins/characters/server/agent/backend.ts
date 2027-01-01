import type { AppPolicies } from '~/lib/policies/schema'
import type { PluginBackend } from '~/server/plugins/backend'
import { CHARACTERS_HOME } from '../../client/paths'
import { LIBRARY_SUBJECT } from '../../contracts/targets'
import { libraryConversationStore } from './conversation-store'

/**
 * Characters' backend: Bit's one subject is the workspace's Characters library, his conversation `characters/bit/<workspace id>/conversation.json`,
 * the same on the home page and in every studio. The characters' runs are the runner's, shown in the studio with their own Stop; stopping
 * Bit's turn leaves them running (his `stop` tool, or a studio's Stop, ends them).
 */
export async function createCharactersBackend(policies?: AppPolicies): Promise<PluginBackend> {
  const store = policies ? await libraryConversationStore.capture(policies) : libraryConversationStore
  return {
    id: 'characters', context: {}, capabilities: [], attachments: {},
    subjects: [{
      kind: LIBRARY_SUBJECT, label: 'Characters', store, href: () => CHARACTERS_HOME,
      job: async () => null,
      cancelWork: async () => {},
      listWork: () => [],
    }],
  }
}
