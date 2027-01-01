import type { AppPolicies } from '~/lib/policies/schema'
import type { PluginBackend } from '~/server/plugins/backend'
import { SOUND_HOME, soundSessionPage } from '../../contracts/paths'
import { SOUND_LIBRARY_SUBJECT, SOUND_SESSION_SUBJECT } from '../../contracts/targets'
import { soundLibraryConversationStore, soundSessionConversationStore } from '../conversation-store'
import { soundService } from '../service'

/** Sound backend: registers both Bit subjects (`sound-session` per Make session, `sound-library` on Home/Folders/Voices). */
export async function createSoundBackend(policies?: AppPolicies): Promise<PluginBackend> {
  const [sessionStore, libraryStore] = policies
    ? await Promise.all([soundSessionConversationStore.capture(policies), soundLibraryConversationStore.capture(policies)])
    : [soundSessionConversationStore, soundLibraryConversationStore]

  return {
    id: 'sound',
    context: {},
    capabilities: [],
    attachments: {},
    subjects: [
      {
        kind: SOUND_SESSION_SUBJECT,
        label: 'Sound › Make',
        store: sessionStore,
        href: (id) => soundSessionPage(id),
        job: async () => null,
        cancelWork: async (id) => { await soundService.cancel(id).catch(() => {}) },
        stopped: async (id) => { await soundService.cancel(id).catch(() => {}) },
        listWork: () => [],
      },
      {
        kind: SOUND_LIBRARY_SUBJECT,
        label: 'Sound',
        store: libraryStore,
        href: () => SOUND_HOME,
        job: async () => null,
        cancelWork: async () => { await soundService.stopAll().catch(() => {}) },
        listWork: () => [],
      },
    ],
  }
}
