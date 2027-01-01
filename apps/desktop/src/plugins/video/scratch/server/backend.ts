import type { AppPolicies } from '~/lib/policies/schema'
import type { SubjectAdapter } from '~/server/agents/subjects'
import { scratchPage } from '../../contracts/paths'
import { videoConversationStore } from './conversation-store'
import type { VideoBackend, VideoConversationStore } from './context'
import { scratchService } from './instance'
import { scratchJobs } from './jobs'
import { scratchStore } from './store'

const defaultBackend = (): VideoBackend => ({ store: scratchStore, jobs: scratchJobs, service: scratchService })

/** Scratch's half of the Video plugin's backend: its sessions (store, jobs and the service the page and Bit share) and Bit's subject, one session each. */
export async function scratchBackend(source: VideoBackend = defaultBackend(), policies?: AppPolicies, conversations: VideoConversationStore = videoConversationStore): Promise<{ context: VideoBackend; subjects: SubjectAdapter[] }> {
  // the store follows the workspace open at the time; the agent's turns capture theirs through `capture`
  const captured = policies ? source.store.capture(policies) : source.store
  const jobs = source.jobs
  const conversation = policies ? await conversations.capture(policies) : conversations
  return {
    // the service works on the open workspace; a turn runs inside its own workspace's request context
    context: { store: captured, jobs, service: source.service },
    subjects: [{
      kind: 'video-session', label: 'Scratch', store: conversation, href: scratchPage,
      job: async () => null, cancelWork: async (id) => { await jobs.cancelSession(id) },
      // Stop in Bit's chat ends H3Test's loop and its renders with his turn
      stopped: async (id) => {
        const { setRunOn, runOf } = await import('./h3run')
        if ((await runOf(id).catch(() => null))?.on) await setRunOn(id, false)
        await jobs.cancelSession(id)
      },
      listWork: () => jobs.list(),
    }],
  }
}
