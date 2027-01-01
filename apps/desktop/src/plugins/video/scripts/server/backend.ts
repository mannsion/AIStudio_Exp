import type { AppPolicies } from '~/lib/policies/schema'
import type { SubjectAdapter } from '~/server/agents/subjects'
import { scriptsPage } from '../../contracts/paths'
import { SCRIPTS_SUBJECT } from '../contracts/targets'
import type { ScriptsBackend } from './context'
import { scriptsConversations } from './conversation-store'
import { scriptsService } from './instance'
import { scriptsJobs } from './jobs'
import { scriptsStore } from './store'

const defaultBackend = (): ScriptsBackend => ({ store: scriptsStore, jobs: scriptsJobs, service: scriptsService })

/**
 * Scripts' part of the Video plugin's backend: its store, jobs and the service the page and the agent share, and the agent's
 * subject, one script each. The store follows the workspace open at the time; an agent's turn captures its own through `capture`.
 */
export async function scriptsBackendPart(
  source: ScriptsBackend = defaultBackend(), policies?: AppPolicies, conversations: typeof scriptsConversations = scriptsConversations,
): Promise<{ context: ScriptsBackend; subjects: SubjectAdapter[] }> {
  const captured = policies ? source.store.capture() : source.store
  const jobs = source.jobs
  const conversation = policies ? await conversations.capture(policies) : conversations
  return {
    context: { store: captured, jobs, service: source.service },
    subjects: [{
      kind: SCRIPTS_SUBJECT, label: 'Scripts', store: conversation, href: scriptsPage,
      job: async () => null,
      // the AI queue's cancel names a run by its owner (an item of a script), Stop a script's agent by the script: either is the
      // user's cancel, so the item ends cancelled and a drive that was making it halts instead of making it again
      cancelWork: async (id) => {
        await jobs.cancelSession(id)
        await jobs.cancel(id)
        const [{ scriptsFinisher }, { scriptsStitcher }] = await Promise.all([import('./finish'), import('./stitch')])
        await scriptsFinisher.cancel(id).catch(() => undefined)
        await scriptsStitcher.cancel(id).catch(() => undefined)
      },
      listWork: () => jobs.list(),
    }],
  }
}
