import { uuidv7 } from '~/lib/ids'
import type { ForgeDraft, ForgeDraftForm, ForgeSession, RackLora } from '../contracts/types'
import type { ModelStudioBackend } from './context'
import { renderInits } from './plan'

/**
 * Forge drafts made by code: the draft record and its virtual previews (the concept rendered with only the draft's
 * components on, from the LoRAs they come from). The Forge tab's `forgeSignatures` and the forge agent's mining
 * (server/agent/tasks.ts `mineBest`) share it, so a draft is created and previewed the same way from either.
 */

export const emptyForm = (name = ''): ForgeDraftForm => ({ name, description: '', triggers: [], tags: [], strength: 1, examples: [] })

/** The source LoRAs of a draft's previews: the same entries at full strength with nothing muted, blocked or switched off. */
export const previewSources = (loras: readonly RackLora[]): RackLora[] => loras.map((lora) => ({ ...lora, strength: 1, muted: false, blocks: null, components: null }))

export type NewDraft = {
  parts: ForgeDraft['parts']
  extra: ForgeDraft['extra']
  rank?: number | null
  form?: Partial<ForgeDraftForm>
}

/** Queues previews of the session's concept on the given seeds with only the draft's components on; returns the render ids. */
export async function queuePreviews(backend: Pick<ModelStudioBackend, 'store' | 'jobs'>, session: ForgeSession, draftId: string, sources: readonly RackLora[], seeds: readonly number[]): Promise<string[]> {
  if (!session.concept.prompt.trim() || !seeds.length) return []
  const inits = renderInits({ ...session, rack: [...sources] }, seeds, ['preview'], uuidv7)
    .map((init) => ({ ...init, recipe: { ...init.recipe, draft: draftId }, label: `Draft preview · seed ${init.recipe.seed}` }))
  const queued = await backend.jobs.enqueue(session.id, inits)
  const previews = queued.map((item) => item.renderId)
  await backend.store.updateSession(session.id, (current) => ({ ...current, drafts: current.drafts.map((item) => item.id === draftId ? { ...item, previews: [...item.previews, ...previews] } : item) }))
  return previews
}

/** A new draft taking the given signatures and components, and (when the session has a concept) previews of it on the given seeds. */
export async function createDraftWithPreviews(
  backend: Pick<ModelStudioBackend, 'store' | 'jobs'>, session: ForgeSession, input: NewDraft & { sources: readonly RackLora[]; seeds: readonly number[] },
): Promise<{ draft: string; previews: string[] }> {
  const now = Date.now()
  const draft: ForgeDraft = {
    id: uuidv7(), parts: input.parts, extra: input.extra, rank: input.rank ?? null, form: { ...emptyForm(), ...input.form }, previews: [], saved: null, createdAt: now, updatedAt: now,
  }
  await backend.store.updateSession(session.id, (current) => ({ ...current, drafts: [...current.drafts, draft] }))
  const previews = await queuePreviews(backend, session, draft.id, previewSources(input.sources), input.seeds)
  return { draft: draft.id, previews }
}

/** Replaces the components a draft takes (its parts stay) and its rank, e.g. when mining retries at a higher coverage. */
export async function retakeDraft(backend: ModelStudioBackend, sessionId: string, draftId: string, extra: ForgeDraft['extra'], rank: number | null = null): Promise<void> {
  await backend.store.updateSession(sessionId, (current) => ({ ...current, drafts: current.drafts.map((item) => item.id === draftId ? { ...item, extra, rank, updatedAt: Date.now() } : item) }))
}
