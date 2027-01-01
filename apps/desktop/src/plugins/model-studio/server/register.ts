import * as v from 'valibot'
import type { AppPolicies } from '~/lib/policies/schema'
import { readPolicies } from '~/server/policies/store'
import { waitForJob, weightroom, type RegisterRequest, type WeightroomClient } from '~/server/weightroom/client'
import { createForgeValidation } from '../contracts/validation'
import type { ForgeComposeSpec, ForgeDraft, ForgeSave, ForgeSession } from '../contracts/types'
import { composeSpec, estimateRank } from '../domain/forge'
import type { ForgeJobs, ForgeStore } from './context'
import { forgeJobs } from './forge-jobs'
import { forgeStore } from './session-store'

/**
 * Save LoRA: the one way a forged LoRA leaves a session. The draft's components are baked by the compose workflow into
 * Weightroom's inbox (`inbox/forge/`), then Weightroom registers the file as a record of its own with the lineage of its
 * sources (found in the library by hash; a source without a record is kept by hash alone) and its recipe. Only the user
 * saves: the agent can fill the form, never submit it. Example pictures are not sent: ComfyUI is the only writer of the
 * inbox and the compose workflow writes the weights alone, so a saved LoRA has no previews of its own yet.
 */

/** The family and base model of every LoRA forged here (Qwen-Image 2.1 is the one engine). */
const FORGE_FAMILY = 'qwen-image-2.1'
const FORGE_BASE_MODEL = 'Qwen-Image 2.1'

export type RegisterDeps = {
  store: ForgeStore
  jobs: Pick<ForgeJobs, 'compose'>
  weightroom: () => WeightroomClient
  policies: () => Promise<AppPolicies>
}

export const defaultRegisterDeps: RegisterDeps = { store: forgeStore, jobs: forgeJobs, weightroom, policies: readPolicies }

/** A source LoRA as the library knows it. */
type LibrarySource = { sha256: string; record: string; ref: string; name: string; version?: string; loader: string | null }

/**
 * Finds the library records of LoRAs by file hash. A summary carries no hash, so a record's files are read: first the
 * LoRAs whose ComfyUI loader name is a known hint, then the rest (at most `models.listLimit` of them), each record once.
 */
export async function findSources(client: Pick<WeightroomClient, 'models' | 'model'>, wanted: readonly { sha256: string; hint?: string }[], limit: number): Promise<Map<string, LibrarySource>> {
  const found = new Map<string, LibrarySource>()
  if (!wanted.length) return found
  const page = await client.models({ kind: 'lora', sort: 'newest', limit })
  const loaderOf = (item: (typeof page.items)[number]) => item.links.find((link) => link.view === 'comfyui')?.name ?? null
  const read = async (item: (typeof page.items)[number]) => {
    const view = await client.model(item.id).catch(() => null)
    if (!view) return
    for (const file of view.record.files) {
      if (file.sha256 && wanted.some((source) => source.sha256 === file.sha256) && !found.has(file.sha256)) {
        found.set(file.sha256, { sha256: file.sha256, record: item.id, ref: item.sourceRef, name: view.record.name, ...view.record.version ? { version: view.record.version } : {}, loader: loaderOf(item) })
      }
    }
  }
  const hinted = new Set(wanted.flatMap((source) => source.hint ? [source.hint] : []))
  const first = page.items.filter((item) => hinted.has(loaderOf(item) ?? ''))
  for (const item of first) await read(item)
  for (const item of page.items) {
    if (wanted.every((source) => found.has(source.sha256))) break
    if (!first.includes(item)) await read(item)
  }
  return found
}

/** The names of the loaders a session's racks gave its LoRAs (by hash), the best hint for finding their records. */
const loaderHints = (session: ForgeSession) => new Map(session.rack.filter((lora) => lora.sha256).map((lora) => [lora.sha256, lora.lora] as const))

/** What Weightroom keeps of where the weights came from, per source LoRA: the components taken, module by module. */
function componentsOf(spec: ForgeComposeSpec, index: number): Record<string, number[]> {
  const taken: Record<string, number[]> = {}
  for (const item of spec.components) if (item.source === index) (taken[item.module] ??= []).push(item.k)
  for (const list of Object.values(taken)) list.sort((a, b) => a - b)
  return taken
}

/** The mean scale taken from one source, the strength its lineage shows. */
function meanScale(spec: ForgeComposeSpec, index: number): number {
  const scales = spec.components.filter((item) => item.source === index).map((item) => item.scale)
  return scales.length ? Math.round(scales.reduce((sum, scale) => sum + scale, 0) / scales.length * 1000) / 1000 : 0
}

const draftOf = (session: ForgeSession, draftId: string): ForgeDraft => {
  const draft = session.drafts.find((candidate) => candidate.id === draftId)
  if (!draft) throw new Error('This draft no longer exists.')
  return draft
}

/** Bakes the draft, registers it with Weightroom and stamps the draft as saved; returns the new record's id. */
export async function saveForgeLora(input: ForgeSave, deps: RegisterDeps = defaultRegisterDeps, signal?: AbortSignal): Promise<{ record: string; file: string }> {
  const policies = await deps.policies()
  const store = await deps.store.capture(policies)
  const validation = createForgeValidation(policies)
  const form = v.parse(validation.draftFormSchema, input.form)
  if (!form.name.trim()) throw new Error('Name the LoRA first.')
  if (!(form.strength > 0)) throw new Error('The strength to use it at has to be above 0.')
  const session = await store.session(input.session)
  if (!session) throw new Error('This session no longer exists.')
  const draft = draftOf(session, input.draft)
  if (draft.saved) throw new Error('This draft is already saved. Change it (another part or scale) to save a different LoRA.')

  const hints = loaderHints(session)
  const first = composeSpec(draft, session.signatures, [])
  if (!first.components.length) throw new Error('The draft holds no components. Add a signature or components first.')
  const wanted = first.sources.map((source) => ({ sha256: source.sha256, hint: hints.get(source.sha256) }))
  const client = deps.weightroom()
  const library = await findSources(client, wanted, policies.models.listLimit)
  // sources are named by the loader ComfyUI knows them by (the rack's, else the library's view)
  const names = first.sources.map((source) => ({ sha256: source.sha256, name: hints.get(source.sha256) ?? library.get(source.sha256)?.loader ?? source.name }))
  const missing = first.sources.filter((source) => !hints.has(source.sha256) && !library.get(source.sha256)?.loader)
  if (missing.length) throw new Error(`A source LoRA has no loader name in ComfyUI (${missing.map((source) => source.sha256.slice(0, 12)).join(', ')}): put it on the rack from the shelf first.`)
  const spec = composeSpec({ ...draft, form }, session.signatures, names)
  const { rank, exact } = estimateRank(spec)
  if (rank > policies.studio.forge.rankMax) throw new Error(`This LoRA would have rank ${rank}; at most ${policies.studio.forge.rankMax} is allowed. Set a lower rank for the draft.`)
  // a name that does not repeat: the inbox keeps every file until it is registered
  spec.filename = `${spec.filename}-${Date.now().toString(36)}`

  await store.updateSession(session.id, (current) => ({ ...current, drafts: current.drafts.map((item) => item.id === draft.id ? { ...item, form, updatedAt: Date.now() } : item) }))
  const composed = await deps.jobs.compose(session.id, spec)
  const file = `${composed.subfolder ? `${composed.subfolder}/` : ''}${composed.filename}`

  const body: RegisterRequest = {
    file, kind: 'lora', name: form.name.trim(), description: form.description.trim() || undefined,
    family: FORGE_FAMILY, baseModel: FORGE_BASE_MODEL, triggerWords: form.triggers, tags: form.tags,
    parents: spec.sources.map((source, index) => {
      const known = library.get(source.sha256)
      return {
        sha256: source.sha256, ...known ? { record: known.record, ref: known.ref, ...known.version ? { version: known.version } : {} } : {},
        name: known?.name ?? source.name, strength: meanScale(spec, index), components: componentsOf(spec, index),
      }
    }),
    recipe: {
      rank: draft.rank ?? 'exact', rankMade: rank, rankExact: exact, components: spec.components.length, strength: form.strength,
      parts: draft.parts.map((part) => ({ signature: session.signatures.find((signature) => signature.id === part.signature)?.name ?? part.signature, scale: part.scale })),
      extra: draft.extra.length,
    },
  }
  const { job } = await client.registerLocal(body)
  const done = await waitForJob(client, job.id, { signal })
  const record = done.modelIds[0]
  if (!record) throw new Error('Weightroom registered the LoRA but named no record.')
  await store.updateSession(session.id, (current) => ({ ...current, drafts: current.drafts.map((item) => item.id === draft.id ? { ...item, saved: { record, at: Date.now() }, updatedAt: Date.now() } : item) }))
  // the engine's LoRA lists read the library again: the new LoRA is on every shelf
  const { refreshImageModelCatalogs } = await import('~/server/image-inference/catalog')
  refreshImageModelCatalogs()
  return { record, file }
}
