import type { AppPolicies } from '~/lib/policies/schema'
import { readPolicies } from '~/server/policies/store'
import { waitForJob, weightroom, type MergeParentBody, type MergeRegisterRequest, type WeightroomClient } from '~/server/weightroom/client'
import type { ComponentRecipe, MergeCandidate, MergeExperiment, MergeRecipe, MergeSaveForm, MergeSource } from '../../contracts/merge'
import { isSourceRef, layoutSource, reachableNodes, topoOrder, type MergeGraph } from '../../domain/merge/graph'
import { recipeSummary, validateRecipe } from '../../domain/merge/recipe'
import type { MergeJobs, MergeStore } from '../context'
import { anchorSource, compileCandidate, mergeJobs } from './jobs'
import { FAST_COPY_RECIPE, previewLayers } from './sources'
import { mergeStore } from './store'

/**
 * Save (the one way a merged candidate leaves an experiment): the save workflow re-merges the recipe at full precision and
 * writes the chosen parts into Weightroom's inbox (`inbox/merge/`), then Weightroom registers each file as a record of its
 * own with `via: 'merge'`: parents by hash and role, the recipe, the form's fields and the example pictures (the
 * candidate's test renders). It inherits the parents' trigger words, sampling and cards. Only the user saves: the agent can
 * fill the form, never submit it.
 */

export type MergeRegisterDeps = {
  store: MergeStore
  jobs: Pick<MergeJobs, 'save'>
  weightroom: () => WeightroomClient
  policies: () => Promise<AppPolicies>
}

export const defaultMergeRegisterDeps: MergeRegisterDeps = { store: mergeStore, jobs: mergeJobs, weightroom, policies: readPolicies }

type Part = 'model' | 'text_encoder' | 'vae' | 'lora'
const SUFFIX: Record<Part, string> = { model: '', text_encoder: ' · text encoder', vae: ' · VAE', lora: ' · LoRA' }

const slug = (text: string) => text.trim().toLowerCase().replace(/[^a-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 60) || 'merge'

function parentOf(source: MergeSource, role: MergeParentBody['role'], weight: number | undefined, detail: Record<string, unknown>): MergeParentBody {
  if (!source.sha256) throw new Error(`Weightroom has no hash for "${source.name}" yet: verify the model in the library, then save again.`)
  return {
    sha256: source.sha256, record: source.record, name: source.name, ...source.version ? { version: source.version } : {}, role, kind: source.kind,
    ...source.family ? { family: source.family } : {}, ...weight === undefined ? {} : { weight }, detail: JSON.stringify(detail),
  }
}

/**
 * A graph's sources as parents: the source that lays out the result first (the base), then every other source its output needs,
 * once each, with the weight of its first use as an input and every operation that reads it. A graph with no operation is one
 * source kept. Operations the output does not need lend no parent.
 */
function graphParents(graph: MergeGraph, sources: readonly MergeSource[], baseRole: MergeParentBody['role'], inputRole: MergeParentBody['role']): MergeParentBody[] {
  const byId = new Map(graph.nodes.map((node) => [node.id, node]))
  const needed = reachableNodes(graph)
  type Use = { node: string; method: string; as: 'base' | 'input'; weight?: number }
  const uses = new Map<string, Use[]>()
  const note = (ref: string, use: Use) => { if (!byId.has(ref) && isSourceRef(ref)) uses.set(ref, [...uses.get(ref) ?? [], use]) }
  for (const id of topoOrder(graph, true)) {
    const node = byId.get(id)
    if (!node || !needed.has(id)) continue
    if (node.base) note(node.base, { node: node.id, method: node.method, as: 'base' })
    for (const input of node.inputs) note(input.ref, { node: node.id, method: node.method, as: 'input', weight: input.weight })
  }
  if (!byId.has(graph.output) && isSourceRef(graph.output) && !uses.has(graph.output)) uses.set(graph.output, [])
  const anchor = layoutSource(graph)
  const letters = [...uses.keys()].sort((a, b) => Number(b === anchor) - Number(a === anchor) || a.localeCompare(b))
  return letters.flatMap((letter) => {
    const source = sources.find((item) => item.id === letter)
    if (!source) return []
    const used = uses.get(letter)!
    const base = letter === anchor
    const weight = used.find((use) => use.as === 'input')?.weight
    return [parentOf(source, base ? baseRole : inputRole, base ? (used.length ? undefined : 1) : weight, { letter, mode: used.length ? 'graph' : 'keep', operations: used })]
  })
}

/** The sources a component takes, as parents: its base (or kept source) first, then its inputs with their weights. */
function componentParents(component: ComponentRecipe, sources: readonly MergeSource[], baseRole: MergeParentBody['role'], inputRole: MergeParentBody['role']): MergeParentBody[] {
  if (component.mode === 'graph') return graphParents(component, sources, baseRole, inputRole)
  const find = (id: string | null) => sources.find((source) => source.id === id) ?? null
  if (component.mode === 'keep') {
    const source = find(component.source)
    return source ? [parentOf(source, baseRole, 1, { letter: source.id, mode: 'keep' })] : []
  }
  if (component.mode !== 'merge') return []
  const out: MergeParentBody[] = []
  const base = find(component.base)
  if (base) out.push(parentOf(base, baseRole, undefined, { letter: base.id, method: component.method }))
  for (const input of component.inputs) {
    const source = find(input.source)
    if (source && source !== base) out.push(parentOf(source, inputRole, input.weight, { letter: source.id, method: component.method, params: component.params }))
  }
  return out
}

function loraParents(recipe: MergeRecipe, sources: readonly MergeSource[]): MergeParentBody[] {
  return recipe.loras.flatMap((lora) => {
    const source = sources.find((item) => item.id === lora.source)
    return source ? [parentOf(source, 'lora', lora.strength, { letter: source.id, clipStrength: lora.clipStrength, perBlock: lora.weights !== null })] : []
  })
}

/** The method a part was made with, for the record's recipe. */
function methodOf(recipe: MergeRecipe, part: Part): string {
  if (recipe.kind === 'lora') return recipe.lora?.method ?? 'concat'
  const component = part === 'text_encoder' ? recipe.textEncoder : part === 'vae' ? recipe.vae : recipe.model
  // a graph: the operation that gives the result (its last one); a graph whose output is a source keeps that source
  if (component.mode === 'graph') return component.nodes.find((node) => node.id === component.output)?.method ?? 'keep'
  return component.mode === 'merge' ? component.method : 'keep'
}

const nameOf = (text: string) => text.replace(/\.safetensors$/, '')

/** What a save writes, as the save workflow's `parts` (the node refuses a part its recipe cannot make). */
export function partsOf(experiment: MergeExperiment, recipe: MergeRecipe, form: MergeSaveForm): { model: boolean; text_encoder: boolean; vae: boolean; lora: { rank: number; base: string } | null } {
  const anchor = anchorSource(experiment, recipe)
  if (recipe.kind === 'lora') return { model: false, text_encoder: false, vae: false, lora: { rank: form.parts.lora?.rank ?? recipe.lora?.rank ?? 64, base: anchor?.id ?? 'A' } }
  const made = (component: ComponentRecipe, label: string, wanted: boolean) => {
    if (wanted && component.mode === 'engine') throw new Error(`The ${label} is the engine's own, not merged here: there is nothing to save for it.`)
    return wanted
  }
  return {
    model: made(recipe.model, 'model', form.parts.model), text_encoder: made(recipe.textEncoder, 'text encoder', form.parts.textEncoder), vae: made(recipe.vae, 'VAE', form.parts.vae),
    lora: form.parts.lora ? { rank: form.parts.lora.rank, base: anchor?.id ?? 'A' } : null,
  }
}

function candidateOf(experiment: MergeExperiment, id: string): MergeCandidate {
  const candidate = experiment.candidates.find((item) => item.id === id)
  if (!candidate) throw new Error('This candidate no longer exists.')
  return candidate
}

/** Merges the candidate at full precision into the inbox, registers each part with Weightroom and stamps the candidate as saved; returns the new records. */
export async function saveMergeCandidate(input: { id: string; form: MergeSaveForm }, deps: MergeRegisterDeps = defaultMergeRegisterDeps, signal?: AbortSignal): Promise<{ records: NonNullable<MergeCandidate['saved']>['records'] }> {
  const policies = await deps.policies()
  const store = await deps.store.capture(policies)
  const { form } = input
  if (!form.name.trim()) throw new Error('Name the model first.')
  const experiment = await store.experiment(input.id)
  if (!experiment) throw new Error('This experiment no longer exists.')
  const candidate = candidateOf(experiment, form.candidate)
  if (candidate.saved) throw new Error('This candidate is already saved. Change it (another recipe) to save a different model.')
  const problems = validateRecipe(experiment, candidate.recipe)
  if (problems.length) throw new Error(`The recipe cannot be saved yet: ${problems.join(' ')}`)
  const parts = partsOf(experiment, candidate.recipe, form)
  if (!parts.model && !parts.text_encoder && !parts.vae && !parts.lora) throw new Error('Pick at least one part to save.')
  const anchor = anchorSource(experiment, candidate.recipe)
  if (!anchor) throw new Error('The recipe has no model source to save a family from.')
  const client = deps.weightroom()
  const recipe = candidate.recipe
  const sources = experiment.sources
  // every part's parents are worked out before anything is merged or written: a source without a hash, or a recipe that names
  // no source of the library, stops the save here instead of after a file of many gigabytes is in the inbox
  const parentsOf = (part: Part): MergeParentBody[] => recipe.kind === 'lora' ? loraParents(recipe, sources)
    : part === 'text_encoder' ? componentParents(recipe.textEncoder, sources, 'text-encoder', 'text-encoder')
    : part === 'vae' ? componentParents(recipe.vae, sources, 'vae', 'vae')
    : [...componentParents(recipe.model, sources, 'base', 'model'), ...part === 'model' ? loraParents(recipe, sources) : []]
  // (the main part only: which other files a save writes is the merge node's to say, and each is checked as it is registered)
  const mainPart: Part | null = recipe.kind === 'lora' ? 'lora' : parts.model ? 'model' : null
  if (mainPart && !parentsOf(mainPart).length) throw new Error(`The ${mainPart === 'lora' ? 'LoRA merge' : 'model'} names no source of the library, so it has no parents to record: connect a source to its result in Build, then save again.`)

  // the example pictures: the chosen renders that finished
  const renders = await store.renders(experiment.id)
  const chosen = form.previews.slice(0, 4).flatMap((renderId) => renders.find((render) => render.id === renderId && render.status === 'complete') ?? [])
  const previews: { name: string; bytes: Uint8Array }[] = []
  const shown: typeof chosen = []
  for (const render of chosen) {
    const bytes = await store.readImage(experiment.id, render.id).catch(() => null)
    if (bytes) { previews.push({ name: `preview-${previews.length + 1}.png`, bytes }); shown.push(render) }
  }

  const stem = `${slug(form.name)}${form.version.trim() ? `-${slug(form.version)}` : ''}-${Date.now().toString(36)}`
  const node = JSON.parse(await compileCandidate(client, experiment, candidate, true)) as Record<string, unknown>
  delete node.tag
  delete node.label
  const summary = recipeSummary(recipe, sources)
  const metadata = {
    name: form.name.trim(), version: form.version.trim(), description: form.description.trim(), summary, experiment: experiment.name, candidate: candidate.name,
    parents: sources.map((source) => ({ letter: source.id, name: source.name, sha256: source.sha256 })),
  }
  const saved = await deps.jobs.save(experiment.id, candidate.id, { stem, parts: JSON.stringify(parts), metadata: JSON.stringify(metadata), previews })

  const family = anchor.family ?? recipe.architecture
  const media = (files: typeof saved.files) => files.filter((file) => file.filename.endsWith('.png')).map((file) => {
    const render = shown[Number(/-preview-(\d+)\.png$/.exec(file.filename)?.[1] ?? 0) - 1]
    const settings = (render?.parameters ?? {}) as Record<string, unknown>
    return {
      path: `${file.subfolder ? `${file.subfolder}/` : ''}${file.filename}`,
      meta: render ? { prompt: render.prompt, negativePrompt: experiment.tests.prompts.find((entry) => entry.prompt === render.prompt)?.negative ?? '', seed: render.seed, steps: settings.steps, cfgScale: settings.cfg, sampler: settings.sampler } : undefined,
    }
  })
  const pictures = media(saved.files)

  const records: NonNullable<MergeCandidate['saved']>['records'] = []
  for (const file of saved.files.filter((item) => item.filename.endsWith('.safetensors'))) {
    const base = nameOf(file.filename)
    const part: Part = base.endsWith('-text-encoder') ? 'text_encoder' : base.endsWith('-vae') ? 'vae' : base.endsWith('-lora') ? 'lora' : 'model'
    const parents = parentsOf(part)
    const name = `${form.name.trim()}${SUFFIX[part]}`
    const kind: MergeRegisterRequest['kind'] = part === 'lora' ? 'lora' : part === 'text_encoder' ? 'text-encoder' : part === 'vae' ? 'vae' : anchor.kind === 'checkpoint' ? 'checkpoint' : 'diffusion-model'
    const body: MergeRegisterRequest = {
      via: 'merge', file: `${file.subfolder ? `${file.subfolder}/` : ''}${file.filename}`, kind, name, ...form.version.trim() ? { version: form.version.trim() } : {},
      ...form.description.trim() ? { description: form.description.trim(), card: form.description.trim() } : {},
      family, baseModel: form.baseModel.trim() || undefined, triggerWords: form.triggerWords, tags: form.tags, nsfw: form.nsfw, parents,
      recipe: { method: methodOf(recipe, part), summary, part, kind: recipe.kind, architecture: recipe.architecture, experiment: experiment.name, candidate: candidate.name, node },
      ...part === 'model' || (part === 'lora' && recipe.kind === 'lora') ? { media: pictures } : {},
    }
    const { job } = await client.registerLocal(body)
    const done = await waitForJob(client, job.id, { signal })
    const record = done.modelIds[0]
    if (!record) throw new Error('Weightroom registered the model but named no record.')
    records.push({ part, record, name })
  }
  if (!records.length) throw new Error('The save wrote no weights.')

  // the fast copy (INT8 ConvRot) of the main model, where Weightroom has a recipe for its family; it is made in the background
  const main = records.find((item) => item.part === 'model')
  if (form.fastCopy && main && await previewLayers(client, family)) await client.variant(main.record, FAST_COPY_RECIPE).catch(() => undefined)

  await store.updateExperiment(experiment.id, (current) => ({
    ...current, candidates: current.candidates.map((item) => item.id === candidate.id ? { ...item, saved: { records, at: Date.now() } } : item),
  }))
  // the engines' model lists read the library again: the new model is on every shelf
  const { refreshImageModelCatalogs } = await import('~/server/image-inference/catalog')
  refreshImageModelCatalogs()
  return { records }
}
