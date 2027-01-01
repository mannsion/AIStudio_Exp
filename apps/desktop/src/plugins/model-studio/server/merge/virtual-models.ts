import type { ModelDocs } from '~/lib/image-inference/config'
import { registerVirtualModels, type VirtualModelOption, type VirtualModelResolution } from '~/server/image-inference/virtual-models'
import { readPolicies } from '~/server/policies/store'
import { weightroom } from '~/server/weightroom/client'
import { mergeModelName, parseMergeModelName, type MergeCandidate, type MergeExperiment } from '../../contracts/merge'
import { recipeSummary } from '../../domain/merge/recipe'
import { anchorSource, compileCandidate } from './jobs'
import { lineageOf } from './sources'
import { mergeStore } from './store'

/**
 * The `merge:` provider of the engines' model lists: a candidate of an experiment on that engine is a model the image
 * agents can pick ("Merge Exp · <experiment> · <candidate>") and run, in the merge engine's RAM or merged again from its recipe on its
 * first use. A candidate that is saved is a model of the library already and is not listed twice.
 */

const title = (experiment: Pick<MergeExperiment, 'name'>, candidate: Pick<MergeCandidate, 'name'>) => `Merge Exp · ${experiment.name} · ${candidate.name}`

/** Everyone's trigger words, models first (the merge's own, as Weightroom will inherit them when it is saved). */
function triggerWords(experiment: MergeExperiment): string[] {
  return [...new Set([...experiment.sources].sort((a, b) => Number(b.feeds === 'model') - Number(a.feeds === 'model')).flatMap((source) => source.triggerWords))]
}

async function ready(): Promise<MergeExperiment[]> {
  const library = await mergeStore.library()
  const found = await Promise.all(library.experiments.map((line) => mergeStore.experiment(line.id).catch(() => null)))
  return found.filter((experiment): experiment is MergeExperiment => experiment !== null)
}

/**
 * Whether each source record is NSFW (Weightroom's effective flag: the user's override, the source's flag, an explicit term). A
 * record Weightroom does not show (its scope hides it, or it is gone) counts as NSFW, so a candidate never shows more than its
 * sources would.
 */
async function nsfwOf(records: readonly string[]): Promise<Map<string, boolean>> {
  const client = weightroom()
  const read = await Promise.all([...new Set(records)].map(async (record) => [record, (await client.model(record).catch(() => null))?.nsfw.nsfw ?? true] as const))
  return new Map(read)
}

async function list(engine: string): Promise<VirtualModelOption[]> {
  const taxonomy = await weightroom().taxonomy().catch(() => null)
  const options: VirtualModelOption[] = []
  const experiments = (await ready()).filter((experiment) => experiment.engine === engine)
  const nsfw = await nsfwOf(experiments.flatMap((experiment) => experiment.sources.map((source) => source.record)))
  for (const experiment of experiments) {
    for (const candidate of experiment.candidates) {
      if (candidate.status !== 'ready' || candidate.saved) continue
      const anchor = anchorSource(experiment, candidate.recipe)
      if (!anchor) continue
      const name = mergeModelName(experiment.id, candidate.id)
      options.push({
        id: name, name, title: title(experiment, candidate), family: anchor.family, familyLabel: taxonomy?.families.find((family) => family.id === anchor.family)?.label ?? anchor.family,
        lineage: taxonomy ? lineageOf(taxonomy, anchor.family) : anchor.family ? [anchor.family] : [], triggerWords: triggerWords(experiment), tags: ['merge'],
        // a merge is NSFW when one of its sources is, as Weightroom will flag it once it is saved
        nsfw: experiment.sources.some((source) => nsfw.get(source.record) ?? true),
        format: candidate.recipe.output.dtype === 'fp32' ? 'fp32' : candidate.recipe.output.dtype,
      })
    }
  }
  return options
}

async function resolve(name: string): Promise<VirtualModelResolution | null> {
  const ref = parseMergeModelName(name)
  if (!ref) return null
  const experiment = await mergeStore.experiment(ref.experiment).catch(() => null)
  const candidate = experiment?.candidates.find((item) => item.id === ref.candidate)
  if (!experiment || !candidate || candidate.status === 'failed' || candidate.status === 'cancelled') return null
  const anchor = anchorSource(experiment, candidate.recipe)
  if (!anchor) return null
  const merge = await compileCandidate(weightroom(), experiment, candidate, false)
  const summary = recipeSummary(candidate.recipe, experiment.sources)
  const parents = experiment.sources.map((source) => ({
    name: source.name, role: source.feeds === 'model' ? (source.id === anchor.id ? 'base' : 'model') : source.feeds === 'lora' ? 'lora' : source.feeds.replace('_', '-'), record: source.record as string | null, triggerWords: source.triggerWords,
  }))
  const docs = {
    title: title(experiment, candidate), url: null, creator: null, baseModel: anchor.name, family: anchor.family, triggerWords: triggerWords(experiment), tags: ['merge'],
    text: `Merged in AIStudio (Merge Exp, experiment "${experiment.name}", candidate "${candidate.name}"): ${summary}. Parents: ${parents.map((parent) => `${parent.name} (${parent.role})`).join(', ')}. `
      + `It lives in the merge engine's memory and is merged again from this recipe when needed.`,
    examples: [], loras: [], loraSample: 0, notes: [],
    lineage: { via: 'merge', method: summary, parents },
  } as ModelDocs
  return { base: anchor.file, parameters: { merge }, worker: (await readPolicies()).studio.merge.worker, title: title(experiment, candidate), docs }
}

/** Registers the provider (the plugin's server module does, when it loads). */
export const registerMergeVirtualModels = () => registerVirtualModels({ prefix: 'merge:', list, resolve })
