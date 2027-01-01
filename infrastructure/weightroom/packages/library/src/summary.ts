import { effectiveNsfw, examplesRecipe, loraStrengthFor, mergeMethod, negativePromptFor, referenceOf } from '../../core/mod.ts'
import type { Inspection, Kind, ModelRecord, ModelSummary } from '../../core/mod.ts'

/** The record's effective NSFW flag: the user's override, else the source's flag or an explicit term in its name, version or tags. The record's own `nsfw` stays the source's word. */
export function recordNsfw(record: ModelRecord): boolean {
  return effectiveNsfw({ nsfw: record.nsfw, overrides: record.overrides, name: record.name, version: record.version, tags: record.tags })
}

/**
 * The prediction fields a record takes from its primary file's header (`ModelRecord.prediction`, plan Part C §2). Only
 * checkpoints and diffusion models have a prediction type: a LoRA's header is read but says nothing about one, so it gets none.
 */
export function predictionFieldsOf(kind: Kind, prediction: Inspection['prediction'] | undefined): Pick<ModelRecord, 'prediction' | 'zsnr' | 'predictionKeys'> {
  if (!prediction || (kind !== 'checkpoint' && kind !== 'diffusion-model')) return {}
  return { prediction: prediction.prediction, zsnr: prediction.zsnr, predictionKeys: prediction.predictionKeys }
}

export function buildSummary(record: ModelRecord): ModelSummary {
  const size = record.files.reduce((sum, f) => sum + f.size, 0)
  // what its page recommends, kept in the list so a picker can start a LoRA at its strength and warn before a run
  const images = record.media.filter((item) => item.kind === 'image' && item.meta).map((item) => ({ url: item.sourceUrl ?? item.path, meta: item.meta! }))
  const kind = record.overrides.kind ?? record.classification.kind
  const strength = kind === 'lora' ? loraStrengthFor({ profile: record.profile ?? null, images, names: record.files.map((file) => file.path.split('/').pop() ?? ''), modelId: record.source.type === 'civitai' ? record.source.modelId : null }) : null
  const negativePrompt = negativePromptFor({ profile: record.profile ?? null, images })
  const learnedSteps = record.profile?.recipe?.value?.steps
  const recipeSteps = examplesRecipe(images)?.recipe.steps ?? (typeof learnedSteps === 'number' ? learnedSteps : null)
  const warnings = (record.profile?.warnings ?? []).map((warning) => warning.value).filter((text): text is string => typeof text === 'string' && text.length > 0)
  const preview = record.media.find((m) => m.role === 'preview')?.path
  return {
    id: record.id,
    name: record.name,
    version: record.version,
    tags: record.tags,
    nsfw: recordNsfw(record),
    triggerWords: record.triggerWords,
    links: record.links,
    createdAt: record.createdAt,
    updatedAt: record.updatedAt,
    kind: record.classification.kind,
    variant: record.classification.variant,
    family: record.classification.family,
    format: record.classification.format,
    precision: record.classification.precision?.dominant ?? null,
    size,
    source: record.source.type,
    sourceRef: referenceOf(record.source),
    preview,
    confidence: record.classification.confidence,
    ...(strength ? { strength } : {}),
    ...(negativePrompt ? { negativePrompt } : {}),
    ...(recipeSteps != null ? { recipeSteps } : {}),
    ...(warnings.length ? { warnings } : {}),
    ...(record.prediction ? { prediction: record.prediction, zsnr: record.zsnr ?? false, predictionKeys: record.predictionKeys ?? false } : {}),
    ...(record.origin.via === 'convert' ? { derivedFrom: { record: record.origin.from, recipe: record.origin.recipe } } : {}),
    ...(record.origin.via === 'merge'
      ? { mergedFrom: { method: mergeMethod(record.origin.recipe) ?? 'merge', parents: record.origin.parents.map((parent) => ({ ...(parent.record ? { record: parent.record } : {}), name: parent.name, role: parent.role })) } }
      : {}),
  }
}

export function searchTextFor(record: ModelRecord): string {
  const parts = [
    record.name,
    ...(record.tags ?? []),
    ...(record.triggerWords ?? []),
    ...record.files.map((f) => f.name),
  ]
  return parts.join(' ').toLowerCase()
}
