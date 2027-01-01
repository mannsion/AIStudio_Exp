import type { RunParameters } from '~/lib/image-inference/loras'
import * as v from 'valibot'
import type { ActiveImageInference } from '../../../lib/image-inference/config'
import type { ImageEngine } from '../../../lib/engines'
import { engineSummary } from '../../../lib/image-inference/instructions'
import { summarizeEdit } from '../../../lib/image-inference/plan'
import type { AppCatalog } from '../../../lib/catalog/schema'
import type { AppPolicies } from '../../../lib/policies/schema'

/** Inputs and wording the image toolsets (image session, hero design) share; both follow the turn's image engine. */
export const createNegativeSchema = (policies: AppPolicies) => v.pipe(v.string(), v.maxLength(policies.validation.instructionChars))

const clipSkipSchema = (max: number, policies: AppPolicies) => v.optional(v.pipe(v.number(), v.integer(), v.minValue(policies.validation.clipSkip.min), v.maxValue(Math.min(max, policies.validation.clipSkip.max))))

/**
 * clip_skip for tools of engines that take one; other engines' tools get no such input (the type
 * still names it, so the tool's data reads as `clip_skip?: number` either way).
 */
export function clipSkipEntries(engine: ImageEngine, policies: AppPolicies) {
  return (engine.clipSkip ? { clip_skip: clipSkipSchema(engine.clipSkip.max, policies) } : {}) as { clip_skip: ReturnType<typeof clipSkipSchema> }
}

export const clipSkipOf = (data: object): number | undefined => 'clip_skip' in data && typeof data.clip_skip === 'number' ? data.clip_skip : undefined

export function denoiseSchema(bounds: { min: number; max: number; default: number }) {
  return v.optional(v.pipe(v.number(), v.minValue(bounds.min), v.maxValue(bounds.max)), bounds.default)
}

/** The values edit_image's description reads (agent docs `Tool: edit_image`): the edit engine and how it edits. */
export function editToolValues(inference: ActiveImageInference) {
  return { edit_engine: engineSummary(inference.edit), edit_usage: inference.edit.text.editing.usage, clip_skip: inference.edit.clipSkip }
}

/** A recorded edit as the agent reads it: an instruction (and whether it kept the frame) or the full prompt it re-drew with. */
export function recordedEdit(workflow: string, prompt: string, parameters: RunParameters, catalog: AppCatalog): Record<string, string | number | boolean | null> {
  const summary = summarizeEdit(workflow, parameters, catalog)
  return summary.mode === 'img2img' ? { prompt, denoise: summary.denoise } : { instruction: prompt, keep_frame: summary.keepFrame }
}
