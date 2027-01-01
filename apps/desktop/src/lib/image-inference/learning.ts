import * as v from 'valibot'
import type { AppPolicies } from '../policies/schema'
import { text } from '../validation/bounds'

/**
 * Rules the workspace keeps for one model or one LoRA of an engine (the `workspace/image-learning` settings document,
 * edited in Settings › Workspace settings › Learned image rules). Every agent that prompts that model or LoRA in the
 * workspace reads them in its engine guide (src/server/image-inference/active.ts).
 */

/** `workspace/image-learning`: rules for one model or one LoRA of an engine (loader name), with a label for people. */
export type ImageLearnedRules = { models: { engine: string; kind: 'model' | 'lora'; name: string; label: string; rules: string[] }[] }

export const IMAGE_LEARNING_DOCUMENT = 'workspace/image-learning'

export function createImageLearningSchema(policies: AppPolicies | null) {
  const rule = v.pipe(text(policies?.validation.longTextChars), v.trim(), v.minLength(1))
  const entries = v.array(v.strictObject({
    engine: v.pipe(v.string(), v.regex(/^[a-z0-9][a-z0-9-]*$/)), kind: v.picklist(['model', 'lora']),
    name: v.pipe(v.string(), v.minLength(1), v.maxLength(policies?.validation.pathChars ?? 4096)), label: text(policies?.validation.labelChars),
    rules: v.array(rule),
  }))
  return v.strictObject({ models: entries })
}

/** The rules kept for a model or LoRA (none when there are none, or the document cannot be read). */
export function learnedRulesFor(rules: ImageLearnedRules | null, engine: string, kind: 'model' | 'lora', name: string | null | undefined): string[] {
  if (!rules || !name) return []
  return rules.models.find((entry) => entry.engine === engine && entry.kind === kind && entry.name === name)?.rules ?? []
}
