import { pictureForModel } from '../model-picture'
import type { ToolsetContext } from '../toolsets/types'
import { parseVerdict, type Verdict } from './verdict'

/**
 * Asks the turn's own model, in a fresh context, to judge one picture: `system` and `prompt` are the caller's rendered
 * agent doc sections, `png` the picture (or a crop of it). `label` names the question in the turn's log. Throws when called
 * outside a running turn, on a model that sees no pictures, or on an answer that is not a verdict.
 */
export async function askVerdict(context: ToolsetContext, question: { system: string; prompt: string; png: Uint8Array; mimeType?: string; label: string }): Promise<Verdict> {
  if (!context.ask) throw new Error('Rating is only available inside a running turn.')
  if (!context.images) throw new Error('Rating needs a model that sees pictures; the model in use does not.')
  const answer = await context.ask({
    label: question.label, source: { kind: 'rater', label: 'Rater' }, system: question.system, prompt: question.prompt,
    images: [pictureForModel(question.png, context.policies.agents.modelPictures, question.mimeType)], reasoning: context.policies.images.judge.reasoning,
  })
  return parseVerdict(answer, context.policies.images.judge)
}
