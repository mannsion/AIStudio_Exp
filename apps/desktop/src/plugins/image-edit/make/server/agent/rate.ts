import * as v from 'valibot'
import { defineTool, once, useConfiguredTool, type JsonValue } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import type { ActiveImageInference } from '~/lib/image-inference/config'
import { promptKind } from '~/lib/image-inference/instructions'
import { askVerdict, type Verdict } from '~/server/agents/judging'
import { configLabel } from './judge'
import { makeBackend } from '../context'
import type { ImageJudgement, ImageSession, ScratchImageMetadata } from '~/plugins/image-edit/make/contracts/types'
import { scopeView } from '../session-setup'

/**
 * The rater (tool `rate`): the turn's own model looks at one image in a fresh context (no agent reasoning) and scores
 * it 0-10 against a goal, checking the session's rules too. The tool is attached only on a turn whose request asks for
 * scores (`wantsRating`); `rateImage` runs it, also called directly by `tasks.ts` for every image of a rated loop
 * (the user asked for scores, or to learn from each image: `wantsLearning`) and every learn attempt in auto mode.
 */

const DOC = 'toolsets/image-session'

const RATING_WORDS = /\b(rate|rates|rating|ratings|rated|score|scores|scored|scoring|judge|judges|judged|judging|grade|grades|graded|grading|critique|critiques|critiqued|critiquing)\b/gi
const LEARNING_WORDS = /\b(learn|learns|learning|learned|improve|improves|improving|improvement|iterate|iterating|get(?:ting)? better|better (?:each|every))\b/gi
const EDIT_WORDS = /\b(edit|edits|edited|editing)\b/gi
/** Words that ask to carry on with the loop left from before ("continue loop", "keep going", "loop until I stop you"). */
const CONTINUE_WORDS = /\b(continue|continues|continuing|keep going|keep looping|carry on|resume|resumes|resuming|loop|loops|looping|until i stop)\b/gi
/** A negation right before a word ("no judge", "don't rate", "without scoring", "stop learning"), with nothing but words between. */
const NEGATED = /\b(no|not|don'?t|never|skip|without|stop)\b[\s\w']{0,24}$/i

/** Whether `text` mentions one of `words` without a negation right before that mention (one plain mention is enough). */
function asksFor(text: string, words: RegExp): boolean {
  for (const match of text.matchAll(words)) {
    if (!NEGATED.test(text.slice(Math.max(0, match.index - 32), match.index))) return true
  }
  return false
}

/**
 * Whether this turn should rate: the message starts with `/rate`, or mentions rating, scores, judging or grading
 * somewhere that is not negated ("rate each one", "switch models when the scores stall"; not "no judge", "don't rate").
 */
export function wantsRating(text: string): boolean {
  const trimmed = text.trim()
  return /^\/rate\b/i.test(trimmed) || asksFor(trimmed, RATING_WORDS)
}

/** Whether the request asks for an edit: "edit" in any form, not negated ("edit it" yes; "don't edit", "no edits", "without editing" no). */
export function wantsEdit(text: string): boolean {
  return asksFor(text.trim(), EDIT_WORDS)
}

/** Whether the request asks to carry on (the loop left from before goes on by itself when the agent generates). */
export function wantsContinue(text: string): boolean {
  return asksFor(text.trim(), CONTINUE_WORDS)
}

/**
 * Whether the request asks the agent to learn from its images as it goes (a learning loop rates each image and learns
 * from it): "learn from each one", "get better each time", "iterate", not negated where it is said ("don't learn"); a
 * condition elsewhere ("switch when the scores stop improving") does not cancel it.
 */
export function wantsLearning(text: string): boolean {
  return asksFor(text.trim(), LEARNING_WORDS)
}

/** What a request can keep: the model, its LoRAs, the engine, or the whole setup ("model scout" is a helper, not a model). */
const SETUP = String.raw`(?:models?|checkpoints?|loras?|engines?|setup|set-up|config|configuration)\b(?!\s+scout)`
const KEEP_SETUP = [
  // "use the existing model/LoRA config", "keep my current setup", "stick with these LoRAs", "stay on this engine"
  new RegExp(String.raw`\b(?:use|using|keep|keeping|stay on|stay with|stick with|stick to)\b[\w\s,/'-]{0,30}?\b(?:current|existing|same|this|these|my)\b[\w\s,/'-]{0,25}?\b${SETUP}`, 'i'),
  // "keep the LoRAs", "keep the model"
  new RegExp(String.raw`\b(?:keep|keeping)\s+(?:the|my)\s+${SETUP}`, 'i'),
  // "don't switch models", "do not change the LoRAs", "never touch the engine"
  new RegExp(String.raw`\b(?:don'?t|do not|never|no)\s+(?:switch|switching|change|changing|swap|swapping|touch|touching)\b[\w\s'-]{0,20}?\b${SETUP}`, 'i'),
  // "with the same model", "on the same LoRAs"
  new RegExp(String.raw`\b(?:with|on|using)\s+the\s+same\s+${SETUP}`, 'i'),
]

/**
 * Whether the request tells the agent to keep its setup (model, LoRAs, engine) as it is: "use the existing model/LoRA
 * config and engine", "keep the LoRAs", "don't switch models". It then holds for the whole request, learning included.
 */
export function wantsSetupKept(text: string): boolean {
  return KEEP_SETUP.some((pattern) => pattern.test(text))
}

export { verdictText } from '~/server/agents/judging'


/**
 * The rater's system prompt and request (doc sections Rate, Rate request): the engine's prompt rules for its fixes, the
 * session's rules as checks, and the user's taste from gallery reviews (a repeat of what they yeeted is a problem).
 */
async function ratePrompt(context: ToolsetContext, active: ActiveImageInference, meta: ScratchImageMetadata, goal: string, session: ImageSession | null) {
  // the image rules that apply: the session's own and those it inherits from its folders and the workspace's defaults for its engine
  const view = session ? await scopeView(makeBackend(context.services).images, { kind: 'session', id: context.ownerId }) : null
  const values = {
    goal, focus: '', concept: session?.concept ?? '', prompt: meta.prompt, size: meta.image ? `${meta.image.width}×${meta.image.height}` : '',
    engine: configLabel(meta, context.catalog), prompt_kind: promptKind(active, context.docs),
    rules: [...active.preset.rules, ...(active.model.learned ?? [])].map((rule) => `- ${rule}`).join('\n'),
    checks: (view?.rules.effective ?? []).map((rule) => `- ${rule.text}`).join('\n'),
    // Keep/Yeet is gone: old reviews no longer weigh in on a rating
    taste: '',
  }
  return { system: context.docs.render(DOC, 'Rate', values), prompt: context.docs.render(DOC, 'Rate request', values) }
}

/**
 * Score one image against a goal (the turn's own model, fresh context), checking the session's rules too. Reads the
 * session's active engine and rules itself (no extra parameters, so `tasks.ts` and the tool call it the same way).
 * `label` names the question in the turn's log. Throws on a bad answer or when called outside a running turn.
 */
export async function rateImage(context: ToolsetContext, imageId: string, goal: string, label = 'Rating'): Promise<Verdict> {
  if (!context.ask) throw new Error('Rating is only available inside a running turn.')
  if (!context.imageInference) throw new Error('No image engine is configured for this turn.')
  const store = makeBackend(context.services).images
  const session = await store.get(context.ownerId)
  const meta = await store.metadata(context.ownerId, imageId)
  if (!meta || meta.status !== 'complete') throw new Error('Only a finished image of this session can be rated.')
  const { system, prompt } = await ratePrompt(context, context.imageInference, meta, goal, session)
  if (!context.images) throw new Error('Rating needs a model that sees pictures; the model in use does not.')
  const bytes = meta.image ? await store.readImage(context.ownerId, imageId) : null
  if (!meta.image || !bytes) throw new Error('That image could not be read for rating.')
  const verdict = await askVerdict(context, { label, system, prompt, png: bytes, mimeType: meta.image.type })
  const judgement: ImageJudgement = { ...verdict, goal, model: context.model, at: Date.now() }
  await store.addJudgement(context.ownerId, imageId, judgement)
  return verdict
}

/**
 * Registers `rate` for this turn only when the user asked for a score (`wantsRating`) and the model sees pictures. Loops
 * and learn tasks rate in code (`afterImage`), never through this tool.
 */
export function registerRateTool(context: ToolsetContext): void {
  if (!context.images || !wantsRating(context.request)) return
  useConfiguredTool(context, 'image-session', defineTool({
    name: 'rate',
    description: context.docs.render(DOC, 'Tool: rate', {}),
    input: v.strictObject({
      goal: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(context.policies.images.judge.goalChars)),
      image: v.optional(v.pipe(v.string(), v.trim(), v.minLength(1))),
    }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const session = await makeBackend(context.services).images.get(context.ownerId)
      const imageId = data.image ?? session?.currentImageId
      if (!imageId) return { output: { ok: false, error: 'No image to rate: name one, or generate first.' } }
      const verdict = await rateImage(context, imageId, data.goal)
      context.record({ kind: 'rate', label: `Rated ${verdict.score}/10`, status: 'done', detail: verdict.verdict, imageId })
      const meta = await makeBackend(context.services).images.metadata(context.ownerId, imageId)
      return { output: { ok: true, image: imageId, score: verdict.score, verdict: verdict.verdict, strengths: verdict.strengths, problems: verdict.problems, fixes: verdict.fixes, ...(meta ? { made_with: configLabel(meta, context.catalog) } : {}) } }
    }),
  }))
}
