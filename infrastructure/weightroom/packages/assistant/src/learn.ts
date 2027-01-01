import type { AssistantLimits, ModelProfile, ModelRecord, ProfileField, SamplingRecipe, SizePair, SourcePage } from '../../core/mod.ts'
import { authorSizeEvidence } from '../../core/mod.ts'
import { DEFAULT_LIMITS, inputBudgetChars } from './config.ts'
import type { AssistantConfig } from './config.ts'
import { isTransientFailure } from './failure.ts'
import { createAssistantClient } from './client.ts'
import type { ChatMessage, ToolCall } from './client.ts'
import { runTool, TOOL_SCHEMAS } from './tools.ts'
import type { ToolContext } from './tools.ts'
import { groundField, groundFields } from './evidence.ts'

export type LearnInput = {
  record: ModelRecord
  page: SourcePage | null
  card: string | null
  /** Override fetch for the `fetch_url` tool and the chat endpoint (tests only); default: the global fetch. */
  fetch?: typeof fetch
  config: AssistantConfig
  /** timeout, context and reading budget; absent: `DEFAULT_LIMITS` */
  limits?: AssistantLimits
  signal?: AbortSignal
}

/** `transient: false` marks a failure that retrying cannot fix (the library records it and stops); absent or true: worth another attempt. */
export type LearnResult = { profile: ModelProfile | null; error?: string; transient?: boolean }

const MAX_TURNS = 16

/** Part of the inputs hash: change it when the learn instructions or tool schema change, so existing profiles learn again. */
const INSTRUCTIONS_VERSION = 2

const SYSTEM_PROMPT = `You extract what a user needs to run an AI model well, from the facts given to you by tools. You are
given no assumptions about what kind of model this is — read the tools' output to find out.

Rules:
- Every value you report must carry at least one verbatim quote, copied exactly (same words, same characters) from
  text a tool actually returned, with the URL that quote came from. Never paraphrase a quote.
- Never guess. When you find no evidence for a field, leave it out of your final answer entirely.
- When the page or README links to where a LoRA, a base model or a merge recipe comes from, follow that link with
  fetch_url before concluding — a model is often built from (and must be run like) something else.
- Express any step pattern or shift you find in terms of the schedule shape you were given (StepSchedule): a plain
  ComfyUI scheduler name, or a computed flow schedule with its raw step pattern and shift.
- Look hard for the author's recommended settings and report each one the text states, as numbers in the recipe field
  (the quote is the sentence that states it):
  - recipe.steps: a whole number; a stated minimum such as "25+" is 25.
  - recipe.cfg: a number; a range such as "3-6" is its middle (4.5), rounded to the nearest 0.5.
  - recipe.sampler: the ComfyUI sampler name ("Euler a" is euler_ancestral, "Euler" is euler, "DPM++ 2M" is dpmpp_2m,
    "DPM++ 2M SDE" is dpmpp_2m_sde, er_sde stays er_sde).
  - recipe.scheduler: the scheduler's ComfyUI name (beta, simple, karras, normal, sgm_uniform, …); it becomes the schedule.
  - loraStrength {min, max, recommended}: the stated range, and recommended = the stated value, or the middle of the range
    ("0.8-1" is min 0.8, max 1, recommended 0.9).
  - negative: the author's recommended negative prompt, copied verbatim.
- warnings: one entry per incompatibility, in plain words, each with its own quote: samplers that break it ("euler gives
  very bad results, use er_sde"), turbo or distillation LoRAs or few-step models that hurt it ("turbo LoRAs push the
  latent away from NSFW concepts and make audio worse the more turbo is combined"), strengths that break it.
- When you have read enough, call submit_profile exactly once with your findings and stop. If you genuinely find
  nothing usable, call submit_profile with only a summary, or with nothing at all.`

function toUserPrompt(record: ModelRecord): string {
  return `Learn what you can about the model "${record.name}"${record.version ? ` (version ${record.version})` : ''}. Start by calling read_model, then read_page and read_examples, and fetch_url for anything they point you to that matters.`
}

async function inputsHash(record: ModelRecord, page: SourcePage | null): Promise<string> {
  const material = JSON.stringify({
    instructions: INSTRUCTIONS_VERSION,
    fetchedAt: page?.fetchedAt ?? null,
    files: record.files.map((f) => ({ name: f.name, size: f.size, sha256: f.sha256 })),
    claims: record.classification.claims,
  })
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(material))
  return Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, '0')).join('')
}

function asField<T>(value: unknown): ProfileField<T> | undefined {
  if (!value || typeof value !== 'object') return undefined
  const v = value as { value?: unknown; evidence?: unknown }
  if (v.value === undefined || !Array.isArray(v.evidence)) return undefined
  const evidence = v.evidence.filter(
    (e): e is { url: string; quote: string } => !!e && typeof e === 'object' && typeof (e as { url?: unknown }).url === 'string' && typeof (e as { quote?: unknown }).quote === 'string',
  )
  return { value: v.value as T, evidence }
}

/** A size the assistant wrote, as `[w, h]`, `{w, h}` or `"WxH"`; null for anything else (a bare number, a box, a grid). */
function sizePair(value: unknown): SizePair | null {
  const pair = Array.isArray(value) ? value : value && typeof value === 'object' ? [(value as { w?: unknown; width?: unknown }).w ?? (value as { width?: unknown }).width, (value as { h?: unknown; height?: unknown }).h ?? (value as { height?: unknown }).height]
    : typeof value === 'string' ? value.split(/\s*[x×]\s*/) : null
  if (!pair || pair.length !== 2) return null
  const [w, h] = pair.map(Number)
  return Number.isInteger(w) && Number.isInteger(h) && w >= 64 && h >= 64 ? [w, h] : null
}

/**
 * The sizes field, in the shape the profile keeps (`native` first, then the other sizes) whatever shape the assistant wrote
 * (`{native, sizes}`, a list, one size), with its evidence kept only where a quote is the author's words naming the native
 * size (`authorSizeEvidence`): a quote about something else (a grid, a box, a step count) or an example image's dimensions
 * (`"width":864,"height":1536`, `Size: 864x1536`) cannot ground a size.
 */
export function sizesField(value: unknown): ProfileField<{ native: SizePair; sizes: SizePair[] }> | undefined {
  const field = asField<unknown>(value)
  if (!field) return undefined
  const raw = field.value as { native?: unknown; sizes?: unknown } | unknown[]
  const listed = Array.isArray(raw) ? raw : raw && typeof raw === 'object' ? [(raw as { native?: unknown }).native, ...(Array.isArray((raw as { sizes?: unknown }).sizes) ? (raw as { sizes: unknown[] }).sizes : [])] : [raw]
  const pairs = listed.map(sizePair).filter((pair): pair is SizePair => pair !== null)
  const native = pairs[0]
  if (!native) return undefined
  const evidence = authorSizeEvidence(native, field.evidence)
  if (evidence.length === 0) return undefined
  return { value: { native, sizes: pairs.filter(([w, h], index) => index === 0 || w !== native[0] || h !== native[1]) }, evidence }
}

/** Builds the (unground) `ModelProfile` from the `submit_profile` tool call's arguments. */
function profileFromSubmission(args: Record<string, unknown>, model: string, at: string, inputs: string): ModelProfile {
  const warnings = Array.isArray(args.warnings) ? args.warnings.map((w) => asField<string>(w)).filter((w): w is ProfileField<string> => !!w) : undefined
  return {
    schema: 1,
    model,
    at,
    inputs,
    summary: typeof args.summary === 'string' ? args.summary : undefined,
    recipe: asField<SamplingRecipe>(args.recipe),
    sizes: sizesField(args.sizes),
    triggerWords: asField<string[]>(args.triggerWords),
    promptStyle: asField<'tags' | 'phrases' | 'prose'>(args.promptStyle),
    negative: asField<string>(args.negative),
    loraStrength: asField<{ min: number | null; max: number | null; recommended: number | null }>(args.loraStrength),
    derivedFrom: asField<string>(args.derivedFrom),
    warnings: warnings && warnings.length > 0 ? warnings : undefined,
  }
}

/** Drops every field whose evidence doesn't check out against what the tools actually returned this run. */
function groundProfile(profile: ModelProfile, corpus: readonly string[]): ModelProfile {
  return {
    ...profile,
    recipe: groundField(profile.recipe, corpus),
    sizes: groundField(profile.sizes, corpus),
    triggerWords: groundField(profile.triggerWords, corpus),
    promptStyle: groundField(profile.promptStyle, corpus),
    negative: groundField(profile.negative, corpus),
    loraStrength: groundField(profile.loraStrength, corpus),
    derivedFrom: groundField(profile.derivedFrom, corpus),
    warnings: groundFields(profile.warnings, corpus),
  }
}

/** Nothing left worth keeping (no summary and every evidence-backed field dropped). */
function isEmptyProfile(profile: ModelProfile): boolean {
  return (
    !profile.summary &&
    !profile.recipe &&
    !profile.sizes &&
    !profile.triggerWords &&
    !profile.promptStyle &&
    !profile.negative &&
    !profile.loraStrength &&
    !profile.derivedFrom &&
    !profile.warnings
  )
}

/**
 * Drives the tool-calling loop against the configured OpenAI-compatible endpoint and returns the
 * resulting profile, with every field's evidence checked against text the tools actually returned
 * this run. Bounded turns, a bounded reading budget (`inputBudgetChars`) and per-call timeouts; the caller (the library) owns
 * retries across runs. An abort (pause, shutdown, cancel) is rethrown, never reported as a failure.
 */
export async function learnModel(input: LearnInput): Promise<LearnResult> {
  const fetchImpl = input.fetch ?? fetch
  const limits = input.limits ?? DEFAULT_LIMITS
  const client = createAssistantClient(input.config, fetchImpl, limits.timeoutMs)
  const context: ToolContext = { record: input.record, page: input.page, card: input.card, fetch: fetchImpl, budget: { total: inputBudgetChars(limits), used: 0 } }
  const corpus: string[] = []

  const messages: ChatMessage[] = [
    { role: 'system', content: SYSTEM_PROMPT },
    { role: 'user', content: toUserPrompt(input.record) },
  ]

  try {
    for (let turn = 0; turn < MAX_TURNS; turn++) {
      const completion = await client.chat(messages, TOOL_SCHEMAS, input.signal)
      const choice = completion.choices[0]
      if (!choice) return { profile: null, error: 'the assistant returned no choice', transient: true }
      const calls = choice.message.tool_calls ?? []
      messages.push({ role: 'assistant', content: choice.message.content ?? null, tool_calls: calls.length > 0 ? calls : undefined })

      if (calls.length === 0) {
        if (turn === MAX_TURNS - 1) break
        messages.push({ role: 'user', content: 'Call submit_profile with what you have found, or with nothing if you found nothing usable.' })
        continue
      }

      let submitted: ModelProfile | undefined
      for (const call of calls) {
        const args = parseArguments(call)
        if (call.function.name === 'submit_profile') {
          submitted = profileFromSubmission(args, input.config.model, new Date().toISOString(), await inputsHash(input.record, input.page))
          messages.push({ role: 'tool', tool_call_id: call.id, content: 'recorded' })
          continue
        }
        const text = await runTool(call.function.name, args, context, input.signal)
        corpus.push(text)
        messages.push({ role: 'tool', tool_call_id: call.id, content: text })
      }

      if (submitted) {
        const grounded = groundProfile(submitted, corpus)
        return { profile: isEmptyProfile(grounded) ? null : grounded }
      }
    }
    return { profile: null, error: `the assistant did not submit a profile within ${MAX_TURNS} turns`, transient: false }
  } catch (error) {
    if (input.signal?.aborted) throw input.signal.reason ?? error
    return { profile: null, error: error instanceof Error ? error.message : String(error), transient: isTransientFailure(error) }
  }
}

function parseArguments(call: ToolCall): Record<string, unknown> {
  try {
    const parsed = JSON.parse(call.function.arguments || '{}')
    return typeof parsed === 'object' && parsed !== null ? parsed : {}
  } catch {
    return {}
  }
}
