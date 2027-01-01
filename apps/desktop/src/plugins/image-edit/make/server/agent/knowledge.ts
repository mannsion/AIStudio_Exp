import type { AppPolicies } from '~/lib/policies/schema'
import type { ImageModelCatalog } from '~/lib/image-inference/catalog'
import * as v from 'valibot'
import { addBase, flattenLoras, loraNames, type LoraStep } from '~/lib/image-inference/loras'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import type { KnowledgeEntry, KnowledgeScope, SessionKnowledge } from '~/plugins/image-edit/make/contracts/types'

/**
 * Session knowledge: `attribute` works out what
 * about an attempt caused its score to change, `upsertLesson` folds a lesson into its own entry in code, `applicable`
 * picks the entries a request's scope admits, and `appliedKnowledge` merges them into one setup and prompt phrases for
 * `generate` to use. Lessons stay consistent by construction, never by asking the model to rewrite them: inside a
 * lesson the newest evidence wins a phrase (helpful now leaves avoid, and the other way round), and between lessons
 * the better-scoring one wins (its phrases and setup lead when they are applied).
 */

const idOf = () => crypto.randomUUID()

/** Whether an entry's scope admits a request: an empty scope field means "any"; a set one must contain the request's value. */
export type KnowledgeRequest = { engine: string | null; families: string[]; subjects: string[]; text?: string }

/** A subject fits when the request names it, or its words appear in the request's text (the prompt), case-insensitively. */
export function scopeFits(scope: KnowledgeScope, request: KnowledgeRequest): boolean {
  if (scope.engine && scope.engine !== request.engine) return false
  const families = request.families.map((family) => family.toLowerCase())
  if (scope.families.length && !scope.families.some((family) => families.includes(family.toLowerCase()))) return false
  const subjects = request.subjects.map((subject) => subject.toLowerCase().trim())
  const text = ` ${(request.text ?? '').toLowerCase().replace(/[^a-z0-9]+/g, ' ')} `
  if (scope.subjects.length && !scope.subjects.some((subject) => {
    const wanted = subject.toLowerCase().trim()
    return subjects.includes(wanted) || text.includes(` ${wanted.replace(/[^a-z0-9]+/g, ' ').trim()} `)
  })) return false
  return true
}

/** Every entry of the session's knowledge whose scope fits this request, best evidence score first. */
export function applicable(knowledge: SessionKnowledge | undefined, request: KnowledgeRequest): KnowledgeEntry[] {
  return (knowledge?.entries ?? []).filter((entry) => scopeFits(entry.scope, request)).sort((a, b) => b.evidence.score - a.evidence.score)
}

export type AppliedKnowledge = { setup: { model: string | null; loras: LoraStep[] } | null; use: string[]; avoid: string[]; sources: string[] }

/**
 * Merge every applicable entry's setup and prompt phrases: the highest-scoring entry's base LoRA leads, other entries'
 * bases follow as later base steps (their groups kept as groups), the total effective strength scaled to
 * `policies.images.knowledge.strengthBudget`; `use`/`avoid` phrases are the union, most relevant (highest score) first, at most `images.knowledge.phrases` each.
 */
export function appliedKnowledge(entries: readonly KnowledgeEntry[], _catalog: ImageModelCatalog | null, policies: AppPolicies): AppliedKnowledge {
  // the best-proven entry leads (its model, its base LoRA first, its phrases first); the others follow it
  const ranked = [...entries].sort((a, b) => b.evidence.score - a.evidence.score)
  // a setup alignment invented (untested) is never applied by itself; its phrases still are
  const withSetup = ranked.filter((entry) => entry.setup && entry.status !== 'untested')
  if (!withSetup.length) return { setup: null, ...phrasesOf(ranked, policies.images.knowledge.phrases), sources: ranked.map((entry) => entry.skill) }
  const model = withSetup[0].setup!.model
  // a LoRA two entries share appears once, where the better entry put it; a group keeps the members not already in the tree
  let steps: LoraStep[] = []
  for (const entry of withSetup) for (const step of entry.setup!.loras) {
    const present = new Set(loraNames(steps))
    if (step.kind === 'base') { if (!present.has(step.name)) steps = addBase(steps, step.name, step.strength); continue }
    const members = step.members.filter((member) => !present.has(member.name))
    if (members.length > 1) steps = [...steps, { ...step, members }]
    else if (members.length === 1) steps = addBase(steps, members[0].name, step.strength === null ? null : Math.round(step.strength * members[0].share * 100) / 100)
  }
  const flat = flattenLoras(steps)
  const total = flat.reduce((sum, lora) => sum + lora.strength, 0)
  const budget = policies.images.knowledge.strengthBudget
  if (total > budget && total > 0) {
    const scale = budget / total
    // a null strength follows its LoRA's page and has no number to scale
    steps = steps.map((step) => step.strength === null ? step : { ...step, strength: Math.round(step.strength * scale * 100) / 100 })
  }
  return { setup: { model, loras: steps }, ...phrasesOf(ranked, policies.images.knowledge.phrases), sources: ranked.map((entry) => entry.skill) }
}

const phraseKey = (phrase: string) => phrase.toLowerCase().trim()

/**
 * The ranked entries' prompt phrases, best entry first: a phrase lands where the better entry put it, so one lesson's
 * avoid never comes back as another's use (and the other way round); each list at most `limit` long.
 */
function phrasesOf(ranked: readonly KnowledgeEntry[], limit: number): { use: string[]; avoid: string[] } {
  const seen = new Set<string>()
  const use: string[] = []
  const avoid: string[] = []
  for (const entry of ranked) {
    for (const [list, phrases] of [[use, entry.prompt.use], [avoid, entry.prompt.avoid]] as const) {
      for (const phrase of phrases) {
        const key = phraseKey(phrase)
        if (key && !seen.has(key)) { seen.add(key); list.push(phrase) }
      }
    }
  }
  return { use: use.slice(0, limit), avoid: avoid.slice(0, limit) }
}

/**
 * A lesson's phrases after a new attribution: the new ones first, then the earlier ones the new evidence does not
 * contradict (a phrase found helpful now leaves the avoid list, and one found harmful now leaves the use list).
 */
export function mergedPhrases(found: { use: readonly string[]; avoid: readonly string[] }, earlier: { use: readonly string[]; avoid: readonly string[] }): { use: string[]; avoid: string[] } {
  const keys = (list: readonly string[]) => new Set(list.map(phraseKey))
  const newUse = keys(found.use)
  const newAvoid = keys(found.avoid)
  const unique = (list: readonly string[]) => { const seen = new Set<string>(); return list.filter((item) => { const key = phraseKey(item); if (!key || seen.has(key)) return false; seen.add(key); return true }) }
  const use = unique([...found.use, ...earlier.use.filter((phrase) => !newAvoid.has(phraseKey(phrase)))])
  const used = keys(use)
  return { use, avoid: unique([...found.avoid, ...earlier.avoid]).filter((phrase) => !used.has(phraseKey(phrase))) }
}

/**
 * The JSON value a model's answer holds: from the first `[` or `{` (the `expected` one first, so a bracket in a lead-in
 * sentence does not hide the object) to its last closing match. Throws when there is none.
 */
function firstJson(answer: string, expected?: '[' | '{'): unknown {
  const opens = expected ? [expected, expected === '[' ? '{' : '['] : ['[', '{']
  let failure: unknown = new Error('No JSON found in the answer.')
  for (const open of opens) {
    const start = answer.indexOf(open)
    const end = answer.lastIndexOf(open === '[' ? ']' : '}')
    if (start < 0 || end <= start) continue
    try { return JSON.parse(answer.slice(start, end + 1)) } catch (error) { failure = error }
  }
  throw failure
}

/** What attribution found: the causes of a score move, and the prompt phrases that helped or hurt the skill. */
export type Attribution = { causes: string[]; use: string[]; avoid: string[] }

const DOC = 'toolsets/image-session'

/**
 * After a scored learn attempt: the turn's own model (fresh context, doc sections Attribution / Attribution request)
 * says which of the changes since the previous attempt moved the score. Throws when there is no running turn or the
 * answer is not the JSON the section asks for; the caller reports it.
 */
export async function attribute(
  context: ToolsetContext,
  /** previous null: the first attempt, whose changes are its own prompt and setup. */
  input: { skill: string; concept: string; score: number; previous: number | null; verdict: string; changes: unknown },
): Promise<Attribution> {
  if (!context.ask) throw new Error('Attribution needs a running turn.')
  const answer = await context.ask({
    source: { kind: 'attribution', label: 'Attribution' },
    label: input.previous === null ? 'What made this one work' : `What moved the score ${input.previous} → ${input.score}`,
    reasoning: context.policies.images.knowledge.reasoning,
    system: context.docs.render(DOC, 'Attribution', {}),
    prompt: context.docs.render(DOC, 'Attribution request', {
      skill: input.skill, concept: input.concept, score: input.score, previous_score: input.previous, first: input.previous === null, verdict: input.verdict, changes: JSON.stringify(input.changes, null, 2),
    }),
  })
  const parsed = v.safeParse(v.looseObject({
    causes: v.optional(v.array(v.string()), []), use: v.optional(v.array(v.string()), []), avoid: v.optional(v.array(v.string()), []),
  }), firstJson(answer, '{'))
  if (!parsed.success) throw new Error(`Attribution did not answer with {causes, use, avoid}: ${parsed.issues.map((issue) => issue.message).join('; ')}`)
  // each item fits the field it lands in (a cause line, a prompt phrase)
  const clean = (items: string[], chars: number) => items.map((item) => item.trim()).filter(Boolean).map((item) => item.slice(0, chars))
  return {
    causes: clean(parsed.output.causes, context.policies.validation.longTextChars),
    use: clean(parsed.output.use, context.policies.validation.pathChars),
    avoid: clean(parsed.output.avoid, context.policies.validation.pathChars),
  }
}

function setupKey(setup: NonNullable<KnowledgeEntry['setup']>): string {
  return [setup.model ?? '', ...loraNames(setup.loras)].join('|')
}

/** A lesson before it lands: an entry without id and timestamp. */
export type Lesson = Omit<KnowledgeEntry, 'id' | 'updatedAt'>

const scopeKey = (scope: KnowledgeScope) => JSON.stringify({
  engine: scope.engine, families: scope.families.map((item) => item.toLowerCase()).sort(), subjects: scope.subjects.map((item) => item.toLowerCase().trim()).sort(),
})

/** Whether an entry is the one a lesson updates: the same skill (case-insensitive) and the same scope. */
export function sameLesson(entry: Pick<KnowledgeEntry, 'skill' | 'scope'>, lesson: Pick<Lesson, 'skill' | 'scope'>): boolean {
  return entry.skill.toLowerCase().trim() === lesson.skill.toLowerCase().trim() && scopeKey(entry.scope) === scopeKey(lesson.scope)
}

/**
 * Folds a lesson into its own entry, in code: the entry with the same skill and scope is replaced (keeping its id), or
 * the lesson is added. The set before the change is kept for undo (/memory).
 */
export function upsertLesson(current: SessionKnowledge, lesson: Lesson): { knowledge: SessionKnowledge; entry: KnowledgeEntry } {
  const existing = current.entries.find((entry) => sameLesson(entry, lesson))
  const entry: KnowledgeEntry = { ...lesson, id: existing?.id ?? idOf(), updatedAt: Date.now() }
  return {
    entry,
    knowledge: {
      entries: existing ? current.entries.map((item) => item.id === existing.id ? entry : item) : [...current.entries, entry],
      revision: current.revision + 1, alignedAt: current.alignedAt, previous: current.entries,
    },
  }
}

/** An entry within the policy's bounds: its newest prompt phrases and causes (the lists keep the newest first). */
export function bounded<T extends Pick<KnowledgeEntry, 'prompt' | 'causes'>>(entry: T, limits: { phrases: number; causes: number }): T {
  return { ...entry, prompt: { use: entry.prompt.use.slice(0, limits.phrases), avoid: entry.prompt.avoid.slice(0, limits.phrases) }, causes: entry.causes.slice(0, limits.causes) }
}

/** The setup key a rated attempt used (its model and LoRA tree). */
export { setupKey }

/** Updates (/memory): undo to the previous version, or clear knowledge entirely. */
export function undoKnowledge(current: SessionKnowledge): SessionKnowledge {
  if (!current.previous) throw new Error('No earlier version to undo to.')
  return { entries: current.previous, revision: current.revision + 1, alignedAt: current.alignedAt, previous: null }
}

export function emptyKnowledge(): SessionKnowledge {
  return { entries: [], revision: 0, alignedAt: null, previous: null }
}
