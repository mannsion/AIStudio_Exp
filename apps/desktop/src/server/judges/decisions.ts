/**
 * OpenAI's Decisions API (`POST <baseUrl>/decisions`, model `gpt-6-luna`) asked in the app's judge vocabulary, System One's
 * questions and answers. Checked against developers.openai.com/api/reference/resources/decisions/methods/create (2026-10-29):
 *
 * - the state is the shared `input`: text as text, an object (or a list of objects) as an `input_json` part, else its JSON text;
 * - questions are an array, each named by its id: `noul` is a `predicate` (it has no criteria, so a noul's yes/no meanings are
 *   added to its instructions), a choice's criteria are `choices` (2–255), a score's are `levels` (2–10, lowest first);
 *   Decisions has no `box`;
 * - answers come back in question order, named; a `predicate`'s probability is the noul, a score is a probability-weighted
 *   level index (0 is the lowest level) and its legend the levels, and a `refusal` leaves its question unanswered;
 * - pictures are `input_image` parts of the user message, each a base64 `data:` URL (file ids are not taken); Decisions has no
 *   reference strings, so each picture follows an `input_text` part naming it, which the state and questions refer to.
 */
import * as v from 'valibot'
import type { JudgeAnswers, SystemOneAnswer, SystemOneQuestion } from './contract'
import { imageSize, referenceRefusal, type AskSystemOneInput, type AskSystemOneResult, type JudgeImage } from './systemone'
import { postJudge } from './transport'

/** The documented request limits the translation enforces before sending. */
export const DECISIONS_LIMITS = { questions: 400, choices: { min: 2, max: 255 }, levels: { min: 2, max: 10 }, json: { bytes: 256 * 1024, depth: 32, values: 10_000 } }

export type DecisionQuestion =
  | { type: 'predicate'; name: string; instructions: string }
  | { type: 'choice'; name: string; instructions: string; choices: { value: string; description?: string }[] }
  | { type: 'score'; name: string; instructions: string; levels: { label: string }[] }

type JsonData = Record<string, unknown> | Record<string, unknown>[]
export type DecisionsPart = { type: 'input_json'; data: JsonData } | { type: 'input_text'; text: string } | { type: 'input_image'; image_url: string }
export type DecisionsInput = string | { role: 'user'; content: DecisionsPart[] }[]
export type DecisionsRequest = { model: string; input: DecisionsInput; questions: DecisionQuestion[] }

const plainObject = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value)

/** Whether a value fits `input_json`'s nesting and value-count limits. */
function withinJsonLimits(value: unknown): boolean {
  let values = 0
  const walk = (item: unknown, depth: number): boolean => {
    if (depth > DECISIONS_LIMITS.json.depth) return false
    if (++values > DECISIONS_LIMITS.json.values) return false
    if (Array.isArray(item)) return item.every((entry) => walk(entry, depth + 1))
    if (plainObject(item)) return Object.values(item).every((entry) => walk(entry, depth + 1))
    return true
  }
  return walk(value, 1)
}

function base64(bytes: Uint8Array): string {
  let binary = ''
  for (let at = 0; at < bytes.byteLength; at += 0x8000) binary += String.fromCharCode(...bytes.subarray(at, at + 0x8000))
  return btoa(binary)
}

/** The state as Decisions' shared `input`, followed by each picture under its name. */
export function decisionsInput(state: unknown, images: JudgeImage[] = []): DecisionsInput {
  const json = typeof state !== 'string' && (plainObject(state) || (Array.isArray(state) && state.length > 0 && state.every(plainObject)))
  const text = typeof state === 'string' ? state : JSON.stringify(state ?? null)
  const statePart: DecisionsPart = json && new TextEncoder().encode(text).length <= DECISIONS_LIMITS.json.bytes && withinJsonLimits(state)
    ? { type: 'input_json', data: state as JsonData }
    : { type: 'input_text', text }
  if (!images.length) return statePart.type === 'input_json' ? [{ role: 'user', content: [statePart] }] : text
  const pictures = images.flatMap((image): DecisionsPart[] => [
    { type: 'input_text', text: `Picture ${image.name}:` },
    { type: 'input_image', image_url: `data:${image.mime};base64,${base64(image.bytes)}` },
  ])
  return [{ role: 'user', content: [statePart, ...pictures] }]
}

/** One System One question as a Decisions question, or why it cannot be one. */
export function decisionQuestion(name: string, question: SystemOneQuestion): DecisionQuestion | { error: string } {
  switch (question.type) {
    case 'noul': {
      const meanings = question.criteria ? `\nTrue means: ${question.criteria.true}\nFalse means: ${question.criteria.false}` : ''
      return { type: 'predicate', name, instructions: `${question.instructions}${meanings}` }
    }
    case 'choice': {
      const choices = Object.entries(question.criteria).map(([value, description]) => description.trim() ? { value, description } : { value })
      const { min, max } = DECISIONS_LIMITS.choices
      if (choices.length < min || choices.length > max) return { error: `Question ${name} has ${choices.length} choices; OpenAI Decisions takes ${min} to ${max}.` }
      return { type: 'choice', name, instructions: question.instructions, choices }
    }
    case 'score': {
      const { min, max } = DECISIONS_LIMITS.levels
      if (question.criteria.length < min || question.criteria.length > max) return { error: `Question ${name} has ${question.criteria.length} levels; OpenAI Decisions takes ${min} to ${max}.` }
      return { type: 'score', name, instructions: question.instructions, levels: question.criteria.map((label) => ({ label })) }
    }
    case 'box':
      return { error: `OpenAI Decisions has no box questions (${name}).` }
  }
}

/** The whole request, or the first reason it cannot be sent. */
export function decisionsRequest(input: { model: string; state: unknown; questions: Record<string, SystemOneQuestion>; images?: JudgeImage[] }): { ok: true; body: DecisionsRequest } | { ok: false; error: string } {
  const entries = Object.entries(input.questions)
  if (!entries.length) return { ok: false, error: 'No questions to ask.' }
  const images = input.images ?? []
  if (images.length) {
    const named = referenceRefusal({ state: input.state, questions: input.questions, images })
    if (named) return { ok: false, error: named }
    for (const image of images) {
      const size = imageSize(image)
      if ('error' in size) return { ok: false, error: size.error }
    }
  }
  if (entries.length > DECISIONS_LIMITS.questions) return { ok: false, error: `${entries.length} questions in one call; OpenAI Decisions takes at most ${DECISIONS_LIMITS.questions}.` }
  const questions: DecisionQuestion[] = []
  for (const [name, question] of entries) {
    const translated = decisionQuestion(name, question)
    if ('error' in translated) return { ok: false, error: translated.error }
    questions.push(translated)
  }
  return { ok: true, body: { model: input.model, input: decisionsInput(input.state, images), questions } }
}

const number = v.number()
const name = v.nullish(v.string())

/** Strict about the fields read, permissive about extras, like the System One schema. */
const answerSchema = v.variant('type', [
  v.looseObject({ type: v.literal('predicate'), name, probability: number }),
  v.looseObject({ type: v.literal('choice'), name, choice: v.union([v.string(), v.boolean()]), confidence: number, probabilities: v.optional(v.unknown()) }),
  v.looseObject({ type: v.literal('score'), name, score: number, confidence: number, probabilities: v.optional(v.unknown()) }),
  v.looseObject({ type: v.literal('refusal'), name }),
])

export const decisionsResponseSchema = v.looseObject({
  model: v.string(),
  answers: v.array(answerSchema),
  usage: v.optional(v.looseObject({ input_tokens: v.optional(number, 0), output_tokens: v.optional(number, 0) }), { input_tokens: 0, output_tokens: 0 }),
})

/** A Decisions reply as System One answers keyed by question id. */
export function decisionsAnswers(body: unknown, questions: Record<string, SystemOneQuestion>): AskSystemOneResult {
  const parsed = v.safeParse(decisionsResponseSchema, body)
  if (!parsed.success) return { ok: false, error: `The judge's reply was not in the expected shape (${parsed.issues[0]?.message ?? 'unknown'}).` }
  const ids = Object.keys(questions)
  const answers: JudgeAnswers = {}
  const refused: string[] = []
  parsed.output.answers.forEach((answer, index) => {
    const id = answer.name ?? ids[index]
    const question = id === undefined ? undefined : questions[id]
    if (!id || !question) return
    if (answer.type === 'refusal') { refused.push(id); return }
    let converted: SystemOneAnswer
    if (answer.type === 'predicate') converted = { type: 'noul', noul: answer.probability }
    else if (answer.type === 'choice') converted = { type: 'choice', choice: String(answer.choice), confidence: answer.confidence, probabilities: answer.probabilities }
    else converted = { type: 'score', score: answer.score, confidence: answer.confidence, legend: question.type === 'score' ? question.criteria : undefined, probabilities: answer.probabilities }
    answers[id] = converted
  })
  if (refused.length) return { ok: false, error: `The judge refused ${refused.length} question(s) (${refused.slice(0, 3).join(', ')}).` }
  const missing = ids.filter((id) => !(id in answers))
  if (missing.length) return { ok: false, error: `The judge left ${missing.length} question(s) unanswered (${missing.slice(0, 3).join(', ')}).` }
  return { ok: true, model: parsed.output.model, answers, usage: { input: parsed.output.usage.input_tokens ?? 0, output: parsed.output.usage.output_tokens ?? 0 } }
}

export async function askDecisions(input: AskSystemOneInput): Promise<AskSystemOneResult> {
  if (!input.provider.trim()) return { ok: false, error: 'No judge endpoint is set.' }
  const request = decisionsRequest(input)
  if (!request.ok) return request
  const reply = await postJudge({ provider: input.provider, path: 'decisions', body: request.body, label: input.label, workspaceId: input.workspaceId, signal: input.signal, timeoutMs: input.timeoutMs })
  if (!reply.ok) return reply
  return decisionsAnswers(reply.body, input.questions)
}
