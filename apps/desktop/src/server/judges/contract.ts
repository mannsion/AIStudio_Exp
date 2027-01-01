import * as v from 'valibot'

/**
 * The System One wire types (TypeSafe/Jev and anything that speaks the same shape), shared by every judge caller.
 * Kept to exactly what the documented API carries; nothing here is invented.
 */

/**
 * Every question carries `instructions` — the question put to the model — and most carry `criteria`, which is shaped by the type:
 * a map of option to description for a choice, an ordered list of levels for a score, and an optional `{ true, false }` pair for a
 * noul saying what a yes and a no mean. Verified against docs.typesafe.ai/primitives (2026-10-24) after the server rejected an
 * earlier guess with "Noul question must have criteria or instructions".
 *
 * `box` (docs.typesafe.ai/primitives/box, read 2026-10-29) takes only `instructions` ("Box takes no `criteria`") and needs an
 * image in the request, the `TypeSafe-Danger-Zone-Images: true` header and Jev 1.14; `jev-latest` is never sent with one.
 */
export type SystemOneQuestion =
  | { type: 'choice'; instructions: string; criteria: Record<string, string> }
  | { type: 'score'; instructions: string; criteria: string[] }
  | { type: 'noul'; instructions: string; criteria?: { true: string; false: string } }
  | { type: 'box'; instructions: string }

export type SystemOneAnswer =
  | { type: 'choice'; choice: string; confidence: number; probabilities: unknown }
  | { type: 'score'; score: number; confidence: number; legend: unknown; probabilities: unknown }
  | { type: 'noul'; noul: number }
  | { type: 'box'; box: SystemOneBox; confidence: number }

/** A box's four edges as fractions of the image's width (`left`, `right`) and height (`top`, `bottom`) from its top-left corner. */
export type SystemOneBox = { top: number; bottom: number; left: number; right: number }

/**
 * One picture in a request's `assets`, keyed by the reference string written where it belongs in the state, instructions or
 * criteria (docs.typesafe.ai/images). `part` names its multipart file part; `data_base64` + `format` carry it inline instead.
 */
export type SystemOneAsset = { type: 'image'; part?: string; format?: 'png' | 'jpg'; data_base64?: string }

export type SystemOneRequest = {
  model: string
  state: unknown
  assets?: Record<string, SystemOneAsset>
  questions: Record<string, SystemOneQuestion>
}

export type SystemOneResponse = {
  model: string
  answers: Record<string, SystemOneAnswer>
  usage: { input_tokens: number; output_tokens: number }
}

/** A question with the id its answer comes back under and the judge role it belongs to. */
export type JudgeQuestion = { id: string; role: string; question: SystemOneQuestion }

export type JudgeAnswers = Record<string, SystemOneAnswer>

const number = v.number()
const fraction = v.pipe(v.number(), v.minValue(0), v.maxValue(1))

/** The documented box: four fractions with `left < right` and `top < bottom`, and a confidence from 0 to 1. */
const boxSchema = v.pipe(
  v.looseObject({ top: fraction, bottom: fraction, left: fraction, right: fraction }),
  v.check((box) => box.left < box.right && box.top < box.bottom, 'A box needs left < right and top < bottom.'),
)

/**
 * Strict about the fields the engine reads, permissive about extras: the API is early access and may add fields,
 * and rejecting a response for a new key would turn a harmless change into a dead judge. `looseObject` keeps extras.
 */
const answerSchema = v.variant('type', [
  v.looseObject({ type: v.literal('choice'), choice: v.string(), confidence: number, probabilities: v.optional(v.unknown()) }),
  v.looseObject({ type: v.literal('score'), score: number, confidence: number, legend: v.optional(v.unknown()), probabilities: v.optional(v.unknown()) }),
  v.looseObject({ type: v.literal('noul'), noul: number }),
  v.looseObject({ type: v.literal('box'), box: boxSchema, confidence: fraction }),
])

export const systemOneResponseSchema = v.looseObject({
  model: v.string(),
  answers: v.record(v.string(), answerSchema),
  // the API names these `input_tokens` / `output_tokens`
  usage: v.optional(v.looseObject({ input_tokens: v.optional(number, 0), output_tokens: v.optional(number, 0) }), { input_tokens: 0, output_tokens: 0 }),
})
