import * as v from 'valibot'
import type { AppPolicies } from '../policies/schema'

/**
 * The face pass of an image generation (ADetailer-style): a detector finds every face in the finished picture and each is
 * cropped with some of its surroundings, redrawn at a size the model draws well and blended back, at a low denoise, with the
 * same checkpoint, LoRAs, prompt, sampler and seed. A face of a few dozen pixels in a full-body or wide picture gets the
 * resolution the model could not give it in its own size, which is where waxy or misshapen faces come from. The engine declares
 * whether it has one (`ComfyImageEngine.face`, with its default), a choice sets or turns it off (`FaceChoice`), and the
 * generation workflow runs it through its `face_*` parameters (`faceParameters`) after the second pass, or after the first pass
 * when there is none. The picture's size is unchanged.
 */

/** The stage of `models/comfyui.json` holding the detector (Bingsu's ADetailer face model). */
export const FACE_STAGE = 'face-detail'
/** The detector as Impact Subpack's UltralyticsDetectorProvider names it (the file sits in ComfyUI's `ultralytics/bbox` folder). */
export const FACE_MODEL = 'bbox/face_yolov8m.pt'

/**
 * What a face pass does. `strength` is the redraw's denoise, `size` the side the face's crop is redrawn at (the checkpoint's own,
 * 1024 for SDXL; a face already larger is left alone), `padding` how many faces wide the crop is (Impact's crop_factor: the
 * surroundings the redraw sees), `threshold` the detector's least confidence, `feather` the blend's width in pixels, `steps` null
 * the first pass's.
 */
export type FaceSettings = { strength: number; size: number; padding: number; threshold: number; feather: number; steps: number | null }

/** A choice for the face pass: explicitly off, or on with its settings (absent or null: the engine's default). */
export type FaceChoice = { mode: 'off' } | ({ mode: 'on' } & FaceSettings)

/** The face pass a run makes: the choice, else the engine's declared default; null for none (off, or an engine without one). */
export function resolveFace(declared: FaceSettings | null | undefined, choice: FaceChoice | null | undefined): FaceSettings | null {
  if (!declared) return null
  if (!choice) return { ...declared }
  if (choice.mode === 'off') return null
  const { strength, size, padding, threshold, feather, steps } = choice
  return { strength, size, padding, threshold, feather, steps: steps ?? null }
}

/** The choice that makes `settings`: what a dialog draft or a scope stores. */
export const faceChoiceOf = (settings: FaceSettings): FaceChoice => ({ mode: 'on', ...settings })

/** The side of a redraw is a multiple of this (the workflow's `face_size`). */
export const FACE_SIZE_STEP = 8

/** Bounds when no policies are given (only the shape and sanity are checked); the policies' `images.face` replace them. */
const BOUNDS = { strength: { min: 0, max: 1 }, size: { min: 256, max: 2048 }, padding: { min: 1, max: 10 }, threshold: { min: 0, max: 1 }, feather: { min: 0, max: 100 } }

/** Value schema of a face choice, bounded by the policies (`images.face`, `images.steps`). */
export function createFaceChoiceSchema(policies: Pick<AppPolicies, 'images'> | null) {
  const bounds = policies?.images.face ?? BOUNDS
  const steps = policies?.images.steps ?? { min: 1, max: Number.MAX_SAFE_INTEGER }
  const within = (range: { min: number; max: number }) => v.pipe(v.number(), v.finite(), v.minValue(range.min), v.maxValue(range.max))
  return v.variant('mode', [
    v.strictObject({ mode: v.literal('off') }),
    v.strictObject({
      mode: v.literal('on'),
      strength: within(bounds.strength),
      size: v.pipe(v.number(), v.integer(), v.minValue(bounds.size.min), v.maxValue(bounds.size.max), v.check((value) => value % FACE_SIZE_STEP === 0, `The redraw size is a multiple of ${FACE_SIZE_STEP}.`)),
      padding: within(bounds.padding),
      threshold: within(bounds.threshold),
      feather: v.pipe(v.number(), v.integer(), v.minValue(bounds.feather.min), v.maxValue(bounds.feather.max)),
      steps: v.optional(v.nullable(v.pipe(v.number(), v.integer(), v.minValue(steps.min), v.maxValue(steps.max))), null),
    }),
  ])
}

/** The workflow parameters of a face pass (`face_*` of the SDXL generation workflows); `steps` are the first pass's, used when the pass sets none. */
export function faceParameters(face: FaceSettings, steps: number): Record<string, string | number> {
  return {
    face_model: FACE_MODEL, face_strength: face.strength, face_size: face.size, face_steps: face.steps ?? steps,
    face_padding: face.padding, face_threshold: face.threshold, face_feather: face.feather,
  }
}

/** The face pass a recorded run's parameters describe (replays and the metadata read it), or null for a run without one. */
export function faceOfParameters(parameters: Record<string, unknown>): FaceSettings | null {
  const { face_model: model, face_strength: strength, face_size: size, face_steps: steps, face_padding: padding, face_threshold: threshold, face_feather: feather } = parameters
  if (typeof model !== 'string' || !model || typeof strength !== 'number' || typeof size !== 'number') return null
  return {
    strength, size, steps: typeof steps === 'number' ? steps : null,
    padding: typeof padding === 'number' ? padding : 3, threshold: typeof threshold === 'number' ? threshold : 0.5, feather: typeof feather === 'number' ? feather : 5,
  }
}

/** The stages of `models/comfyui.json` a run's parameters need besides its engine's own: the detector of a face pass. */
export function faceStages(parameters: Record<string, unknown>): string[] {
  return typeof parameters.face_model === 'string' && parameters.face_model ? [FACE_STAGE] : []
}

/**
 * A face pass as an agent writes it ("off", "default", "on", or a strength followed by a redraw size and a padding: "0.35",
 * "0.4 1024", "0.4 1024 2.5"), relative to `current`: what the words do not name stays as it is. `choice` is what to store: null
 * the engine's default (`declared`), which a choice equal to it also is. Bounds are the policies'.
 */
export function parseFacePass(text: string, declared: FaceSettings | undefined, current: FaceChoice | null | undefined, policies: Pick<AppPolicies, 'images'>): { choice: FaceChoice | null } | { error: string } {
  if (!declared) return { error: 'This engine has no face pass.' }
  const words = text.trim().toLowerCase()
  if (['off', 'none', 'no'].includes(words)) return { choice: { mode: 'off' } }
  if (words === 'default') return { choice: null }
  if (words === 'on' || words === 'yes') return { choice: current?.mode === 'on' ? current : null }
  const next: FaceSettings = resolveFace(declared, current) ?? { ...declared }
  const numbers = words.split(/[\s,]+/).filter(Boolean).map(Number)
  if (!numbers.length || numbers.some((number) => !Number.isFinite(number))) return { error: 'Write the face pass as off, default, or a strength, a redraw size and a padding, like "0.4 1024 3".' }
  if (numbers.length > 3) return { error: 'A face pass takes a strength, a redraw size and a padding, like "0.4 1024 3".' }
  const { strength, size, padding } = policies.images.face
  if (numbers[0] !== undefined) next.strength = numbers[0]
  if (numbers[1] !== undefined) next.size = Math.round(numbers[1] / FACE_SIZE_STEP) * FACE_SIZE_STEP
  if (numbers[2] !== undefined) next.padding = numbers[2]
  if (next.strength < strength.min || next.strength > strength.max) return { error: `The strength is between ${strength.min} and ${strength.max}.` }
  if (next.size < size.min || next.size > size.max) return { error: `The redraw size is between ${size.min} and ${size.max}.` }
  if (next.padding < padding.min || next.padding > padding.max) return { error: `The padding is between ${padding.min} and ${padding.max}.` }
  const same = (Object.keys(declared) as (keyof FaceSettings)[]).every((key) => next[key] === declared[key])
  return { choice: same ? null : faceChoiceOf(next) }
}

/** A face pass in a few words ("strength 0.4 · redrawn at 1024 · padding 3"). */
export const faceLabel = (face: FaceSettings): string => `strength ${face.strength} · redrawn at ${face.size} · padding ${face.padding}`

/** A choice in words, for a setup listing ("no face pass", "the engine's face pass", "face pass strength 0.4 · redrawn at 1024 · padding 3"). */
export const faceChoiceText = (choice: FaceChoice | null): string => choice === null ? 'the engine\'s face pass' : choice.mode === 'off' ? 'no face pass' : `face pass ${faceLabel(choice)}`
