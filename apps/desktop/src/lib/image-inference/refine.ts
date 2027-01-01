import * as v from 'valibot'
import type { AppPolicies } from '../policies/schema'

/**
 * The second pass of an image generation (hires fix): the picture is drawn at its model's own size, enlarged by `scale`
 * and redrawn lightly with the same checkpoint, prompt, LoRAs, sampler and seed at a low denoise (`strength`). An SDXL
 * checkpoint is trained at about 1 MP, so a full-body or wide picture drawn at 1344×768 has a face of a few dozen pixels;
 * the enlarged redraw adds the detail the model could not fit in its own size. The engine declares whether it has one
 * (`ComfyImageEngine.refine`, with its default), a choice sets or turns it off (`RefineChoice`), and the generation
 * workflow runs it through its `refine_*` parameters (`refineParameters`). The size drawn stays the model's own (its
 * native buckets, MiniMax H3's shapes); the picture that comes out is `refinedSize` of it.
 */

/**
 * `latent` enlarges the latent itself; `photo` and `art` decode, enlarge with a 4x upscale model (Image Edit's enhance ones) and
 * encode again. `auto` picks one of the two models from the checkpoint (`resolveUpscaler`): `photo` for a realistic model, `art`
 * otherwise. The art model smooths a photographic face to wax and the photo model muddies line art, so no fixed choice suits both.
 */
export const REFINE_UPSCALERS = ['auto', 'latent', 'photo', 'art'] as const
export type RefineUpscaler = (typeof REFINE_UPSCALERS)[number]

/** The stage of `models/comfyui.json` holding the upscale models (the same ones Image Edit's enhance uses). */
export const UPSCALER_STAGE = 'image-upscale'
/** The upscale model files of the `photo` and `art` choices (both come with the stage). */
export const UPSCALER_FILES = { photo: '4xRealWebPhoto_v4_dat2.safetensors', art: '4xHFA2k_ludvae_realplksr_dysample.safetensors' } as const
/** Diffusion super-resolution (Kandinsky ImageSR 2.0 INT8 ConvRot) stage and workflow. */
export const KANDINSKY_IMAGESR_STAGE = 'kandinsky-imagesr'
export const KANDINSKY_IMAGESR_WORKFLOW = 'kandinsky-imagesr-enhance'
/** Ming-Image 0.2 Design Layer RGBA decomposition stage and workflow. */
export const MING_LAYER_STAGE = 'ming-image-layer'
export const MING_LAYER_WORKFLOW = 'ming-image-layer-decompose'

/** What a second pass does: `steps` null uses the first pass's; `upscaler` `auto` is decided per checkpoint when the run is planned. */
export type RefineSettings = { scale: number; strength: number; upscaler: RefineUpscaler; steps: number | null }

/** A choice for the second pass: explicitly off, or on with its settings (absent or null: the engine's default). */
export type RefineChoice = { mode: 'off' } | ({ mode: 'on' } & RefineSettings)

type Size = { width: number; height: number }

/** The second pass a run makes: the choice, else the engine's declared default; null for no second pass (off, or an engine without one). */
export function resolveRefine(declared: RefineSettings | null | undefined, choice: RefineChoice | null | undefined): RefineSettings | null {
  if (!declared) return null
  if (!choice) return { ...declared }
  if (choice.mode === 'off') return null
  const { scale, strength, upscaler, steps } = choice
  return { scale, strength, upscaler, steps: steps ?? null }
}

/** The choice that makes `settings`: what a dialog draft or a scope stores. */
export const refineChoiceOf = (settings: RefineSettings): RefineChoice => ({ mode: 'on', ...settings })

/** Value schema of a refine choice, bounded by the policies (`images.refine`, `images.steps`); without policies only its shape and sanity are checked. */
export function createRefineChoiceSchema(policies: Pick<AppPolicies, 'images'> | null) {
  const scale = policies?.images.refine.scale ?? { min: 1, max: 8 }
  const strength = policies?.images.refine.strength ?? { min: 0, max: 1 }
  const steps = policies?.images.steps ?? { min: 1, max: Number.MAX_SAFE_INTEGER }
  return v.variant('mode', [
    v.strictObject({ mode: v.literal('off') }),
    v.strictObject({
      mode: v.literal('on'),
      scale: v.pipe(v.number(), v.finite(), v.minValue(scale.min), v.maxValue(scale.max)),
      strength: v.pipe(v.number(), v.finite(), v.minValue(strength.min), v.maxValue(strength.max)),
      upscaler: v.picklist(REFINE_UPSCALERS),
      steps: v.optional(v.nullable(v.pipe(v.number(), v.integer(), v.minValue(steps.min), v.maxValue(steps.max))), null),
    }),
  ])
}

/** What the app knows about a checkpoint that decides its upscaler: the tags of its source page and the model assistant's summary of it. */
export type ModelLook = { tags?: readonly string[] | null; summary?: string | null }

/** Words of a realistic checkpoint (at a word start, so "surrealism" is not one) and their negations ("semi-realistic", "not photorealistic"). */
const REALISTIC = /(?:^|[^a-z])(?:photo[\s-]?real|hyper[\s-]?real|realis|photograph)|^photo$/m
const NOT_REALISTIC = /(?:semi|non|un|anti|not)[\s-]?(?:photo[\s-]?|hyper[\s-]?)?(?:realis|photograph)/g

/** Whether a checkpoint is a realistic one, from its page's tags ("realistic", "photorealistic", "realism", "photography"…) and the profile's summary of it. */
export function looksRealistic(look: ModelLook | null | undefined): boolean {
  if (!look) return false
  const text = [...(look.tags ?? []), look.summary ?? ''].join('\n').toLowerCase().replace(NOT_REALISTIC, ' ')
  return REALISTIC.test(text)
}

/** The checkpoint facts of a resolved engine choice (`ActiveImageEngine`: its catalog tags, else its page's, and the profile). */
export function modelLookOf(active: { model: { tags?: string[]; docs?: { tags: string[] } }; profile?: { summary?: string } | null }): ModelLook {
  return { tags: active.model.tags ?? active.model.docs?.tags ?? null, summary: active.profile?.summary ?? null }
}

/** The one place the upscaler is decided: `auto` is `photo` for a realistic checkpoint and `art` otherwise; the others are as chosen. */
export function resolveUpscaler(upscaler: RefineUpscaler, look: ModelLook | null | undefined): Exclude<RefineUpscaler, 'auto'> {
  return upscaler === 'auto' ? looksRealistic(look) ? 'photo' : 'art' : upscaler
}

const gcd = (a: number, b: number): number => b === 0 ? a : gcd(b, a % b)
const lcm = (a: number, b: number) => (a / gcd(a, b)) * b

/** The most a scale may be off for the exact shape's nearest size to stand in for it (the shapes in between are too far apart on a wide step). */
const SHAPE_TOLERANCE = 0.04

/** The side step of sizes a run is asked for (policies.images.dimensions.multiple), when the caller names none. */
const DEFAULT_MULTIPLE = 16

/**
 * The size a second pass makes of a drawn `size`: ×`scale`, sides in steps of `multiple`. The shape stays exactly the drawn
 * one whenever a size of that exact shape is within a few percent of the scale asked (1344×768 ×1.5 is 2016×1152, ×2 is
 * 2688×1536; 832×1216 ×1.5 is 1248×1824), so a picture made for MiniMax H3's canvas stays in its exact ratio; otherwise each side
 * is rounded to the step on its own.
 */
export function refinedSize(size: Size, scale: number, multiple = DEFAULT_MULTIPLE): Size {
  const divisor = gcd(size.width, size.height)
  const across = size.width / divisor
  const down = size.height / divisor
  // the smallest whole unit that keeps both sides of the exact shape on the step
  const step = lcm(multiple / gcd(across, multiple), multiple / gcd(down, multiple))
  const wanted = (size.width * scale) / across
  const below = Math.floor(wanted / step) * step
  const near = [below, below + step].filter((unit) => unit >= step).sort((a, b) => Math.abs(a - wanted) - Math.abs(b - wanted))[0]
  if (near !== undefined && Math.abs((near * across) / size.width / scale - 1) <= SHAPE_TOLERANCE) return { width: across * near, height: down * near }
  const snap = (value: number) => Math.max(multiple, Math.round((value * scale) / multiple) * multiple)
  return { width: snap(size.width), height: snap(size.height) }
}

/**
 * The size a picture drawn at `size` comes out at: `refinedSize`, refused (with the way out) when a side passes the
 * policy's largest image (`bounds.max`). Without a second pass, the drawn size.
 */
export function outputSize(size: Size, refine: Pick<RefineSettings, 'scale'> | null | undefined, bounds?: { max: number; multiple: number }): Size {
  if (!refine) return size
  const out = refinedSize(size, refine.scale, bounds?.multiple)
  if (bounds && (out.width > bounds.max || out.height > bounds.max)) {
    throw new Error(`A second pass of ×${refine.scale} would make this picture ${out.width}×${out.height}, past the ${bounds.max} pixel limit: draw it smaller or lower the scale in /config → Second pass.`)
  }
  return out
}

/**
 * The workflow parameters of a second pass (`refine_*` of the SDXL generation workflows); `steps` are the first pass's, used
 * when the pass sets none. The upscaler is resolved for the checkpoint (`look`) and recorded as its model file (`refine_model`),
 * so a replay or a variation enlarges with the same one whatever the checkpoint's tags say later.
 */
export function refineParameters(refine: RefineSettings, output: Size, steps: number, look?: ModelLook | null): Record<string, string | number> {
  const upscaler = resolveUpscaler(refine.upscaler, look)
  return {
    refine_scale: refine.scale, refine_width: output.width, refine_height: output.height, refine_strength: refine.strength, refine_steps: refine.steps ?? steps,
    ...(upscaler === 'latent' ? {} : { refine_model: UPSCALER_FILES[upscaler] }),
  }
}

/** The second pass a recorded run's parameters describe (replays and the metadata read it; the upscaler is the one that ran, never `auto`), or null for a run without one. */
export function refineOfParameters(parameters: Record<string, unknown>): { settings: RefineSettings; output: Size } | null {
  const { refine_scale: scale, refine_strength: strength, refine_width: width, refine_height: height, refine_steps: steps, refine_model: model } = parameters
  if (typeof scale !== 'number' || typeof strength !== 'number' || typeof width !== 'number' || typeof height !== 'number') return null
  const upscaler = (Object.entries(UPSCALER_FILES).find(([, file]) => file === model)?.[0] ?? 'latent') as RefineUpscaler
  return { settings: { scale, strength, upscaler, steps: typeof steps === 'number' ? steps : null }, output: { width, height } }
}

/** The stages of `models/comfyui.json` a run's parameters need besides its engine's own: the upscale models of a second pass that uses one. */
export function refineStages(parameters: Record<string, unknown>): string[] {
  return typeof parameters.refine_model === 'string' && parameters.refine_model ? [UPSCALER_STAGE] : []
}

/**
 * A second pass as an agent writes it ("off", "default", "on", or a scale followed by a strength and an upscaler: "1.5", "2 0.4 art"),
 * relative to `current`: what the words do not name stays as it is. `choice` is what to store: null the engine's default
 * (`declared`), which a choice equal to it also is. Bounds are the policies'.
 */
export function parseSecondPass(text: string, declared: RefineSettings | undefined, current: RefineChoice | null | undefined, policies: Pick<AppPolicies, 'images'>): { choice: RefineChoice | null } | { error: string } {
  if (!declared) return { error: 'This engine has no second pass.' }
  const words = text.trim().toLowerCase()
  if (['off', 'none', 'no'].includes(words)) return { choice: { mode: 'off' } }
  if (words === 'default') return { choice: null }
  if (words === 'on' || words === 'yes') return { choice: current?.mode === 'on' ? current : null }
  const next: RefineSettings = resolveRefine(declared, current) ?? { ...declared }
  const numbers: number[] = []
  for (const word of words.split(/[\s,]+/).filter(Boolean)) {
    if ((REFINE_UPSCALERS as readonly string[]).includes(word)) next.upscaler = word as RefineUpscaler
    else if (Number.isFinite(Number(word))) numbers.push(Number(word))
    else return { error: `"${word}" is not part of a second pass: write off, default, or a scale, a strength and an upscaler (${REFINE_UPSCALERS.join(', ')}), like "1.5 0.35 art".` }
  }
  if (numbers.length > 2) return { error: 'A second pass takes a scale and a strength, like "1.5 0.35 art".' }
  const { scale, strength } = policies.images.refine
  if (numbers[0] !== undefined) next.scale = numbers[0]
  if (numbers[1] !== undefined) next.strength = numbers[1]
  if (next.scale < scale.min || next.scale > scale.max) return { error: `The scale is between ${scale.min} and ${scale.max}.` }
  if (next.strength < strength.min || next.strength > strength.max) return { error: `The strength is between ${strength.min} and ${strength.max}.` }
  const same = next.scale === declared.scale && next.strength === declared.strength && next.upscaler === declared.upscaler && next.steps === declared.steps
  return { choice: same ? null : refineChoiceOf(next) }
}

/** A choice in words, for a setup listing ("no second pass", "the engine's second pass", "second pass ×2 · strength 0.4 · art upscaler"). */
export const refineChoiceText = (choice: RefineChoice | null): string => choice === null ? 'the engine\'s second pass' : choice.mode === 'off' ? 'no second pass' : `second pass ${refineLabel(choice)}`

/** How each upscaler is called in words (the dialog's own choices and the agents' guide). */
export const REFINE_UPSCALER_LABELS: Record<RefineUpscaler, string> = { auto: 'automatic upscaler', latent: 'latent upscale', photo: 'photo upscaler', art: 'art upscaler' }

/** An upscaler in words; `auto` with the checkpoint's facts says which one it picks ("photo upscaler, automatic"). */
export function upscalerLabel(upscaler: RefineUpscaler, look?: ModelLook | null): string {
  return upscaler === 'auto' && look ? `${REFINE_UPSCALER_LABELS[resolveUpscaler(upscaler, look)]}, automatic` : REFINE_UPSCALER_LABELS[upscaler]
}

/** A second pass in a few words ("×1.5 · strength 0.35 · art upscaler"). */
export const refineLabel = (refine: RefineSettings, look?: ModelLook | null): string => `×${refine.scale} · strength ${refine.strength} · ${upscalerLabel(refine.upscaler, look)}`
