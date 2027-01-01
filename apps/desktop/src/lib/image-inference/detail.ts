import type { AppPolicies } from '../policies/schema'
import { CONTROL_PREPROCESSORS_STAGE } from './control-plan'

/**
 * The detail pass of an image generation, and the detail redraw of a picture already made (ADetailer-style, for an object
 * on the body): one body region (`hips`: waist to upper thighs; `chest`: collarbones to under the bust) is found from the
 * picture's pose (DWPose inside the workflow, `AIStudioBodyRegion` of aistudio_control), cropped, redrawn at a size the model
 * draws well from a prompt of its own (what the crop shows: the object and the skin around it) and blended back. The redraw
 * may hold to lines through the union ControlNet (canny/lineart): `self`, the picture's own lineart, keeps what is drawn and
 * sharpens it; `reference`, the lineart of a reference picture (a front view of the object alone) placed in the region, gives
 * the object its exact shape. The engine declares whether it has one (`ComfyImageEngine.detail`: the redraw workflow and the
 * defaults); a run asks for it per image (`DetailRequest`), and the workflows take it as their `detail_*` parameters. With
 * nobody found in the picture the pass leaves it as it is.
 */

export const DETAIL_REGIONS = ['hips', 'chest'] as const
export type DetailRegion = (typeof DETAIL_REGIONS)[number]

/** What lines hold the redraw: the picture's own, a reference's placed in the region, or none. */
export const DETAIL_CONTROLS = ['self', 'reference', 'none'] as const
export type DetailControl = (typeof DETAIL_CONTROLS)[number]

/** An engine's detail pass (app/catalog `engines[].detail`): the workflow that redraws a region of a picture already made, and the defaults. */
export type EngineDetail = {
  workflow: string
  /** the redraw's denoise: keeping its own lines (or none), and taking a reference's shape, which has to change more */
  strength: number
  referenceStrength: number
  /** the side a crop is redrawn at (guide and maximum size), the crop factor around the region, the blend's width in pixels */
  size: number
  padding: number
  feather: number
  /** the ControlNet's weight, and the share of the steps it acts on from the start */
  controlStrength: number
  controlEnd: number
  /** null: the run's own steps */
  steps: number | null
}

/**
 * A detail pass as a run asks for it: the region and its own prompt, and optionally how much changes and what holds it.
 * `reference`: a reference picture comes with it (the caller sends it as `detail_reference`); `control` left out is then
 * `reference`, else `self`.
 */
export type DetailRequest = { region: DetailRegion; prompt: string; strength?: number; control?: DetailControl; controlStrength?: number; reference?: boolean }

/** The detail pass a run makes: the request over the engine's defaults. */
export type DetailSettings = {
  region: DetailRegion; strength: number; control: DetailControl; controlStrength: number; controlEnd: number
  size: number; padding: number; feather: number; steps: number | null
}

/** What a request may set: the redraw strength and the ControlNet's weight. */
export type DetailBounds = { strength: { min: number; max: number }; controlStrength: { min: number; max: number } }

/** Bounds of what a request may set when the policies give none (`images.detail` replaces them). */
export const DETAIL_BOUNDS: DetailBounds = { strength: { min: 0.1, max: 1 }, controlStrength: { min: 0, max: 1.5 } }

/** The bounds of what a request may set (`images.detail`, else `DETAIL_BOUNDS`). */
export const detailBounds = (policies: Pick<AppPolicies, 'images'> | null): DetailBounds => policies?.images.detail ?? DETAIL_BOUNDS

/** The settings a request runs with on an engine, within `bounds` when given; throws a plain sentence for one it cannot run. */
export function resolveDetail(declared: EngineDetail | undefined, request: DetailRequest, engineLabel: string, bounds?: DetailBounds): DetailSettings {
  if (!declared) throw new Error(`${engineLabel} has no detail pass.`)
  if (!request.prompt.trim()) throw new Error('A detail pass needs its own prompt: what the region shows.')
  const control = request.control ?? (request.reference ? 'reference' : 'self')
  if (control === 'reference' && !request.reference) throw new Error('A detail pass held to a reference needs the reference picture.')
  if (control !== 'reference' && request.reference) throw new Error('A reference picture holds the detail pass to its shape: leave control out or set it to "reference".')
  const strength = request.strength ?? (control === 'reference' ? declared.referenceStrength : declared.strength)
  const controlStrength = request.controlStrength ?? declared.controlStrength
  if (bounds && (strength < bounds.strength.min || strength > bounds.strength.max)) throw new Error(`A detail pass's strength is between ${bounds.strength.min} and ${bounds.strength.max}.`)
  if (bounds && (controlStrength < bounds.controlStrength.min || controlStrength > bounds.controlStrength.max)) throw new Error(`A detail pass's control strength is between ${bounds.controlStrength.min} and ${bounds.controlStrength.max}.`)
  const { size, padding, feather, controlEnd, steps } = declared
  return { region: request.region, strength, control, controlStrength, controlEnd, size, padding, feather, steps }
}

/**
 * The workflow parameters of a detail pass, but its steps (the generation workflows' `detail_steps`, the redraw workflow's
 * `steps`): `prompt` is the composed prompt of the region, `controlModel` the engine's ControlNet (its `control.model`).
 */
export function detailParameters(detail: DetailSettings, prompt: string, controlModel: string | undefined): Record<string, string | number> {
  if (detail.control !== 'none' && !controlModel) throw new Error('This engine has no ControlNet, so its detail pass cannot hold to lines; set control to "none".')
  return {
    detail_region: detail.region, detail_prompt: prompt, detail_strength: detail.strength,
    detail_size: detail.size, detail_padding: detail.padding, detail_feather: detail.feather,
    ...(detail.control !== 'none' ? { detail_control: detail.control, detail_control_model: controlModel!, detail_control_strength: detail.controlStrength, detail_control_end: detail.controlEnd } : {}),
  }
}

/** The stages of `models/comfyui.json` a run's detail pass needs: the pose and lineart annotators, and the engine's ControlNet when it holds to lines. */
export function detailStages(parameters: Record<string, unknown>, controlStage: string | undefined): string[] {
  if (typeof parameters.detail_region !== 'string' || !parameters.detail_region) return []
  const held = typeof parameters.detail_control === 'string' && parameters.detail_control.length > 0
  return [CONTROL_PREPROCESSORS_STAGE, ...(held && controlStage ? [controlStage] : [])]
}
