import type { ImageEngine } from '../engines'
import { CONTROL_DEFAULTS, type ControlType, type ImageControl } from './control'

/**
 * ImageControl → the engine's control workflow and its parameters. The workflow contract: the engine's
 * generate (or edit) parameters plus `control_model`, `control_strength`, `control_start`, `control_end`, `pose_json`
 * (a pose), at most one `pre_*` flag (preprocess the picture) and the engine's per-type parameters (`typeParams`:
 * SDXL's union mode, Krea 2's pose model). The picture itself (`control_image`) travels with the run like a source image; callers add it.
 */

/** The `models/comfyui.json` stage of the control preprocessors (pose, depth, lineart …) every control engine shares. */
export const CONTROL_PREPROCESSORS_STAGE = 'control'


/** The control types a source picture can be turned into (`pre_<type>` of the control workflows). */
const PREPROCESSED: readonly ControlType[] = ['pose', 'depth', 'canny', 'lineart']

/**
 * Recorded with a run's parameters, never sent to the workflow: the session image the control picture is, and the one a
 * detail pass's reference is (detail.ts; it travels as `detail_reference`).
 */
export const CONTROL_NOTE_KEYS = ['control_source', 'detail_source'] as const

/** The parameters a workflow receives: everything but the control notes. */
export function withoutControlNotes<T extends Record<string, unknown>>(parameters: T): T {
  const kept = { ...parameters }
  for (const key of CONTROL_NOTE_KEYS) delete kept[key]
  return kept
}

/** Only the control notes, to record next to the parameters a finished run reports. */
export function controlNotes(parameters: Record<string, unknown>): Record<string, string> {
  return Object.fromEntries(CONTROL_NOTE_KEYS.flatMap((key) => typeof parameters[key] === 'string' ? [[key, parameters[key] as string]] : []))
}

/** The control workflows that take a second control picture (`control_image_2` and its `_2` parameters). */
const SECOND_CONTROL_WORKFLOWS: readonly string[] = ['qwen-image-control', 'qwen-image-edit-control']

/** Refuses a control the engine cannot run; returns the engine's control declaration. */
function checkControl(engine: ImageEngine, control: ImageControl) {
  if (control.poseModel === 'adhit' && (engine.id !== 'krea2' || control.type !== 'pose')) throw new Error('Adhit pose control requires Krea 2 and a pose.')
  if (control.poseModel === 'adhit' && control.strength < 0.01) throw new Error('Adhit pose strength must be at least 0.01.')
  const declared = engine.control
  if (!declared) throw new Error(`${engine.label} has no ControlNet; generate or edit without control.`)
  if (!declared.types.includes(control.type)) throw new Error(`${engine.label} does not support ${control.type} control; it supports ${declared.types.join(', ')}.`)
  if (!(control.strength >= 0 && control.strength <= 2)) throw new Error('Control strength is between 0 and 2.')
  if (!(control.start >= 0 && control.end <= 1 && control.start < control.end)) throw new Error('Control start and end are fractions of the steps (0–1), start before end.')
  const second = control.second
  if (second) {
    if (!SECOND_CONTROL_WORKFLOWS.includes(declared.workflow) && !SECOND_CONTROL_WORKFLOWS.includes(declared.editWorkflow ?? '')) throw new Error(`${engine.label} takes one ControlNet guide; a second one is not supported.`)
    if (!declared.types.includes(second.type)) throw new Error(`${engine.label} does not support ${second.type} control; it supports ${declared.types.join(', ')}.`)
    if (!(second.strength >= 0 && second.strength <= 2)) throw new Error('The second control strength is between 0 and 2.')
    if (!(second.start >= 0 && second.end <= 1 && second.start < second.end)) throw new Error('The second control start and end are fractions of the steps (0–1), start before end.')
    if (second.preprocess && !PREPROCESSED.includes(second.type)) throw new Error(`A ${second.type} control picture cannot be made from a source picture; pass it ready-made (preprocess off).`)
  }
  if (control.source.kind === 'pose' && control.type !== 'pose') throw new Error('A pose source is for the pose control type.')
  if (control.source.kind === 'image' && control.source.preprocess && !PREPROCESSED.includes(control.type)) throw new Error(`A ${control.type} control picture cannot be made from a source picture; pass it ready-made (preprocess off).`)
  return declared
}

/** The control workflow a request runs: the engine's generate or edit one. */
export function controlWorkflow(engine: ImageEngine, control: ImageControl, edit: boolean): string {
  const declared = checkControl(engine, control)
  if (!edit) return control.poseModel === 'adhit' ? 'krea2-pose' : declared.workflow
  if (!declared.editWorkflow) throw new Error(`${engine.label} edits take no ControlNet; only its generations do.`)
  return declared.editWorkflow
}

/** The workflow parameters a control adds (`control_image`, the picture's bytes, is added by the caller). */
export function controlParameters(engine: ImageEngine, control: ImageControl): Record<string, string | number | boolean> {
  const declared = checkControl(engine, control)
  return {
    control_model: declared.model,
    control_strength: control.strength ?? CONTROL_DEFAULTS.strength,
    control_start: control.start ?? CONTROL_DEFAULTS.start,
    control_end: control.end ?? CONTROL_DEFAULTS.end,
    // per-type workflow parameters the engine declares (a union ControlNet's mode, another control model and its flags)
    ...declared.typeParams?.[control.type],
    ...(control.source.kind === 'pose' ? { pose_json: JSON.stringify(control.source.pose) } : {}),
    ...(control.source.kind === 'image' && control.source.preprocess ? { [`pre_${control.type}`]: true } : {}),
    // the second guide's picture (`control_image_2`) travels like the first and is added by the caller
    ...(control.second ? {
      control_strength_2: control.second.strength ?? CONTROL_DEFAULTS.strength,
      control_start_2: control.second.start ?? CONTROL_DEFAULTS.start,
      control_end_2: control.second.end ?? CONTROL_DEFAULTS.end,
      ...(control.second.preprocess ? { [`pre_${control.second.type}_2`]: true } : {}),
    } : {}),
  }
}

/** Whether a request's control brings its own picture (a source picture) rather than drawing a pose. */
export const controlNeedsPicture = (control: ImageControl) => control.source.kind === 'image'
