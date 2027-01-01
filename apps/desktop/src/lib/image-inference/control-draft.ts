import { CONTROL_DEFAULTS, type ControlType, type ImageControl } from './control'
import { poseJsonSchema } from './control-schema'
import * as v from 'valibot'

/**
 * The Control section's form state (src/components/image-inference/control-section.tsx) and the ImageControl it makes.
 * Off by default; a picture source is preprocessed by default; "Pose (JSON)" takes OpenPose-style keypoints as text.
 */
export type ControlDraft = {
  on: boolean
  type: ControlType
  source: 'image' | 'pose'
  /** the picture a picture source uses: an image of the session, by id */
  pictureId: string
  preprocess: boolean
  poseText: string
  strength: number
  start: number
  end: number
}

export const EMPTY_CONTROL_DRAFT: ControlDraft = { on: false, type: 'pose', source: 'image', pictureId: '', preprocess: true, poseText: '', ...CONTROL_DEFAULTS }

/** The control types a source picture can be turned into. */
export const PREPROCESS_TYPES: readonly ControlType[] = ['pose', 'depth', 'canny', 'lineart']

/** The request's control and the picture it names, or why the form is not ready (a plain sentence); null while the section is off. */
export function controlFromDraft(draft: ControlDraft): { control: ImageControl; pictureId?: string } | { problem: string } | null {
  if (!draft.on) return null
  const steering = { strength: draft.strength, start: draft.start, end: draft.end }
  if (!(draft.start < draft.end)) return { problem: 'Control starts before it ends.' }
  if (draft.source === 'pose') {
    let parsed: unknown
    try { parsed = JSON.parse(draft.poseText) } catch { return { problem: 'The pose is not valid JSON.' } }
    const pose = v.safeParse(poseJsonSchema, parsed)
    if (!pose.success) return { problem: 'The pose needs canvas_width, canvas_height and people[].pose_keypoints_2d.' }
    return { control: { type: 'pose', source: { kind: 'pose', pose: pose.output }, ...steering } }
  }
  if (!draft.pictureId) return { problem: 'Choose the control picture.' }
  if (draft.preprocess && !PREPROCESS_TYPES.includes(draft.type)) return { problem: `A ${draft.type} control picture cannot be made from a picture; turn preprocessing off.` }
  return { control: { type: draft.type, source: { kind: 'image', preprocess: draft.preprocess }, ...steering }, pictureId: draft.pictureId }
}
