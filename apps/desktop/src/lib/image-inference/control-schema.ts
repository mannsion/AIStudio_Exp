import * as v from 'valibot'
import { CONTROL_DEFAULTS, type ControlType, type ImageControl } from './control'

/**
 * Validation of ImageControl (control.ts) for stored requests and for the image agents' `control` tool argument. The
 * argument is a flat shape a model fills easily (`picture` or `pose`, never both); `controlFromArgument` turns it into
 * the ImageControl a run takes, keeping the picture reference the caller resolves to the run's `control_image`.
 */
export const CONTROL_TYPES: readonly ControlType[] = ['pose', 'depth', 'canny', 'lineart', 'scribble', 'hed', 'mlsd', 'gray']

export const controlTypeSchema = v.picklist(CONTROL_TYPES as [ControlType, ...ControlType[]])

const keypoints = v.pipe(v.array(v.pipe(v.number(), v.finite())), v.maxLength(512))

export const poseJsonSchema = v.strictObject({
  canvas_width: v.pipe(v.number(), v.finite(), v.minValue(1)),
  canvas_height: v.pipe(v.number(), v.finite(), v.minValue(1)),
  people: v.pipe(v.array(v.strictObject({
    pose_keypoints_2d: keypoints,
    hand_left_keypoints_2d: v.optional(keypoints), hand_right_keypoints_2d: v.optional(keypoints), face_keypoints_2d: v.optional(keypoints),
  })), v.maxLength(16)),
})

const fraction = v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1))
const strength = v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(2))

/** The fields of an ImageControl as stored with a request (a request that adds its own fields spreads these into its object). */
export const imageControlEntries = {
  type: controlTypeSchema,
  poseModel: v.optional(v.literal('adhit')),
  source: v.variant('kind', [
    v.strictObject({ kind: v.literal('image'), preprocess: v.boolean() }),
    v.strictObject({ kind: v.literal('pose'), pose: poseJsonSchema }),
  ]),
  strength, start: fraction, end: fraction,
}

export const imageControlSchema: v.GenericSchema<ImageControl> = v.strictObject(imageControlEntries)

/** The agents' `control` argument: `picture` (a picture of the tool's own kind of reference) or `pose`. */
export function controlArgumentSchema<P extends v.GenericSchema>(picture: P) {
  return v.strictObject({
    type: controlTypeSchema,
    picture: v.optional(picture),
    pose: v.optional(poseJsonSchema),
    /** turn the picture into the control image (pose, depth, canny, lineart); false: it already is one */
    preprocess: v.optional(v.boolean(), true),
    strength: v.optional(strength, CONTROL_DEFAULTS.strength),
    start: v.optional(fraction, CONTROL_DEFAULTS.start),
    end: v.optional(fraction, CONTROL_DEFAULTS.end),
  })
}

export type ControlArgument<P> = { type: ControlType; picture?: P; pose?: v.InferOutput<typeof poseJsonSchema>; preprocess: boolean; strength: number; start: number; end: number }

/** The ImageControl of an agent's argument and the picture it names (none for a pose); throws a plain sentence when both or neither are given. */
export function controlFromArgument<P>(argument: ControlArgument<P>): { control: ImageControl; picture: P | undefined } {
  if (argument.pose && argument.picture !== undefined) throw new Error('control takes a picture or a pose, not both.')
  if (!argument.pose && argument.picture === undefined) throw new Error('control needs a picture (to preprocess or use as it is) or a pose.')
  const source: ImageControl['source'] = argument.pose ? { kind: 'pose', pose: argument.pose } : { kind: 'image', preprocess: argument.preprocess }
  return { control: { type: argument.type, source, strength: argument.strength, start: argument.start, end: argument.end }, picture: argument.picture }
}
