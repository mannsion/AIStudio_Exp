/**
 * ControlNet for image runs, shared by the app's image runs, the inference dialog and the image agents. An engine that declares `control` in app/catalog runs a request with `control` on its control workflow.
 */

/** What the control image means. `pose`, `depth`, `canny` and `lineart` can be made from a source picture (preprocess). */
export type ControlType = 'pose' | 'depth' | 'canny' | 'lineart' | 'scribble' | 'hed' | 'mlsd' | 'gray'

/** OpenPose-style keypoints (`canvas_width`, `canvas_height`, `people[].pose_keypoints_2d` …), drawn to the control image. */
export type PoseJson = {
  canvas_width: number
  canvas_height: number
  people: { pose_keypoints_2d: number[]; hand_left_keypoints_2d?: number[]; hand_right_keypoints_2d?: number[]; face_keypoints_2d?: number[] }[]
}

/** Where the control picture comes from: a picture the caller already has (by the run's image input name), or a pose. */
export type ControlSource =
  | { kind: 'image'; /** the picture's bytes travel with the run like a source image; `preprocess` turns it into `type` */ preprocess: boolean }
  | { kind: 'pose'; pose: PoseJson }

export type ImageControl = {
  type: ControlType
  /** Krea 2's separate Adhit PoseBridge runtime. */
  poseModel?: 'adhit'
  source: ControlSource
  /** 0–2, default 1. */
  strength: number
  /** Fraction of the steps where control starts and ends (0–1). */
  start: number
  end: number
  /** A second guide acting at the same time (Qwen-Image 2.1 only): always a picture, with its own strength and steps. */
  second?: SecondControl
}

/** The second guide: a picture (made into the control map first when `preprocess`), weighed and timed on its own. */
export type SecondControl = { type: ControlType; preprocess: boolean; strength: number; start: number; end: number }

export const CONTROL_DEFAULTS = { strength: 1, start: 0, end: 1 } as const
