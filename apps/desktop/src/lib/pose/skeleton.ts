/** The COCO-18 body skeleton in OpenPose order (the one `pose_keypoints_2d` and the ComfyUI pose nodes use). */
export const JOINT_NAMES = [
  'nose', 'neck', 'r_shoulder', 'r_elbow', 'r_wrist', 'l_shoulder', 'l_elbow', 'l_wrist', 'r_hip',
  'r_knee', 'r_ankle', 'l_hip', 'l_knee', 'l_ankle', 'r_eye', 'l_eye', 'r_ear', 'l_ear',
] as const

export type JointName = typeof JOINT_NAMES[number]

export const JOINT_COUNT = JOINT_NAMES.length

/** The joint id of a name (its index in `pose_keypoints_2d`). */
export const jointId = (name: JointName): number => JOINT_NAMES.indexOf(name)

/** "r_shoulder" → "Right shoulder". */
export function jointLabel(id: number): string {
  const name = JOINT_NAMES[id] ?? ''
  const side = name.startsWith('r_') ? 'Right ' : name.startsWith('l_') ? 'Left ' : ''
  const text = (side ? name.slice(2) : name).replace('_', ' ')
  return side + (side ? text : text.charAt(0).toUpperCase() + text.slice(1))
}

/** OpenPose's palette (RGB); joint `i` and bone `i` use entry `i`. */
const PALETTE: readonly [number, number, number][] = [
  [255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0], [0, 255, 85], [0, 255, 170],
  [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255], [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85],
]

const css = ([r, g, b]: readonly [number, number, number]) => `rgb(${r}, ${g}, ${b})`

export const JOINT_COLORS: readonly string[] = PALETTE.map(css)

/** The 17 OpenPose limb pairs (joint ids) in drawing order, each with its standard colour. */
export const BONES: readonly { a: number; b: number; color: string }[] = ([
  [1, 2], [1, 5], [2, 3], [3, 4], [5, 6], [6, 7], [1, 8], [8, 9], [9, 10], [1, 11], [11, 12], [12, 13], [1, 0], [0, 14], [14, 16], [0, 15], [15, 17],
] as const).map(([a, b], i) => ({ a, b, color: css(PALETTE[i]!) }))

/** The joint on the other side of the body (itself for nose and neck). */
export const MIRROR_JOINT: readonly number[] = JOINT_NAMES.map((name) => {
  if (name.startsWith('r_')) return jointId(('l_' + name.slice(2)) as JointName)
  if (name.startsWith('l_')) return jointId(('r_' + name.slice(2)) as JointName)
  return jointId(name)
})

/** The joints a joint hangs from or leads to (used to place a shown joint near them). */
export function neighbours(id: number): number[] {
  const out: number[] = []
  for (const bone of BONES) {
    if (bone.a === id) out.push(bone.b)
    else if (bone.b === id) out.push(bone.a)
  }
  return out
}
