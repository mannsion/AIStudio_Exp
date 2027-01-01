import type { H3PoseJson } from '../video/types'
import { JOINT_COUNT } from './skeleton'

/** A point in canvas units: 0..1 across and down the picture. */
export type Point = { x: number; y: number }

/** One figure: 18 joints in OpenPose order; null is hidden (score 0 in the JSON). */
export type Person = { joints: (Point | null)[] }

/** The editor's model of a pose. */
export type Pose = { people: Person[] }

export const emptyPerson = (): Person => ({ joints: Array.from({ length: JOINT_COUNT }, () => null) })

export const emptyPose = (): Pose => ({ people: [] })

export const clonePerson = (person: Person): Person => ({ joints: person.joints.map((p) => (p ? { x: p.x, y: p.y } : null)) })

export const clonePose = (pose: Pose): Pose => ({ people: pose.people.map(clonePerson) })

const round = (n: number) => Math.round(n * 1000) / 1000

/** The OpenPose JSON of a pose on a canvas: x, y in pixels, score 1 (shown) or 0 (hidden, at 0, 0). */
export function toH3Pose(pose: Pose, width: number, height: number): H3PoseJson {
  return {
    canvas_width: width,
    canvas_height: height,
    people: pose.people.map((person) => ({
      pose_keypoints_2d: Array.from({ length: JOINT_COUNT }, (_, i) => {
        const p = person.joints[i]
        return p ? [round(p.x * width), round(p.y * height), 1] : [0, 0, 0]
      }).flat(),
    })),
  }
}

/** OpenPose BODY_25 → COCO-18 (the same mapping the server uses). */
const BODY_25_TO_COCO_18 = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]

/** The editor model of an OpenPose JSON (18 or 25 body points; hands and face are not kept). Score above 0 is shown. */
export function fromH3Pose(json: H3PoseJson): Pose {
  const w = json.canvas_width > 0 ? json.canvas_width : 1
  const h = json.canvas_height > 0 ? json.canvas_height : 1
  return {
    people: (json.people ?? []).map((data) => {
      const flat = data.pose_keypoints_2d ?? []
      const count = Math.floor(flat.length / 3)
      const order = count >= 25 ? BODY_25_TO_COCO_18 : Array.from({ length: Math.min(count, JOINT_COUNT) }, (_, i) => i)
      const person = emptyPerson()
      order.forEach((source, joint) => {
        const x = flat[source * 3]!, y = flat[source * 3 + 1]!, score = flat[source * 3 + 2]!
        if (score > 0 && Number.isFinite(x) && Number.isFinite(y)) person.joints[joint] = { x: x / w, y: y / h }
      })
      return person
    }),
  }
}

export type Box = { minX: number; minY: number; maxX: number; maxY: number }

/** The box around a person's shown joints, or null when none is shown. */
export function personBox(person: Person): Box | null {
  let box: Box | null = null
  for (const p of person.joints) {
    if (!p) continue
    box = box ? { minX: Math.min(box.minX, p.x), minY: Math.min(box.minY, p.y), maxX: Math.max(box.maxX, p.x), maxY: Math.max(box.maxY, p.y) } : { minX: p.x, minY: p.y, maxX: p.x, maxY: p.y }
  }
  return box
}

export const shownCount = (person: Person) => person.joints.filter(Boolean).length
