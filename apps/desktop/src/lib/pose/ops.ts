import { clonePerson, personBox, type Person, type Point, type Pose } from './model'
import { MIRROR_JOINT, neighbours } from './skeleton'

/** Left and right swapped, the figure flipped about the middle of its box (so it stays where it is). */
export function mirrorPerson(person: Person): Person {
  const box = personBox(person)
  const centre = box ? (box.minX + box.maxX) / 2 : 0.5
  return { joints: person.joints.map((_, i) => { const p = person.joints[MIRROR_JOINT[i]!]; return p ? { x: 2 * centre - p.x, y: p.y } : null }) }
}

export function movePerson(person: Person, dx: number, dy: number): Person {
  return { joints: person.joints.map((p) => (p ? { x: p.x + dx, y: p.y + dy } : null)) }
}

/** Scaled about the middle of the figure's box. */
export function scalePerson(person: Person, factor: number): Person {
  const box = personBox(person)
  if (!box) return clonePerson(person)
  const cx = (box.minX + box.maxX) / 2, cy = (box.minY + box.maxY) / 2
  return { joints: person.joints.map((p) => (p ? { x: cx + (p.x - cx) * factor, y: cy + (p.y - cy) * factor } : null)) }
}

export const addPerson = (pose: Pose, person: Person): Pose => ({ people: [...pose.people, person] })

export const removePerson = (pose: Pose, index: number): Pose => ({ people: pose.people.filter((_, i) => i !== index) })

export const replacePerson = (pose: Pose, index: number, person: Person): Pose => ({ people: pose.people.map((p, i) => (i === index ? person : p)) })

export function setJoint(person: Person, joint: number, point: Point | null): Person {
  return { joints: person.joints.map((p, i) => (i === joint ? point : p)) }
}

export const hideJoint = (person: Person, joint: number): Person => setJoint(person, joint, null)

/** Shows a hidden joint beside the joints it connects to (else at the figure's middle, else the picture's). */
export function showJoint(person: Person, joint: number): Person {
  if (person.joints[joint]) return person
  const near = neighbours(joint).map((i) => person.joints[i]).filter((p): p is Point => !!p)
  const box = personBox(person)
  const base = near.length
    ? { x: near.reduce((s, p) => s + p.x, 0) / near.length, y: near.reduce((s, p) => s + p.y, 0) / near.length }
    : box ? { x: (box.minX + box.maxX) / 2, y: (box.minY + box.maxY) / 2 } : { x: 0.5, y: 0.5 }
  return setJoint(person, joint, { x: base.x + (near.length === 1 ? 0.03 : 0), y: base.y + (near.length === 1 ? 0.03 : 0) })
}

export const clamp01 = (n: number) => Math.min(1, Math.max(0, n))
