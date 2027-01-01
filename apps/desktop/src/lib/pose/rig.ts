import type { H3PoseJson, H3PoseRig } from '../video/types'
import { emptyPerson, fromH3Pose, toH3Pose, type Person, type Pose } from './model'
import { JOINT_COUNT } from './skeleton'

type Key = H3PoseRig['keys'][number]

/** A rig without keys. */
export const newRig = (width: number, height: number): H3PoseRig => ({ width, height, keys: [] })

const sorted = (keys: Key[]): Key[] => [...keys].sort((a, b) => a.at - b.at)

function lerpPerson(a: Person, b: Person, u: number): Person {
  const out = emptyPerson()
  for (let i = 0; i < JOINT_COUNT; i++) {
    const p = a.joints[i], q = b.joints[i]
    out.joints[i] = p && q ? { x: p.x + (q.x - p.x) * u, y: p.y + (q.y - p.y) * u } : null
  }
  return out
}

/** The interpolated pose as the editor model (see `poseAt`). */
export function poseModelAt(rig: H3PoseRig, seconds: number): Pose {
  const keys = sorted(rig.keys)
  if (!keys.length) return { people: [] }
  const first = keys[0]!, last = keys[keys.length - 1]!
  if (seconds <= first.at) return fromH3Pose(first.pose)
  if (seconds >= last.at) return fromH3Pose(last.pose)
  let i = 0
  while (i < keys.length - 2 && keys[i + 1]!.at <= seconds) i++
  const a = keys[i]!, b = keys[i + 1]!
  const u = b.at > a.at ? (seconds - a.at) / (b.at - a.at) : 0
  const pa = fromH3Pose(a.pose), pb = fromH3Pose(b.pose)
  const count = Math.max(pa.people.length, pb.people.length)
  const people: Person[] = []
  for (let n = 0; n < count; n++) {
    const p = pa.people[n], q = pb.people[n]
    people.push(p && q ? lerpPerson(p, q, u) : (p ?? q)!)
  }
  return { people }
}

/**
 * The rig's pose at a time, at the rig's canvas size: each joint moves in a straight line between the keys around the time, a
 * joint hidden at either key stays hidden, and the first and last poses are held outside the keys. A person missing from one of
 * the two keys is held as the other has it.
 */
export function poseAt(rig: H3PoseRig, seconds: number): H3PoseJson {
  return toH3Pose(poseModelAt(rig, seconds), rig.width, rig.height)
}

/** One pose per frame (`i / fps` seconds) for `frames` frames. */
export function rigFrames(rig: H3PoseRig, frames: number, fps = 24): H3PoseJson[] {
  return Array.from({ length: Math.max(0, Math.floor(frames)) }, (_, i) => poseAt(rig, i / fps))
}

export type RigEdit = { rig: H3PoseRig; /** the edited key's index in the sorted keys */ index: number }

function withKeys(rig: H3PoseRig, keys: Key[], target: Key): RigEdit {
  const ordered = sorted(keys)
  return { rig: { ...rig, keys: ordered }, index: ordered.indexOf(target) }
}

/** A key at a time (a key already there is replaced). */
export function addKey(rig: H3PoseRig, at: number, pose: H3PoseJson): RigEdit {
  const key: Key = { at, pose }
  return withKeys(rig, [...rig.keys.filter((k) => k.at !== at), key], key)
}

/** A key moved to a time (a different key already there is replaced). */
export function moveKey(rig: H3PoseRig, index: number, at: number): RigEdit {
  const key = rig.keys[index]
  if (!key) return { rig, index: -1 }
  const moved: Key = { ...key, at }
  return withKeys(rig, [...rig.keys.filter((k, i) => i !== index && k.at !== at), moved], moved)
}

export function removeKey(rig: H3PoseRig, index: number): H3PoseRig {
  return { ...rig, keys: rig.keys.filter((_, i) => i !== index) }
}

export function setKeyPose(rig: H3PoseRig, index: number, pose: H3PoseJson): H3PoseRig {
  return { ...rig, keys: rig.keys.map((k, i) => (i === index ? { ...k, pose } : k)) }
}
