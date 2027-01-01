import { test } from 'bun:test'
import { addKey, fromH3Pose, JOINT_COUNT, jointId, mirrorPerson, moveKey, newRig, poseAt, PRESETS, presetPerson, removeKey, rigFrames, setJoint, toH3Pose, BONES } from '../../src/lib/pose'
import type { H3PoseRig } from '../../src/lib/video/types'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const near = (a: number, b: number, eps = 1e-3) => Math.abs(a - b) <= eps

const withJoint = (x: number, y: number, hidden = false) => {
  let person = presetPerson('stand')
  person = setJoint(person, jointId('r_wrist'), hidden ? null : { x, y })
  return toH3Pose({ people: [person] }, 640, 480)
}
const wrist = (json: ReturnType<typeof withJoint>, at = 4) => json.people[0]!.pose_keypoints_2d.slice(at * 3, at * 3 + 3)

test('the skeleton has 18 joints and the 17 OpenPose limbs', () => {
  assert(JOINT_COUNT === 18 && BONES.length === 17)
})

test('every preset gives 18 joints, the body shown', () => {
  for (const preset of PRESETS) {
    const person = presetPerson(preset.id)
    assert(person.joints.length === 18 && person.joints.every(Boolean), preset.id)
  }
  assert(PRESETS.length >= 14)
})

test('a preset is placed at a position and scale', () => {
  const person = presetPerson('stand', { at: { x: 0.25, y: 0.5 }, height: 0.5, aspect: 2 })
  const nose = person.joints[0]!, ankle = person.joints[10]!
  assert(near(ankle.y - nose.y, 0.89 * 0.5) && near(nose.x, 0.25))
})

test('the JSON round-trips at a canvas size, hidden joints as score 0', () => {
  let person = presetPerson('wave')
  person = setJoint(person, 3, null)
  const json = toH3Pose({ people: [person] }, 768, 512)
  assert(json.canvas_width === 768 && json.people[0]!.pose_keypoints_2d.length === 54)
  assert(json.people[0]!.pose_keypoints_2d[11] === 0)
  const back = fromH3Pose(json)
  assert(back.people[0]!.joints[3] === null)
  for (let i = 0; i < 18; i++) {
    const a = person.joints[i], b = back.people[0]!.joints[i]
    assert(a ? !!b && near(a.x, b.x) && near(a.y, b.y) : b === null, `joint ${i}`)
  }
})

test('BODY_25 input is read as COCO-18', () => {
  const flat = Array.from({ length: 25 }, (_, i) => [i * 10, i * 5, 1]).flat()
  const person = fromH3Pose({ canvas_width: 1, canvas_height: 1, people: [{ pose_keypoints_2d: flat }] }).people[0]!
  assert(person.joints[8]!.x === 90 && person.joints[17]!.x === 180)
})

test('mirror swaps left and right and flips about the figure', () => {
  const person = presetPerson('point')
  const mirrored = mirrorPerson(person)
  // flipped about the middle of the figure's own box, so it stays where it stands
  const xs = person.joints.flatMap((p) => p ? [p.x] : []), centre = (Math.min(...xs) + Math.max(...xs)) / 2
  const r = person.joints[jointId('r_wrist')]!, l = mirrored.joints[jointId('l_wrist')]!
  assert(near(r.x, 2 * centre - l.x) && near(r.y, l.y))
  const twice = mirrorPerson(mirrored)
  assert(person.joints.every((p, i) => near(p!.x, twice.joints[i]!.x) && near(p!.y, twice.joints[i]!.y)))
})

const rig = (): H3PoseRig => {
  let r = newRig(640, 480)
  r = addKey(r, 0, withJoint(0.2, 0.5)).rig
  r = addKey(r, 2, withJoint(0.6, 0.7)).rig
  return r
}

test('poseAt interpolates linearly between keys and holds outside them', () => {
  const r = rig()
  const mid = wrist(poseAt(r, 1))
  assert(near(mid[0]!, 0.4 * 640, 0.01) && near(mid[1]!, 0.6 * 480, 0.01) && mid[2] === 1)
  assert(near(wrist(poseAt(r, -3))[0]!, 0.2 * 640, 0.01))
  assert(near(wrist(poseAt(r, 9))[0]!, 0.6 * 640, 0.01))
})

test('a joint hidden at either key stays hidden', () => {
  let r = newRig(640, 480)
  r = addKey(r, 0, withJoint(0.2, 0.5)).rig
  r = addKey(r, 2, withJoint(0, 0, true)).rig
  assert(wrist(poseAt(r, 1))[2] === 0)
  assert(wrist(poseAt(r, 0))[2] === 1)
})

test('rigFrames gives one pose per frame at 24 fps', () => {
  const frames = rigFrames(rig(), 49)
  assert(frames.length === 49)
  assert(near(wrist(frames[24]!)[0]!, 0.4 * 640, 0.01))
})

test('keys stay sorted when added, moved and removed', () => {
  let r = rig()
  const added = addKey(r, 1, withJoint(0.3, 0.3))
  assert(added.index === 1 && added.rig.keys.map((k) => k.at).join() === '0,1,2')
  const moved = moveKey(added.rig, 0, 3)
  assert(moved.index === 2 && moved.rig.keys.map((k) => k.at).join() === '1,2,3')
  r = removeKey(moved.rig, 0)
  assert(r.keys.map((k) => k.at).join() === '2,3')
})
