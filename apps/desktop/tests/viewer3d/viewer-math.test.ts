import { test } from 'bun:test'
import {
  clamp01, downloadFraction, fitDistance, floorTravel, FOLLOW_JUMP_M, FOLLOW_TAU_S, FOLLOW_TRAVEL_M, followStep, GROUND_SPEED, groundShift, groundSpeedOf, growHeight, growSchedule, layerSource, occlusionSize, presetDirection, rigTurn,
  shadowReach, splitAt, splitSpans, surfaceCurvature, turnedDirection,
} from '../../src/components/viewer3d/viewer-math.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const near = (a: number, b: number, eps = 1e-9) => Math.abs(a - b) <= eps

test('layerSource splits the file from its node', () => {
  const plain = layerSource('/api/characters/c1/files/flesh/r1/layers.glb?session=abc')
  assert(plain.file === '/api/characters/c1/files/flesh/r1/layers.glb?session=abc' && plain.node === null)
  const node = layerSource('/api/f/layers.glb?session=abc#node=muscles')
  assert(node.file === '/api/f/layers.glb?session=abc' && node.node === 'muscles')
  assert(layerSource('a.glb#node=left%20hand').node === 'left hand')
  assert(layerSource('a.glb#node=').node === null)
  assert(layerSource('a.glb#other=1').node === null)
  // two layers of one file share the same file key
  assert(layerSource('a.glb#node=bones').file === layerSource('a.glb#node=skin').file)
})

test('growSchedule raises each ordered layer in its own share of t', () => {
  const order = ['bones', 'muscles', 'fat', 'skin']
  assert(growSchedule(order, 0).every((step) => step.state === 'hidden' && step.fraction === 0))
  assert(growSchedule(order, 1).every((step) => step.state === 'shown' && step.fraction === 1))
  const mid = growSchedule(order, 0.375)
  assert(mid[0]!.state === 'shown')
  assert(mid[1]!.state === 'growing' && near(mid[1]!.fraction, 0.5))
  assert(mid[2]!.state === 'hidden' && mid[3]!.state === 'hidden')
  // exactly at a boundary the earlier layer is whole and the next has not started
  const edge = growSchedule(order, 0.5)
  assert(edge[1]!.state === 'shown' && edge[2]!.state === 'hidden')
  // out of range is clamped
  assert(growSchedule(order, -2).every((step) => step.state === 'hidden'))
  assert(growSchedule(order, 7).every((step) => step.state === 'shown'))
  assert(growSchedule(order, Number.NaN).every((step) => step.state === 'hidden'))
  assert(growSchedule([], 0.5).length === 0)
})

test('growHeight moves the cut from floor to top', () => {
  assert(growHeight(0, -0.5, 1.5) === -0.5)
  assert(growHeight(1, -0.5, 1.5) === 1.5)
  assert(near(growHeight(0.25, 0, 2), 0.5))
  assert(growHeight(3, 0, 2) === 2)
})

test('fitDistance frames a tall box by height and a wide box by width', () => {
  const fov = 30
  const half = Math.tan(fov * Math.PI / 360)
  // a 1 tall, thin figure on a square view: half height over tan(fov/2), plus its depth
  const tall = fitDistance([0.2, 1, 0.2], fov, 1, 1)
  assert(near(tall, 0.5 / half + 0.1, 1e-9), `tall ${tall}`)
  // the same figure on a narrow view needs more room
  assert(fitDistance([0.2, 1, 0.2], fov, 0.1, 1) > tall)
  // a T pose wider than tall on a square view is framed by its width
  const wide = fitDistance([2, 1, 0.3], fov, 1, 1)
  const horizontal = Math.atan(half * 1)
  assert(near(wide, 1 / Math.tan(horizontal) + 1, 1e-9))
  // the margin scales it
  assert(near(fitDistance([0.2, 1, 0.2], fov, 1, 1.1), tall * 1.1))
  assert(fitDistance([0, 0, 0], fov, 1) > 0)
})

test('presetDirection gives unit vectors with the front on +Z', () => {
  for (const preset of ['front', 'side', 'back', 'threeQuarter'] as const) {
    const [x, y, z] = presetDirection(preset)
    assert(near(Math.hypot(x, y, z), 1, 1e-12), preset)
  }
  assert(presetDirection('front')[2] === 1 && presetDirection('back')[2] === -1 && presetDirection('side')[0] === 1)
  const quarter = presetDirection('threeQuarter')
  assert(quarter[0] > 0 && quarter[1] > 0 && quarter[2] > 0)
})

test('splitAt and downloadFraction stay in range', () => {
  assert(splitAt(150, 100, 200) === 0.25)
  assert(splitAt(0, 100, 200) === 0 && splitAt(900, 100, 200) === 1)
  assert(splitAt(10, 0, 0) === 0.5)
  assert(downloadFraction(50, 100) === 0.45)
  assert(downloadFraction(500, 100) === 0.9)
  assert(downloadFraction(50, 0) === null)
  assert(clamp01(Number.POSITIVE_INFINITY) === 0 && clamp01(0.3) === 0.3)
})

test('splitSpans covers the width once, the left side first', () => {
  const [left, right] = splitSpans(0.25, 800)
  assert(left[0] === 0 && left[1] === 200 && right[0] === 200 && right[1] === 600)
  const [allLeft, none] = splitSpans(3, 801)
  assert(allLeft[1] === 801 && none[0] === 801 && none[1] === 0)
  const [nothing, allRight] = splitSpans(Number.NaN, 640)
  assert(nothing[1] === 0 && allRight[0] === 0 && allRight[1] === 640)
})

test('rigTurn follows the camera around its target and turnedDirection carries the lights with it', () => {
  assert(rigTurn([0, 1, 5], [0, 1, 0]) === 0)
  assert(near(rigTurn([3, 2, 0], [0, 1, 0]), Math.PI / 2))
  assert(near(Math.abs(rigTurn([0, 0, -2], [0, 0, 0])), Math.PI))
  assert(rigTurn([1, 4, 1], [1, 0, 1]) === 0, 'straight above: no turn')
  // the camera's own direction, turned by the camera's turn, points back at the camera
  for (const camera of [[2, 1, 2], [-3, 0.5, 1], [0.5, 0, -4]] as const) {
    const turn = rigTurn([...camera], [0, 0, 0])
    const [x, , z] = turnedDirection([0, 0, 1], turn)
    const length = Math.hypot(camera[0], camera[2])
    assert(near(x, camera[0] / length, 1e-12) && near(z, camera[2] / length, 1e-12), `${camera}`)
  }
  // a key from the upper left of the view stays above and to the camera's left after a quarter turn
  const key = turnedDirection([-0.45, 0.65, 1.3], Math.PI / 2)
  assert(near(Math.hypot(...key), 1, 1e-12) && key[1] > 0 && key[0] > 0 && key[2] > 0)
  assert(turnedDirection([0, 1, 0], 1.3)[1] === 1)
})

test('shadowReach and occlusionSize', () => {
  assert(near(shadowReach([3, 4, 0], 1), 2.5))
  assert(near(shadowReach([0.6, 1.8, 0.4]), Math.hypot(0.6, 1.8, 0.4) / 2 * 1.15))
  assert(shadowReach([0, 0, 0]) > 0)
  // a 2x screen's occlusion is drawn at CSS size; a 1x screen at its own; never past the buffer
  assert(occlusionSize(2000, 1200, 2).join() === '1000,600')
  assert(occlusionSize(1000, 600, 1).join() === '1000,600')
  assert(occlusionSize(1000, 600, 0.5).join() === '1000,600')
  assert(occlusionSize(1000, 600, 1, 0.5).join() === '500,300')
  assert(occlusionSize(3, 1, 2, 0.1).join() === '1,1')
})

test('a walk in place reads its ground speed from the clip and slides the grid within one cell', () => {
  assert(GROUND_SPEED === 'groundSpeed')
  assert(groundSpeedOf({ groundSpeed: 1.3 }) === 1.3)
  assert(groundSpeedOf({ [GROUND_SPEED]: -0.5 }) === -0.5, 'walking backwards')
  for (const none of [undefined, null, 4, 'fast', {}, { groundSpeed: '1.3' }, { groundSpeed: Number.NaN }, { groundSpeed: Number.POSITIVE_INFINITY }]) {
    assert(groundSpeedOf(none) === 0, JSON.stringify(none))
  }
  assert(groundShift(0, 0.5) === 0)
  assert(near(groundShift(1.2, 0.5), 0.2, 1e-12))
  assert(near(groundShift(-0.1, 0.5), 0.4, 1e-12), 'backwards wraps into the cell')
  assert(groundShift(3, 0) === 0 && groundShift(Number.NaN, 0.5) === 0)
  // the grid passes at the clip's speed: one second at 1.3 m/s moves it 1.3 m, seen modulo the cell
  const cell = 0.24
  assert(near(groundShift(1.3 * 1, cell), 1.3 % cell, 1e-12))
})

test('surfaceCurvature is 1/r on a sphere and 0 on a plane', () => {
  // a UV sphere of radius 0.05 with its exact normals
  const r = 0.05, rings = 12, segments = 16
  const positions: number[] = [], normals: number[] = [], index: number[] = []
  for (let i = 0; i <= rings; i++) {
    for (let j = 0; j <= segments; j++) {
      const theta = Math.PI * i / rings, phi = 2 * Math.PI * j / segments
      const n = [Math.sin(theta) * Math.cos(phi), Math.cos(theta), Math.sin(theta) * Math.sin(phi)]
      normals.push(...n); positions.push(...n.map((x) => x * r))
    }
  }
  for (let i = 0; i < rings; i++) {
    for (let j = 0; j < segments; j++) {
      const a = i * (segments + 1) + j, b = a + segments + 1
      index.push(a, b, a + 1, b, b + 1, a + 1)
    }
  }
  const sphere = surfaceCurvature(positions, normals, index)
  for (let v = 0; v < sphere.length; v++) assert(near(sphere[v]!, 1 / r, 1e-3), `vertex ${v}: ${sphere[v]}`)
  // a flat quad, and a vertex on no edge
  const plane = surfaceCurvature([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 5, 5, 5], [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1], [0, 1, 2, 0, 2, 3])
  assert([...plane].every((value) => value === 0) && plane.length === 5)
  // unindexed triangles, and a degenerate edge left out
  const soup = surfaceCurvature([0, 0, 0, 1, 0, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0, 0, 1, 0], null)
  assert(soup.length === 3 && Number.isFinite(soup[0]!) && soup[0]! > 0)
})

test('the camera follows a root that travels over the floor, smoothly, and is carried at once when the root jumps', () => {
  // a track that walks 6 m along z with a little sway in x and a bob in y is a travelling clip; one that sways on the spot is not
  const walk: number[] = []
  const spot: number[] = []
  for (let f = 0; f < 180; f++) { walk.push(0.02 * Math.sin(f / 5), 0.9 + 0.01 * Math.sin(f / 3), (6 * f) / 179); spot.push(0.02 * Math.sin(f / 5), 0.9, 0.03 * Math.sin(f / 7)) }
  assert(near(floorTravel(walk), 6, 0.05) && floorTravel(walk) > FOLLOW_TRAVEL_M)
  assert(floorTravel(spot) < FOLLOW_TRAVEL_M && floorTravel([]) === 0, 'an in-place clip is not followed')
  // frame by frame at 30 fps: the first frame only takes the place, then the camera trails the root by about speed × time constant and never jumps
  let state: { at: [number, number]; raw: [number, number] } | null = null
  let camera = 0
  let biggest = 0
  const speed = 6 / (179 / 30)
  for (let f = 0; f < 180; f++) {
    const next = followStep(state, [walk[f * 3]!, walk[f * 3 + 2]!], 1 / 30)
    state = next.state
    camera += next.step[1]
    biggest = Math.max(biggest, Math.abs(next.step[1]))
    if (f === 0) assert(next.step[0] === 0 && next.step[1] === 0)
  }
  assert(biggest < speed / 30 * 1.6, `no step is larger than the root's own (${biggest})`)
  assert(near(walk[179 * 3 + 2]! - camera, speed * FOLLOW_TAU_S, 0.12), `the camera trails by about speed × tau, not more (${walk[179 * 3 + 2]! - camera})`)
  // the clip comes round: the root is back at the start, and the camera goes with it in one step
  const back = followStep(state, [0, 0], 1 / 30)
  assert(near(back.state.at[1], 0) && Math.abs(back.step[1]) > FOLLOW_JUMP_M, 'carried at once')
  // a root that stands still never moves the camera, and a paused frame (dt 0) moves nothing
  const still = followStep({ at: [1, 2], raw: [1, 2] }, [1, 2], 1 / 30)
  assert(still.step[0] === 0 && still.step[1] === 0)
  const paused = followStep({ at: [0, 0], raw: [0, 0.01] }, [0, 0.02], 0)
  assert(paused.step[1] === 0 && FOLLOW_TAU_S > 0 && FOLLOW_JUMP_M > 0)
})
