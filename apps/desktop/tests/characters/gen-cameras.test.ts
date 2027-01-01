import { test } from 'bun:test'
import { deepStrictEqual, equal, ok, throws } from 'node:assert/strict'
import {
  CAMERA_IDS, CAMERAS, DISTANCE, FOV_DEG, FRAME_PAD, VIEW_SIZE, cameraPosition, cameraRecords, cameraToWorld, cameras, focalPixels, viewPath,
} from '../../src/plugins/characters/domain/cameras.ts'
import { pixalInputs, viewSetProblem } from '../../src/plugins/characters/domain/molds.ts'

const near = (a: number, b: number, tolerance = 1e-9) => ok(Math.abs(a - b) <= tolerance, `${a} is not ${b}`)
const nearAll = (a: readonly number[], b: readonly number[], tolerance = 1e-9) => a.forEach((value, index) => near(value, b[index]!, tolerance))

test('the rig is the research file\'s: FOV 20°, distance 3.1192049980163574, the figure at 1/1.1', () => {
  equal(FOV_DEG, 20)
  equal(DISTANCE, 3.1192049980163574)
  equal(FRAME_PAD, 1.1)
  // the frame at the middle of the figure is 1.1 units tall, so a figure about 1 unit tall fills 1/1.1 of it
  near(2 * DISTANCE * Math.tan((FOV_DEG / 2) * Math.PI / 180), FRAME_PAD, 1e-6)
})

test('ten cameras: eight round at eye level, the front diagonals again 20° above, the profiles raised 20°', () => {
  equal(CAMERAS.length, 10)
  deepStrictEqual(CAMERAS.map((camera) => camera.id), [...CAMERA_IDS])
  deepStrictEqual(CAMERAS.map((camera) => camera.azimuthDeg), [0, 90, 180, 270, 45, 135, 225, 315, 45, 315])
  deepStrictEqual(CAMERAS.map((camera) => camera.elevationDeg), [0, 20, 0, 20, 0, 0, 0, 0, 20, 20])
  deepStrictEqual(CAMERAS.map((camera) => camera.file), [
    'view00_azim000.png', 'view01_azim090.png', 'view02_azim180.png', 'view03_azim270.png', 'view04_azim045.png',
    'view05_azim135.png', 'view06_azim225.png', 'view07_azim315.png', 'view08_azim045_elev020.png', 'view09_azim315_elev020.png',
  ])
  deepStrictEqual(cameras(0).map((camera) => camera.elevationDeg), [0, 0, 0, 0, 0, 0, 0, 0, 20, 20])
  equal(viewPath(CAMERAS[0]!), 'views/view00_azim000.png')
})

test('cameras stand in the generator\'s frame: front +Z, the subject\'s left +X, above is +Y', () => {
  nearAll(cameraPosition({ azimuthDeg: 0, elevationDeg: 0 }), [0, 0, DISTANCE])
  nearAll(cameraPosition({ azimuthDeg: 90, elevationDeg: 0 }), [DISTANCE, 0, 0])
  nearAll(cameraPosition({ azimuthDeg: 180, elevationDeg: 0 }), [0, 0, -DISTANCE])
  nearAll(cameraPosition({ azimuthDeg: 270, elevationDeg: 0 }), [-DISTANCE, 0, 0])
  const high = cameraPosition({ azimuthDeg: 45, elevationDeg: 20 })
  near(high[1], DISTANCE * Math.sin(20 * Math.PI / 180), 1e-6)
  near(Math.hypot(...high), DISTANCE, 1e-6)
})

test('each camera looks at the origin with its right as the paint op reads it, right-handed', () => {
  for (const camera of CAMERAS) {
    const m = cameraToWorld(camera)
    const right = [m[0]![0]!, m[1]![0]!, m[2]![0]!]
    const up = [m[0]![1]!, m[1]![1]!, m[2]![1]!]
    const back = [m[0]![2]!, m[1]![2]!, m[2]![2]!]
    const position = [m[0]![3]!, m[1]![3]!, m[2]![3]!]
    const a = camera.azimuthDeg * Math.PI / 180
    // anatomy/grow/paint_views.py: the image's right is (cos a, 0, −sin a)
    nearAll(right, [Math.cos(a), 0, -Math.sin(a)], 1e-9)
    // it looks down its −Z, which is toward the origin
    nearAll(back.map((value) => value * DISTANCE), position, 1e-6)
    // right × up = back
    nearAll([right[1]! * up[2]! - right[2]! * up[1]!, right[2]! * up[0]! - right[0]! * up[2]!, right[0]! * up[1]! - right[1]! * up[0]!], back, 1e-9)
    ok(up[1]! > 0, `${camera.id}: up points up`)
    deepStrictEqual(m[3], [0, 0, 0, 1])
  }
  const front = cameraToWorld(CAMERAS[0]!)
  nearAll(front.slice(0, 3).map((row) => row.slice(0, 3)).flat(), [1, 0, 0, 0, 1, 0, 0, 0, 1])
})

test('focal length in pixels at 1024 is 2903.7', () => near(focalPixels(1024), 2903.7, 0.05))

test('cameras.json: one row per view made, flat file names, the views\' size', () => {
  const rows = cameraRecords(['back', 'front', 'left', 'right'])
  deepStrictEqual(rows.map((row) => row.id), ['front', 'left', 'back', 'right'])
  deepStrictEqual(rows[1], { id: 'left', file: 'view01_azim090.png', azimuthDeg: 90, elevationDeg: 20, fovDeg: 20, distance: DISTANCE, width: VIEW_SIZE, height: VIEW_SIZE })
  deepStrictEqual(Object.keys(rows[0]!), ['id', 'file', 'azimuthDeg', 'elevationDeg', 'fovDeg', 'distance', 'width', 'height'])
  equal(cameraRecords([...CAMERA_IDS]).length, 10)
})

test('the sculpt reads the views the engine allows, under its own names', () => {
  deepStrictEqual(pixalInputs([...CAMERA_IDS]).map((input) => input.name), CAMERAS.map((camera) => `views/${camera.file}`))
  deepStrictEqual(pixalInputs(['right', 'back', 'left', 'front']).map((input) => input.id), ['front', 'left', 'back', 'right'])
  ok(viewSetProblem(['front', 'left', 'right'])?.includes('back'))
  ok(viewSetProblem(['front', 'left', 'back', 'right', 'frontLeft']))
  ok(viewSetProblem(['front', 'left', 'back', 'right', 'frontLeftHigh', 'frontRightHigh']))
  ok(viewSetProblem(['front', 'left', 'back', 'right', 'frontLeft', 'backLeft', 'backRight', 'frontRight', 'frontLeftHigh']))
  equal(viewSetProblem(['front', 'left', 'back', 'right', 'frontLeft', 'backLeft', 'backRight', 'frontRight']), null)
  throws(() => pixalInputs(['front']))
})
