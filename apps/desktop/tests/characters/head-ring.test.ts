import { readFileSync } from 'node:fs'
import { test } from 'bun:test'
import { deepStrictEqual, equal, ok, throws } from 'node:assert/strict'
import { HEAD_GUIDE_MARGIN, HEAD_SCALE_RANGE, bustMatteArgs, guidesArgs, portraitFrameArgs } from '../../src/plugins/characters/server/gen/args.ts'
import {
  BACK_VIEWS, HEAD_FIT_MIN, HEAD_MAX_STRAY, HEAD_MIN_OVERLAP, eyeCheck, eyesOf, facesSeen, headViewGates, matteViews,
} from '../../src/plugins/characters/server/gen/gates.ts'
import { VIEWS_PARAMS } from '../../src/plugins/characters/server/gen/params.ts'
import { CAMERAS, CAMERA_IDS, DISTANCE, bodyToBustPixel, bustPoint, cameraOf, faceDepth, projectPoint, type BustFrame } from '../../src/plugins/characters/domain/cameras.ts'
import { HEAD_RING_ROLES, fileInfo, hasHeadRing, headRingPath, isRunPath, ringFiles, viewFiles } from '../../src/plugins/characters/domain/files.ts'
import { headRingInputs } from '../../src/plugins/characters/domain/molds.ts'
import { checkParams, knownParams, registerStageParams } from '../../src/plugins/characters/domain/params.ts'

const ROOT = new URL('../../../../', import.meta.url)
const source = (path: string) => readFileSync(new URL(path, ROOT), 'utf8')

/** The body of one Python function (up to the next top-level def). */
function pythonFunction(text: string, name: string): string {
  const start = text.indexOf(`\ndef ${name}(`)
  ok(start >= 0, `def ${name} is missing`)
  const rest = text.slice(start + 1)
  const end = rest.slice(1).search(/\ndef \w+\(/)
  return end < 0 ? rest : rest.slice(0, end + 1)
}
const reads = (code: string, key: string) => new RegExp(`a(?:\\.get\\(|\\[)'${key}'`).test(code)

/** The anime woman's bust as grow_bust measured it (infrastructure/anatomy, bust.json): its similarity, neck and head. */
const YUKI: BustFrame = {
  frame: { alignedScale: 1.1 },
  similarity: { scale: 0.23998164204579256, translation: [0.0003499989146088858, 0.3432558905262473, -0.005241945368195777] },
  measured: { neck: { x: -0.000975159531371774, y: 0.32622626691394735, z: -0.029381821898894895 }, head: { reach: 0.052526390490601566 } },
}

test('head ring: the engine tools read every argument the stage sends, word for word', () => {
  const comfy = source('infrastructure/engines/comfy/run.py')
  deepStrictEqual(portraitFrameArgs(), { guideMargin: HEAD_GUIDE_MARGIN })
  for (const key of Object.keys(portraitFrameArgs())) ok(reads(pythonFunction(comfy, 'portrait_frame'), key), `portrait-frame does not read ${key}`)
  deepStrictEqual(bustMatteArgs(20), { bust: true, guideMargin: 48, sideElevation: 20, scaleRange: [0.85, 1.18] })
  ok(reads(pythonFunction(comfy, 'view_matte'), 'bust'), 'view-matte does not read bust')
  for (const key of ['guideMargin', 'sideElevation', 'scaleRange']) ok(reads(pythonFunction(comfy, 'bust_matte'), key), `the head's matte does not read ${key}`)
  ok(/'portrait-frame': portrait_frame/.test(comfy), 'the comfy engine has no portrait-frame tool')
  deepStrictEqual(HEAD_SCALE_RANGE, [0.85, 1.18])
  // the bust is rendered as the guess is: aligned (its frame kept, x1.1 about the origin) with no front outline sent
  deepStrictEqual(guidesArgs(20), { sideElevation: 20, color: true, background: '#848484', aligned: true })
  ok(/len\(painted\.data\.color_attributes\)/.test(source('infrastructure/engines/blender/tools/guide_views.py')), 'the guide renderer does not draw vertex colours')
})

test('head ring: the setting is on by default, checked, and kept or dropped as the stage has it', () => {
  const spec = VIEWS_PARAMS.find((item) => item.name === 'headRing')
  ok(spec && spec.type === 'boolean' && spec.default === true)
  ok(/ten minutes/.test(spec.help), 'the help says what it costs')
  registerStageParams('views', VIEWS_PARAMS)
  const checked = checkParams('views', {})
  ok(checked.ok && checked.params.headRing === true)
  ok(!checkParams('views', { headRing: 'yes' }).ok)
  const off = checkParams('views', { headRing: false })
  ok(off.ok && off.params.headRing === false)
  deepStrictEqual(knownParams('views', { headRing: false, old: 1 }), { headRing: false })
})

test('head ring: its files have roles of their own, under bust/, and the body\'s stages never read them', () => {
  for (const [name, role, kind] of [
    ['bust.glb', 'bust', 'mesh'], ['bust.json', 'bust-facts', 'data'], ['bust.look.png', 'bust-look', 'image'], ['bust.metrics.json', 'metrics', 'data'],
    ['body.sculpt.glb', 'body-sculpt', 'mesh'], ['bust.sculpt.glb', 'bust-sculpt', 'mesh'], ['bust.raw.glb', 'bust-raw', 'mesh'],
    ['graft.json', 'graft', 'data'], ['graft.look.png', 'graft-look', 'image'], ['graft.metrics.json', 'metrics', 'data'], ['sculpt.glb', 'sculpt', 'mesh'],
  ] as const) deepStrictEqual([fileInfo(name).role, fileInfo(name).kind], [role, kind], name)
  equal(fileInfo('bust.sculpt.glb').layer, null, 'the head\'s sculpt is no layer of its own: the grafted sculpt is the stage\'s')
  equal(headRingPath('views/view00_azim000.png'), 'bust/views/view00_azim000.png')
  ok(isRunPath(headRingPath('drawn/back.try2.png')) && isRunPath(headRingPath('cameras.json')))
  const files = [
    ...CAMERAS.map((camera) => ({ path: `views/${camera.file}`, role: 'view', kind: 'image' as const, view: camera.id })),
    ...CAMERAS.map((camera) => ({ path: headRingPath(`views/${camera.file}`), role: HEAD_RING_ROLES.view, kind: 'image' as const, view: camera.id })),
    ...CAMERAS.map((camera) => ({ path: headRingPath(`references/${camera.file}`), role: HEAD_RING_ROLES.reference, kind: 'image' as const, view: camera.id })),
    { path: 'bust.glb', role: 'bust', kind: 'mesh' as const, view: null }, { path: 'bust.json', role: 'bust-facts', kind: 'data' as const, view: null },
  ]
  // the skeleton, skin and paint read the body's views by role: none of them is a head view
  const rows = CAMERAS.map((camera) => ({ id: camera.id, file: camera.file }))
  ok(viewFiles(rows, files, 'true').every((view) => !view.picture.path.startsWith('bust/')))
  ok(viewFiles(rows, files, 'sculpt').every((view) => !view.picture.path.startsWith('bust/')))
  ok(hasHeadRing(files))
  ok(!hasHeadRing(files.filter((file) => file.role !== 'bust')), 'no bust, no ring')
  ok(!hasHeadRing(files.filter((file) => file.role !== HEAD_RING_ROLES.view)), 'no views, no ring')
  // the head ring as a ring: only its own files, under the body ring's roles
  const head = ringFiles(files, 'head')
  equal(head.length, 20)
  ok(head.every((file) => file.path.startsWith('bust/') && (file.role === 'view' || file.role === 'reference')))
  equal(ringFiles(files, 'body').length, files.length)
})

test('head ring: the sculpt reads the head\'s views by camera, as it reads the body\'s', () => {
  const files = [
    ...CAMERAS.map((camera) => ({ path: `views/${camera.file}`, role: 'view', kind: 'image', view: camera.id })),
    ...CAMERAS.map((camera) => ({ path: headRingPath(`views/${camera.file}`), role: HEAD_RING_ROLES.view, kind: 'image', view: camera.id })),
  ]
  const inputs = headRingInputs(files)
  deepStrictEqual(inputs.map((input) => input.id), [...CAMERA_IDS])
  deepStrictEqual(inputs.map((input) => input.name), CAMERAS.map((camera) => `views/${camera.file}`), 'under the names the engine reads')
  ok(inputs.every((input) => input.path.startsWith('bust/views/')), 'the head\'s pictures, never the body\'s')
  throws(() => headRingInputs(files.filter((file) => !(file.role === HEAD_RING_ROLES.view && file.view === 'back'))), /head ring.*back/)
  throws(() => headRingInputs(files.filter((file) => file.role === 'view')), /head ring/)
})

test('head ring: the views are held to their guides by the head\'s limits, and a face on the back of the head fails', () => {
  ok(HEAD_FIT_MIN < 0.946 && HEAD_MIN_OVERLAP < 0.84 && HEAD_MAX_STRAY > 0.085, 'the limits pass every body the app has made')
  const good = matteViews({ views: CAMERAS.map((camera) => ({ label: camera.id, guideOverlap: 0.92, strayShare: 0.01 })) })
  const clean = { back: 0, backLeft: 0, backRight: 0 }
  const gates = headViewGates(good, clean, { overlap: 0.95 })
  equal(gates.length, 1 + 2 * CAMERAS.length + BACK_VIEWS.length)
  ok(gates.every((gate) => gate.ok && gate.id.startsWith('head.')))
  // a face drawn on the back of the head: a missed check
  ok(!headViewGates(good, { ...clean, backLeft: 1 }, { overlap: 0.95 }).find((gate) => gate.id === 'head.noFace.backLeft')!.ok)
  // a back view vision could not read misses its check: an unread check is never a pass
  ok(!headViewGates(good, { ...clean, back: null }, { overlap: 0.95 }).find((gate) => gate.id === 'head.noFace.back')!.ok)
  ok(!headViewGates(good, {}, { overlap: 0.95 }).find((gate) => gate.id === 'head.noFace.back')!.ok, 'a back view not read at all fails')
  // straying views, by the head's limits (the body's 0.72 would pass this one)
  const stray = matteViews({ views: [{ label: 'left', guideOverlap: 0.79, strayShare: 0.02 }, { label: 'right', guideOverlap: 0.9, strayShare: 0.13 }] })
  const strayGates = headViewGates(stray, clean, { overlap: 0.95 })
  const held = (id: string) => strayGates.find((gate) => gate.id === id)!.ok
  ok(!held('head.overlap.left') && !held('head.stray.right') && !held('head.overlap.back'), 'a view that strays, and one not measured, miss their checks')
  ok(!headViewGates(good, clean, { overlap: 0.8 }).find((gate) => gate.id === 'head.fit')!.ok, 'a portrait fit below the limit fails')
  ok(!headViewGates(good, clean, null).find((gate) => gate.id === 'head.fit')!.ok, 'a portrait not fitted fails')
})

test('head ring: faces and eyes are read from the vision record', () => {
  const face = (left: [number, number] | null, right: [number, number] | null, width = 100) => ({ box: { width }, score: 0.9, eyes: { left, right } })
  equal(facesSeen({ faces: [], people: [] }), 0)
  equal(facesSeen({ faces: [], people: [{ face: null }] }), 0)
  equal(facesSeen({ faces: [], people: [{ face: face([1, 2], null) }] }), 0, 'a face without both eyes is not a face on the back of a head')
  // a face counts on the back of a head only when it is turned toward the camera: its eyes apart as a front or front-quarter face's are
  equal(facesSeen({ faces: [], people: [{ face: face([10, 2], [57, 2]) }] }), 1, 'eyes 0.47 of the face apart: seen from the front')
  equal(facesSeen({ faces: [], people: [{ face: face([10, 2], [45, 2]) }] }), 1, 'a front quarter (0.35)')
  equal(facesSeen({ faces: [], people: [{ face: face([10, 2], [30, 2]) }] }), 0, 'a back quarter shows the cheek\'s edge; the detector names two eyes 0.2 apart')
  equal(facesSeen({ faces: [], people: [{ face: face([10, 2], [20, 2]) }] }), 0, 'from behind (0.1)')
  equal(facesSeen({ faces: [], people: [{ face: { score: 0.9, eyes: { left: [10, 2], right: [57, 2] } } }] }), 0, 'no box, no measure: not counted')
  equal(facesSeen({ faces: [{ score: 0.3, box: { width: 100 }, landmarks: [[10, 2], [57, 2]] }, { score: 0.8, box: { width: 100 }, landmarks: [[10, 2], [57, 2]] }], people: [] }), 1, 'SCRFD: the sure one, turned to the camera')
  equal(facesSeen({ faces: [{ score: 0.8, box: { width: 100 }, landmarks: [[10, 2], [25, 2]] }], people: [] }), 0, 'SCRFD on a profile\'s edge')
  deepStrictEqual(eyesOf({ faces: [], people: [{ face: face([10, 20], [30, 20], 50) }, { face: face([100, 200], [300, 200], 400) }] }), [[100, 200], [300, 200]])
  deepStrictEqual(eyesOf({ faces: [{ score: 0.9, box: { width: 10 }, landmarks: [[1, 2], [3, 4], [5, 6]] }], people: [] }), [[1, 2], [3, 4]])
  equal(eyesOf({ faces: [], people: [{ face: face(null, [3, 4]) }] }), null)
  // the portrait's eyes placed by the fit against the design's: the same eyes, a fit that agrees
  deepStrictEqual(eyeCheck([[100, 100], [200, 100]], [[300, 400], [500, 400]], { scale: 2, shift: [100, 200] }), { apart: 0, span: 1 })
  deepStrictEqual(eyeCheck([[100, 100], [200, 100]], [[300, 420], [500, 420]], { scale: 2, shift: [100, 200] }), { apart: 0.1, span: 1 })
})

test('head ring: the bust\'s cameras see the guess as the engine projects it', () => {
  // the anime woman's neck row in the bust's front guide, as the comfy engine's `_neck_rows` puts it (1164 of 2048)
  const neck = projectPoint(bustPoint(YUKI, [YUKI.measured.neck.x, YUKI.measured.neck.y, YUKI.measured.neck.z]), cameraOf('front')!, 2048)
  ok(Math.abs(neck[1] - 1164) < 1, `${neck[1]}`)
  ok(Math.abs(neck[0] - 1024) < 16, 'the neck stands near the middle line (11 px toward the subject\'s right)')
  // up is up and the subject's left is on the picture's right from the front
  ok(projectPoint([0, 0.1, 0], cameraOf('front')!, 1000)[1] < 500 && projectPoint([0.1, 0, 0], cameraOf('front')!, 1000)[0] > 500)
  ok(projectPoint([0, 0, 0.1], cameraOf('left')!, 1000)[0] < 500, 'the left camera sees the front on the picture\'s left')
  // a point of the face seen by the body's front camera lands where the bust's front camera sees that same point
  const depth = faceDepth(YUKI)
  const point: [number, number, number] = [0.02, 0.38, depth]
  const body = projectPoint(point.map((value) => value * YUKI.frame.alignedScale) as [number, number, number], cameraOf('front')!, 2048)
  const bust = projectPoint(bustPoint(YUKI, point), cameraOf('front')!, 2048)
  const carried = bodyToBustPixel([body[0] - 0.5, body[1] - 0.5], YUKI, depth, 2048)
  ok(Math.hypot(carried[0] - bust[0], carried[1] - bust[1]) < 0.5, `${carried} against ${bust}`)
  ok(DISTANCE > 3)
})
