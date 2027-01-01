import { test } from 'bun:test'
import { fileInfo } from '../../src/plugins/characters/domain/files.ts'
import { decodePart, meshGlb } from '../../src/plugins/characters/domain/live-part.ts'
import { missedChecks, missedWords, parseMetrics } from '../../src/plugins/characters/domain/metrics.ts'
import { checkParams, knownParams, opParams, registerStageParams, stageParams } from '../../src/plugins/characters/domain/params.ts'

function assert(value: unknown, message: string): asserts value { if (!value) throw new Error(message) }
function equal<T>(actual: T, expected: T, message: string) {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) throw new Error(`${message}: ${JSON.stringify(actual)} !== ${JSON.stringify(expected)}`)
}

test('params: defaults fill in, bounds and types are checked, unknown names are refused, the op gets its own names', () => {
  const skin = checkParams('skin', {})
  assert(skin.ok, 'valid')
  equal(skin.params, { detail: true }, 'defaults fill in')
  equal(opParams('skin', skin.params), { detail: true }, 'op names')
  const flesh = checkParams('flesh', { bodyFat: 0.2, fairness: 0.8 })
  assert(flesh.ok, 'flesh valid')
  equal(flesh.params, { fairness: 0.8, symmetry: 0.5, bodyFat: 0.2, muscle: 0.5 }, 'the boundary\'s settings are the flesh stage\'s, defaults fill in')
  equal(opParams('flesh', flesh.params), { fairness: 0.8, symmetry: 0.5, bodyFat: 0.2, muscle: 0.5 }, 'the op\'s own names')
  const bad = checkParams('flesh', { fairness: 2, muscle: 'yes', extra: 1 })
  assert(!bad.ok, 'invalid')
  equal(bad.errors.length, 3, 'three problems')
  assert(!checkParams('skin', { fairness: 0.5 }).ok, 'the skin no longer has the boundary\'s smoothness')
  const paint = checkParams('paint', { tone: '#AABBCC' })
  assert(paint.ok && paint.params.tone === '#aabbcc', 'a colour is kept lower case')
  assert(!checkParams('rig', { irisColor: 'blue' }).ok, 'a colour must be #rrggbb')
  const rig = checkParams('rig', {})
  assert(rig.ok, 'rig defaults')
  equal(rig.params.irisColor, '', 'the automatic colour defaults to empty')
  assert(!('hairColor' in rig.params) && !checkParams('rig', { hairColor: '#112233' }).ok, 'the rig has no hair colour of its own: the hair brings its colours')
  equal(opParams('rig', rig.params), { clips: true }, 'an empty automatic colour is not sent')
  const stale = { hairColor: '#112233', clips: false }
  equal(knownParams('rig', stale), { clips: false }, 'a remembered setting the stage no longer has is left out')
  assert(checkParams('rig', knownParams('rig', stale)).ok, 'what is left is a run the runner takes')
  const current = { clips: false }
  assert(knownParams('rig', current) === current, 'settings the stage has are handed back as they are')
  const set = checkParams('rig', { irisColor: '#112233' })
  assert(set.ok && opParams('rig', set.params).irisColor === '#112233', 'a set colour is sent')
  assert(!checkParams('paint', { tone: '' }).ok, 'a colour that is not automatic cannot be empty')
  const painted = checkParams('paint', { delight: 0.3 })
  assert(painted.ok, 'delight is a paint setting')
  equal(opParams('paint', painted.params), { tone: '#d2a68c', hairTone: '#3b2a20', delight: 0.3 }, 'paint sends tone, hairTone and delight')
  assert(!checkParams('paint', { delight: 2 }).ok, 'delight is 0 to 1')
  const prevDesign = stageParams('design')
  const prevViews = stageParams('views')
  try {
    registerStageParams('design', [])
    equal(checkParams('design', {}), { ok: true, params: {} }, 'a stage with no settings takes none')
    registerStageParams('views', [{ name: 'seed', type: 'number', default: 1, min: 0, max: 9, label: 'Seed', help: 'The seed.' }])
    equal(stageParams('views').map((spec) => spec.name), ['seed'], 'a generation stage registers its own')
  } finally {
    registerStageParams('design', prevDesign)
    registerStageParams('views', prevViews)
  }
  let refused = false
  try { registerStageParams('skin', []) } catch { refused = true }
  assert(refused, 'a grow stage\'s settings are not replaced')
})

test('metrics: rows are read structurally, a gate whose numbers break its limit fails, and the failure is said in words', () => {
  const parsed = parseMetrics({
    metrics: [{ id: 'mean', label: 'Mean deviation', value: 1.2, unit: 'mm', group: 'Skin' }, { id: 'bad', value: 'x' }],
    gates: [
      { id: 'p95', label: 'Deviation (95th)', ok: true, value: 5, limit: 4, unit: 'mm', comparison: '<=', hint: 'Check the mold.' },
      { id: 'fingers', label: 'Fingers a side', ok: true, value: 5, limit: 5, unit: '', comparison: '>=', hint: '' },
      { id: 'broken', ok: true },
    ],
  }, 'skin.metrics.json')
  equal(parsed.metrics.map((metric) => metric.id), ['mean'], 'the good measurement')
  equal(parsed.gates.map((gate) => [gate.id, gate.ok]), [['p95', false], ['fingers', true]], 'checked against their numbers')
  equal(parsed.problems.length, 2, 'two rows that are not ones')
  equal(missedChecks(parsed.gates), 1, 'one check missed')
  equal(missedWords(parsed.gates), '1 check missed', 'in words')
  equal(missedWords([parsed.gates[0]!, { ...parsed.gates[0]!, id: 'again' }]), '2 checks missed')
  equal(missedWords(parsed.gates.filter((gate) => gate.ok)), null, 'nothing missed')
  equal(parseMetrics(null).problems.length, 1, 'not an object')
})

test('files: every output of the design table has its role, kind and layer', () => {
  const table: [string, string, string, string | null][] = [
    ['mold.glb', 'mold', 'mesh', 'mold'], ['skeleton.glb', 'skeleton', 'mesh', 'skeleton'], ['skin.glb', 'skin', 'mesh', 'skin'],
    ['skin.hi.glb', 'skin-detail', 'mesh', 'skin'], ['skin.deviation.glb', 'deviation', 'mesh', 'skin'], ['skin.trust.glb', 'trust', 'mesh', 'skin'],
    ['skin.fine.glb', 'skin-fine-mesh', 'mesh', 'skin'], ['skin.fine.npz', 'skin-fine', 'data', null], ['skin.normal.png', 'skin-normal', 'image', null], ['skin.npz', 'skin-data', 'data', null],
    ['bones.glb', 'bones', 'mesh', 'bones'], ['muscles.glb', 'muscles', 'mesh', 'muscles'], ['fat.glb', 'fat', 'mesh', 'fat'],
    ['layers.glb', 'layers', 'mesh', null], ['painted.glb', 'painted', 'mesh', 'paint'], ['character.glb', 'character', 'mesh', 'character'],
    ['hair.glb', 'hair', 'mesh', 'hair'], ['hair.painted.glb', 'hair-painted', 'mesh', 'hair'], ['raw.glb', 'raw', 'mesh', null], ['sculpt.glb', 'sculpt', 'mesh', 'mold'],
    ['eyes.json', 'eyes', 'data', null], ['look.png', 'look', 'image', null], ['skin.metrics.json', 'metrics', 'data', null], ['fit.json', 'fit', 'data', null], ['other.bin', 'other', 'data', null],
  ]
  for (const [name, role, kind, layer] of table) equal([fileInfo(name).role, fileInfo(name).kind, fileInfo(name).layer], [role, kind, layer], name)
})

test('a live part becomes a valid one-mesh GLB', () => {
  const header = new TextEncoder().encode(JSON.stringify({ seq: 3, layer: 'skin', name: 'skin', vertices: 3, faces: 1, replaces: null }))
  const padded = header.byteLength + ((4 - ((4 + header.byteLength) % 4)) % 4)
  const data = new Uint8Array(4 + padded + 36 + 12)
  const view = new DataView(data.buffer)
  view.setUint32(0, padded, true)
  data.set(header, 4)
  data.fill(0x20, 4 + header.byteLength, 4 + padded)
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0])
  data.set(new Uint8Array(positions.buffer), 4 + padded)
  data.set(new Uint8Array(new Uint32Array([0, 1, 2]).buffer), 4 + padded + 36)
  const part = decodePart(data)
  equal([part.seq, part.layer, part.name, [...part.positions], [...part.indices]], [3, 'skin', 'skin', [...positions], [0, 1, 2]], 'decoded')
  const glb = meshGlb(part.name, part.positions, part.indices)
  const glbView = new DataView(glb.buffer)
  equal(glbView.getUint32(0, true), 0x46546c67, 'magic')
  equal(glbView.getUint32(8, true), glb.byteLength, 'length')
  const jsonLength = glbView.getUint32(12, true)
  const json = JSON.parse(new TextDecoder().decode(glb.subarray(20, 20 + jsonLength)))
  equal(json.accessors[0].max, [1, 1, 0], 'bounds')
  equal(glbView.getUint32(20 + jsonLength, true), 48, 'binary chunk length')
  let refused = false
  try { decodePart(data.subarray(0, data.byteLength - 4)) } catch { refused = true }
  assert(refused, 'a short part is refused')
})

test('blockedBy: what reads a failed stage, directly or through a stage between', async () => {
  const { blockedBy } = await import('../../src/plugins/characters/domain/character.ts')
  equal([...blockedBy('flesh', ['skin', 'paint', 'hair', 'rig'])], ['skin', 'paint', 'hair', 'rig'], 'the skin reads the flesh, and all after it the skin')
  equal([...blockedBy('skin', ['paint', 'hair', 'rig'])], ['paint', 'hair', 'rig'], 'all read skin')
  equal([...blockedBy('skeleton', ['flesh', 'skin', 'paint'])], ['flesh', 'skin', 'paint'], 'the flesh reads the skeleton')
  equal([...blockedBy('paint', ['hair', 'rig'])], ['rig'], 'rig reads paint, the hair does not')
  equal([...blockedBy('hair', ['rig'])], ['rig'], 'rig reads the hair')
  equal([...blockedBy('skin', ['hair', 'rig'])], ['hair', 'rig'], 'the hair reads the skin')
  equal([...blockedBy('design', ['views', 'sculpt', 'skeleton'])], ['views', 'sculpt', 'skeleton'], 'through the stages between')
})

test('worker errors: a sentence is shown; a bare exception or traceback is not, and goes to the log', async () => {
  const { isSentence, workerFailure } = await import('../../src/plugins/characters/domain/errors.ts')
  assert(isSentence('The mold has no legs to measure.'), 'a sentence')
  assert(!isSentence('attempt to get argmax of an empty sequence'), 'no full stop')
  assert(!isSentence('ValueError: attempt to get argmax of an empty sequence.'), 'an exception')
  assert(!isSentence('Traceback (most recent call last):\n  File "x.py", line 3, in run\nKeyError: 1'), 'a traceback')
  assert(!isSentence('nan.'), 'one word')
  equal(workerFailure('grow_flesh', 'attempt to get argmax of an empty sequence'),
    { message: 'The anatomy worker stopped with an internal error in grow_flesh.', log: 'attempt to get argmax of an empty sequence' }, 'replaced, kept for the log')
  equal(workerFailure('grow_skin', 'The mold has no legs to measure.'), { message: 'The mold has no legs to measure.', log: null }, 'shown as it is')
})

test('design points: the record by role or name, its largest person, none when there is nobody', async () => {
  const { pictureEntry } = await import('../../src/plugins/characters/domain/keypoints.ts')
  const { pointsFile } = await import('../../src/plugins/characters/domain/files.ts')
  const person = { id: 1, score: 1, box: { x: 0, y: 0, width: 5, height: 5 }, object: null, body: [], face: null, hands: [], feet: [] }
  equal(pictureEntry({ image: { width: 10, height: 20 }, people: [person] }), { image: { width: 10, height: 20 }, person }, 'an entry')
  equal(pictureEntry({ image: { width: 10, height: 20 }, people: [] }), null, 'nobody')
  equal(pictureEntry(null), null, 'no record')
  const files = [{ path: 'concept.vision.json', role: 'vision' }, { path: 'portrait.vision.json', role: 'portrait-points' }]
  equal(pointsFile(files, 'design')?.path, 'concept.vision.json', 'an older run by its name')
  equal(pointsFile(files, 'portrait')?.path, 'portrait.vision.json', 'by its role')
  equal(pointsFile([], 'portrait'), null, 'none')
})

test('keypoints: the largest person of a view is kept with its camera row; a view with nobody is left out', async () => {
  const { keypointsOf } = await import('../../src/plugins/characters/domain/keypoints.ts')
  const person = (id: number, width: number, height: number) => ({ id, score: 0.9, box: { x: 0, y: 0, width, height }, object: null, body: [], face: null, hands: [], feet: [] })
  const camera = { id: 'front', file: 'view00_azim000.png', azimuthDeg: 0 }
  const view = keypointsOf(camera, { image: { width: 1024, height: 1024 }, people: [person(1, 10, 10), person(2, 300, 900), person(3, 50, 50)] })
  equal(view?.person.id, 2, 'the largest box')
  equal(view?.camera, camera, 'the camera row as it is')
  equal(view?.image, { width: 1024, height: 1024 }, 'the picture size')
  equal(keypointsOf(camera, { image: { width: 1, height: 1 }, people: [] }), null, 'nobody: left out')
})

test('view files: each camera row with its picture under the row\'s flat name; a missing picture or name is said in words', async () => {
  const { viewFiles } = await import('../../src/plugins/characters/domain/files.ts')
  const file = (path: string, view: string | null, role = 'view') => ({ path, role, kind: 'image' as const, view })
  const files = [file('views/front.png', 'front'), file('guides/front.png', 'front', 'guide'), file('views/back.png', 'back')]
  const rows = [{ id: 'front', file: 'view00_azim000.png', azimuthDeg: 0 }, { id: 'back', file: 'view05_azim180.png', azimuthDeg: 180 }]
  const views = viewFiles(rows, files)
  equal(views.map((view) => [view.id, view.name, view.picture.path]), [['front', 'view00_azim000.png', 'views/front.png'], ['back', 'view05_azim180.png', 'views/back.png']], 'in the table\'s order, the view picture, never the guide')
  equal(views[0]!.row, rows[0], 'the row as it is')
  const kept = [...files, file('references/front.png', 'front', 'reference')]
  equal(viewFiles(rows, kept, 'true').map((view) => view.picture.path), ['references/front.png', 'views/back.png'], 'the true colours where the run kept them, else the view')
  equal(viewFiles(rows, kept).map((view) => view.picture.path), ['views/front.png', 'views/back.png'], 'the sculptor\'s copies unless asked')
  const throws = (run: () => unknown, words: string, message: string) => {
    try { run() } catch (error) { assert(error instanceof Error && error.message.includes(words), `${message}: ${String(error)}`); return }
    throw new Error(`${message}: did not throw`)
  }
  throws(() => viewFiles([], files), 'lists no views', 'an empty table')
  throws(() => viewFiles({}, files), 'lists no views', 'not a table')
  throws(() => viewFiles([{ id: 'side', file: 'view02.png' }], files), 'no picture for camera side', 'a camera with no picture')
  throws(() => viewFiles([{ id: 'front', file: '../front.png' }], files), 'names no picture file', 'a name that is not flat')
  throws(() => viewFiles([{ id: 'front' }], files), 'names no picture file', 'no name')
})
