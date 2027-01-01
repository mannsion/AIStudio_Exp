import { readFileSync } from 'node:fs'
import { test } from 'bun:test'
import { deepStrictEqual, equal, ok, throws } from 'node:assert/strict'
import {
  ANYANGLE_LORA, ANYANGLE_WORDS, GUIDE_BACKGROUND, HI3D_PARTS, STAGES, VIEW_DRAW_SIZE, guessArgs, guidesArgs, heroFrameArgs, hi3dArgs, matteArgs, seedOf, shapeArgs, viewEdit,
} from '../../src/plugins/characters/server/gen/args.ts'
import { MAX_STRAY, MIN_OVERLAP, matteViews, viewGates } from '../../src/plugins/characters/server/gen/gates.ts'
import { CAMERAS } from '../../src/plugins/characters/domain/cameras.ts'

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

/** Every argument name is one the tool reads (`a.get('name'`, `a['name']` or, for Hi3D's offload, `settings.get('name'`). */
function readsEvery(code: string, args: Record<string, unknown>, tool: string) {
  for (const key of Object.keys(args)) {
    ok(new RegExp(`(?:a|settings)(?:\\.get\\(|\\[)'${key}'`).test(code), `${tool} does not read "${key}"`)
  }
}

test('espalier shape reads every argument the guess and the sculpt send', () => {
  const espalier = source('infrastructure/engines/espalier/run.py')
  const shape = pythonFunction(espalier, 'shape')
  readsEvery(shape, guessArgs(1), 'espalier shape (guess)')
  readsEvery(shape, shapeArgs(1, 20), 'espalier shape (sculpt)')
  ok(espalier.includes("main({'shape': shape"), 'espalier has the shape tool')
  // the raw triangles are kept beside the remesh
  ok(shape.includes("files['rawMesh'] = 'raw.glb'"))
  deepStrictEqual(shapeArgs(7, 20), { model: 'pixal3d', seed: 7, maxTokens: 100000, faces: 1000000, sideElevation: 20 })
  deepStrictEqual(guessArgs(7), { model: 'pixal3d', single: true, seed: 7, texture: 2048, pipeline: '1024_cascade', faces: 400000 })
})

test('blender guides reads every argument and writes a guide and a render per camera', () => {
  const blender = source('infrastructure/engines/blender/run.py')
  const guides = pythonFunction(blender, 'guides')
  readsEvery(guides, guidesArgs(20), 'blender guides')
  ok(guides.includes("f'guide_{name}.png'") && guides.includes("f'color_{name}.png'"))
  ok(blender.includes("'guides': guides"), 'blender has the guides tool')
  deepStrictEqual(guidesArgs(20), { sideElevation: 20, color: true, background: GUIDE_BACKGROUND, aligned: true })
  // the rig the guides render is the cameras' rig
  const rig = source('infrastructure/engines/common/view_cameras.py')
  for (const camera of CAMERAS) ok(rig.includes(`('${camera.id}', '${camera.file}', ${camera.azimuthDeg}, ${camera.id === 'left' || camera.id === 'right' ? 0 : camera.elevationDeg})`), `view_cameras.py lacks ${camera.id}`)
  ok(rig.includes('FOV = math.radians(20)') && rig.includes('DISTANCE = 3.1192049980163574'))
})

test('comfy hero-frame and view-matte read every argument and write what the views keep', () => {
  const comfy = source('infrastructure/engines/comfy/run.py')
  readsEvery(pythonFunction(comfy, 'hero_frame'), heroFrameArgs(), 'comfy hero-frame')
  const matte = pythonFunction(comfy, 'view_matte')
  readsEvery(matte, matteArgs(), 'comfy view-matte')
  ok(pythonFunction(comfy, 'hero_frame').includes("f'{OUT}/front_alpha.png'"))
  for (const name of ["f\"{OUT}/views/{labels[label]}\"", "f\"{OUT}/references/{labels[label]}\"", "'guideOverlap'", "'strayShare'", "f'{IN}/guide_{label}.png'", "f'{IN}/{label}.png'"]) ok(matte.includes(name), `view-matte lacks ${name}`)
  ok(comfy.includes("'hero-frame': hero_frame") && comfy.includes("'view-matte': view_matte"))
  deepStrictEqual(matteArgs(), { diagonals: true, guideMargin: 96 })
})

test('hi3d refine reads every argument, and the parts are its regions', () => {
  const hi3d = source('infrastructure/engines/hi3d/run.py')
  readsEvery(pythonFunction(hi3d, 'refine') + pythonFunction(hi3d, 'offload_attempts'), hi3dArgs(1), 'hi3d refine')
  const regions = pythonFunction(hi3d, 'regions')
  for (const part of HI3D_PARTS) ok(regions.includes(`'${part}':`), `hi3d has no region "${part}"`)
  ok(hi3d.includes("main({'refine': refine"))
  equal(hi3dArgs(1).subdivide, false)
})

test('a view is AnyAngle\'s own edit: its sentence, its LoRA, its size and the encoder\'s resolution', () => {
  const hero = { name: 'hero.png', bytes: new Uint8Array([1]) }
  const render = { name: 'render.png', bytes: new Uint8Array([2]) }
  const job = viewEdit({ hero, render, seed: 9 })
  equal(job.instruction, 'Change the camera angle from <image2> to <image1>.')
  equal(job.instruction, ANYANGLE_WORDS)
  equal(job.engine, 'qwen-image')
  equal(job.image, hero)
  deepStrictEqual(job.references, [render])
  equal(job.size, `${VIEW_DRAW_SIZE}x${VIEW_DRAW_SIZE}`)
  deepStrictEqual(job.addLoras, [{ name: ANYANGLE_LORA, strength: 1 }])
  deepStrictEqual(job.stages, ['people-anyangle'])
  deepStrictEqual(job.extras, { resolution: 1536 })
  deepStrictEqual([job.steps, job.cfg, job.sampler, job.scheduler], [25, 3, 'euler', 'simple'])
  // the edit workflow declares the encoder's resolution, and the LoRA stage puts the file where the job names it
  const workflow = JSON.parse(source('infrastructure/configuration/workflows/comfyui/qwen-image-edit.json'))
  ok(Object.hasOwn(workflow.parameters ?? {}, 'resolution'))
  const manifest = JSON.parse(source('infrastructure/configuration/models/comfyui.json'))
  for (const stage of Object.values(STAGES).flat()) ok(Array.isArray(manifest.stages[stage]), `models/comfyui.json has no ${stage} stage`)
  ok(manifest.stages['people-anyangle'].some((file: { as: string }) => file.as === `loras/${ANYANGLE_LORA}`))
})

test('a seed param: empty draws one, a whole number repeats, anything else is refused', () => {
  equal(seedOf('', () => 0.5), 2 ** 31)
  equal(seedOf(undefined, () => 0), 0)
  equal(seedOf('42'), 42)
  equal(seedOf(7), 7)
  throws(() => seedOf('4.5'))
  throws(() => seedOf('-1'))
  throws(() => seedOf(2 ** 32))
  throws(() => seedOf('seed'))
})

test('views are gated on their overlap with the guide and what is drawn outside it; an unmeasured view fails', () => {
  const measured = matteViews({ views: [
    { label: 'front', file: 'views/view00_azim000.png', height: 900, guideOverlap: 0.95, strayShare: 0 },
    { label: 'left', file: 'views/view01_azim090.png', height: 900, guideOverlap: 0.7, strayShare: 0.01 },
    { label: 'back', file: 'views/view02_azim180.png', height: 900, guideOverlap: 0.9, strayShare: 0.05 },
    { label: 'broken' },
  ] })
  equal(measured.length, 3)
  const gates = viewGates(measured, ['front', 'left', 'back', 'right'])
  const ok_ = (id: string) => gates.find((gate) => gate.id === id)!.ok
  equal(gates.length, 8)
  ok(ok_('overlap.front') && ok_('stray.front'))
  ok(!ok_('overlap.left') && ok_('stray.left'))
  ok(ok_('overlap.back') && !ok_('stray.back'))
  ok(!ok_('overlap.right') && !ok_('stray.right'))
  equal(gates.find((gate) => gate.id === 'overlap.left')!.limit, MIN_OVERLAP)
  equal(gates.find((gate) => gate.id === 'stray.back')!.limit, MAX_STRAY)
  deepStrictEqual(matteViews(null), [])
  equal(viewGates([]).length, 20)
})

