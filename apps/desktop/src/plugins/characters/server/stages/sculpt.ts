import type { StageExecutor } from '../../contracts/runner'
import type { Metric } from '../../contracts/types'
import { SIDE_ELEVATION, type CameraRecord } from '../../domain/cameras'
import { HEAD_RING_ROLES, hasHeadRing, runFileOf } from '../../domain/files'
import { headRingInputs, pixalInputs } from '../../domain/molds'
import { STAGES, hi3dArgs, seedOf, shapeArgs } from '../gen/args'
import '../gen/params'
import { engineStep, fetchWeights, hasOutFile, outFile } from '../gen/run'
import { runGrow, runMold } from './grow'

/**
 * Sculpt: Pixal3D builds the views into one sculpt on the engine lane, as the People flow ran it (engine `pixal3d`: espalier `shape`
 * multi-view at 1536, texture off, 100,000 tokens, one million faces). Its remeshed sculpt (one closed, consistently oriented
 * surface) is `sculpt.glb`, in the generator's frame (Y up, front +Z, about 1 unit tall); the raw triangles it makes before the
 * remesh are kept beside it as `raw.glb` (they are not one oriented surface: a mold made from them has no measurable sections).
 * With `hi3d` on, Hi3D redraws the hands and feet of the remeshed sculpt part by part and carries them back onto it; that becomes
 * `sculpt.glb`. Off by default: the skin takes its hands and feet from the body carrier, so Hi3D only adds surface detail. Then
 * the mold is made from the sculpt (`runMold`: `mold.glb`, `mold.json`, `look.png`).
 *
 * When the picked views run has a head ring (its `bust/` views, `bust.glb` and `bust.json`): the body's sculpt (Hi3D's, when on) is
 * kept as `body.sculpt.glb`; the same Pixal3D call sculpts the head ring's ten views (`bust.sculpt.glb`, its raw triangles
 * `bust.raw.glb`, in the bust's unit frame); `grow_graft` on the anatomy worker registers it to the body's head and grafts it on at the
 * neck (`graft.json`, `graft.metrics.json`, `graft.look.png`); the grafted sculpt is the stage's `sculpt.glb`, the mold is made from it,
 * and the graft's checks join the mold's. Without a head ring the stage runs as above.
 */

type Facts = { faces?: number; vertices?: number }

export const sculpt: StageExecutor = async (context) => {
  const views = context.upstream('views')
  const files = views.run.files.filter((file) => file.role === 'view' && file.view)
  const inputs = pixalInputs(files.map((file) => file.view!))
  const seed = seedOf(context.params.seed)
  const hi3d = context.params.hi3d === true
  // the profile cameras as the views were drawn from them: Pixal3D's cameras must be the views' own
  const cameras = JSON.parse(new TextDecoder().decode(await views.read(views.file('cameras').path))) as CameraRecord[]
  const sideElevation = cameras.find((camera) => camera.id === 'left')?.elevationDeg ?? SIDE_ELEVATION

  await fetchWeights(context, [...STAGES.shape, ...hi3d ? STAGES.hi3d : []])
  const pictures = await Promise.all(inputs.map(async (input) => ({ name: input.name, bytes: await views.read(files.find((file) => file.view === input.id)!.path) })))

  const shape = await engineStep(context, { label: `Sculpting from the ${inputs.length} views`, engine: 'espalier', tool: 'shape', card: 'fast', args: shapeArgs(seed, sideElevation), inputs: pictures }, async (outcome) => {
    const said = (outcome.result as { metrics?: { rawMesh?: Facts; export?: Facts } }).metrics ?? {}
    const raw = await hasOutFile(outcome, 'raw.glb') ? await outFile(outcome, 'raw.glb') : null
    return { raw, mesh: await outFile(outcome, 'mesh.glb'), facts: said.rawMesh ?? null }
  }, (value) => value.raw ? `Sculpted${value.facts?.faces ? `: ${value.facts.faces.toLocaleString('en')} raw triangles kept beside the remeshed sculpt` : ''}` : 'Sculpted')

  const metrics: Metric[] = [{ id: 'seed', label: 'Seed', value: seed, unit: '', group: 'Sculpt' }, { id: 'views', label: 'Views read', value: inputs.length, unit: '', group: 'Sculpt' }]
  if (shape.facts?.faces) metrics.push({ id: 'rawFaces', label: 'Raw triangles', value: shape.facts.faces, unit: '', group: 'Sculpt' })
  if (shape.facts?.vertices) metrics.push({ id: 'rawVertices', label: 'Raw vertices', value: shape.facts.vertices, unit: '', group: 'Sculpt' })

  let bytes: Uint8Array
  if (shape.raw) await context.write({ path: 'raw.glb', kind: 'mesh', role: 'raw', label: 'Raw sculpt triangles', layer: null, view: null }, shape.raw)
  if (hi3d) {
    const front = files.find((file) => file.view === 'front')!
    const [view, framed] = await Promise.all([views.read(front.path), views.read(views.file('framed').path)])
    const refined = await engineStep(context, {
      label: 'Sharpening the hands and feet', engine: 'hi3d', tool: 'refine', card: 'fast', args: hi3dArgs(seed),
      inputs: [{ name: 'mesh.glb', bytes: shape.mesh }, { name: 'reference.png', bytes: framed }, { name: 'views/view00_azim000.png', bytes: view }],
    }, async (outcome) => ({ mesh: await outFile(outcome, 'mesh.glb'), metrics: (outcome.result as { metrics?: { displacement?: { max?: number; p95?: number; height?: number } } }).metrics ?? {} }))
    bytes = refined.mesh
    const moved = refined.metrics.displacement
    if (moved?.height && typeof moved.max === 'number') metrics.push({ id: 'hi3dMax', label: 'Largest move by Hi3D', value: moved.max / moved.height, unit: '× height', group: 'Hi3D' })
    if (moved?.height && typeof moved.p95 === 'number') metrics.push({ id: 'hi3dP95', label: 'Move by Hi3D, 95th percentile', value: moved.p95 / moved.height, unit: '× height', group: 'Hi3D' })
  } else {
    bytes = shape.mesh
  }
  if (!hasHeadRing(views.run.files)) {
    await context.write(runFileOf('sculpt.glb'), bytes)
    const mold = await runMold(context, bytes)
    return { metrics: [...metrics, ...mold.metrics], gates: mold.gates }
  }

  // the head ring: its ten views sculpted by the same call, then grafted onto the body's sculpt before the mold is made
  await context.write(runFileOf('body.sculpt.glb'), bytes)
  const ring = headRingInputs(views.run.files)
  const bustCameras = JSON.parse(new TextDecoder().decode(await views.read(views.file(HEAD_RING_ROLES.cameras).path))) as CameraRecord[]
  const bustElevation = bustCameras.find((camera) => camera.id === 'left')?.elevationDeg ?? sideElevation
  const ringPictures = await Promise.all(ring.map(async (input) => ({ name: input.name, bytes: await views.read(input.path) })))
  const head = await engineStep(context, { label: `Sculpting the head from its ${ring.length} views`, engine: 'espalier', tool: 'shape', card: 'fast', args: shapeArgs(seed, bustElevation), inputs: ringPictures }, async (outcome) => {
    const said = (outcome.result as { metrics?: { rawMesh?: Facts } }).metrics ?? {}
    const raw = await hasOutFile(outcome, 'raw.glb') ? await outFile(outcome, 'raw.glb') : null
    return { raw, mesh: await outFile(outcome, 'mesh.glb'), facts: said.rawMesh ?? null }
  }, (value) => `Sculpted the head${value.facts?.faces ? `: ${value.facts.faces.toLocaleString('en')} raw triangles` : ''}`)
  if (head.raw) await context.write(runFileOf('bust.raw.glb'), head.raw)
  await context.write(runFileOf('bust.sculpt.glb'), head.mesh)
  metrics.push({ id: 'headViews', label: 'Head views read', value: ring.length, unit: '', group: 'Head' })
  if (head.facts?.faces) metrics.push({ id: 'headRawFaces', label: 'Raw triangles of the head', value: head.facts.faces, unit: '', group: 'Head' })
  const [bust, facts] = await Promise.all([views.read(views.file('bust').path), views.read(views.file('bust-facts').path)])
  const graft = await runGrow(context, {
    op: 'grow_graft', label: 'Grafting the head onto the body', inputs: [], params: {},
    extra: [{ name: 'sculpt.glb', bytes }, { name: 'bust.sculpt.glb', bytes: head.mesh }, { name: 'bust.json', bytes: facts }, { name: 'bust.glb', bytes: bust }],
  })
  const grafted = graft.files.get('sculpt.glb')
  if (!grafted) throw new Error('The graft finished without its sculpt.glb.')
  const mold = await runMold(context, grafted)
  return { metrics: [...metrics, ...graft.metrics, ...mold.metrics], gates: [...graft.gates, ...mold.gates] }
}
