import type { StageContext, StageExecutor } from '../../contracts/runner'
import { viewFiles } from '../../domain/files'
import { delightArgs, normalsArgs, STAGES } from '../gen/args'
import { engineStep, fetchWeights, outFile } from '../gen/run'
import { growParams, runGrow } from './grow'
import { portraitInputs } from './points'

/** What the paint stage calls for StableDelight weights and engine execution; tests replace these cleanly. */
export const paintBackend = {
  weights: fetchWeights,
  engine: engineStep,
}

/**
 * The picked views as the op reads them (anatomy/grow/paint_views.py): the views run's `cameras.json` (one row per view, `file` the
 * flat name the op reads it by), each view in the character's own colours under that name, and the mold's facts (the transform from
 * the generator's frame). With
 * no views (a brought-in sculpt) there are none, and the skin takes the brief's tone; the step says so.
 */
async function views(context: StageContext): Promise<{ name: string; bytes: Uint8Array }[]> {
  const step = context.step('Reading the views', 'app')
  let upstream: ReturnType<StageContext['upstream']>
  try {
    upstream = context.upstream('views')
  } catch {
    step.done('No views: the skin takes one tone.')
    return []
  }
  const cameras = upstream.run.files.findLast((file) => file.role === 'cameras')
  if (!cameras) {
    step.done('The picked views run has no cameras: the skin takes one tone.')
    return []
  }
  const table = await upstream.read(cameras.path)
  // the character's own colours (the 2048 px references), never the copies lifted for the sculptor
  const rows = viewFiles(JSON.parse(new TextDecoder().decode(table)) as unknown, upstream.run.files, 'true')
  const out: { name: string; bytes: Uint8Array }[] = [{ name: 'cameras.json', bytes: table }]
  for (const view of rows) out.push({ name: view.name, bytes: await upstream.read(view.picture.path) })
  const sculpt = context.upstream('sculpt')
  out.push({ name: 'mold.json', bytes: await sculpt.read(sculpt.file('mold-facts').path) })
  step.done(`${rows.length} views with their cameras`)
  return out
}

/**
 * What paint shares with the skin and the face: the landmarks of the skeleton run the skin was made from (the per-view alignment),
 * and the design's portrait with its points when the design run has one. Each optional; the step says what was found.
 */
async function shared(context: StageContext): Promise<{ name: string; bytes: Uint8Array }[]> {
  const step = context.step('Reading the landmarks and the portrait', 'app')
  const out: { name: string; bytes: Uint8Array }[] = []
  const skeleton = context.madeFrom('skin', 'skeleton')
  const landmarks = skeleton?.run.files.findLast((file) => file.role === 'landmarks')
  if (skeleton && landmarks) out.push({ name: 'landmarks.json', bytes: await skeleton.read(landmarks.path) })
  else step.log('No landmarks from the skeleton the skin was made from.')
  const portrait = await portraitInputs(context.madeFrom('views', 'design'))
  step.log(portrait.note)
  out.push(...portrait.files)
  step.done(out.map((file) => file.name).join(', ') || 'None found')
  return out
}

/** Runs StableDelight on the gathered view and portrait PNGs when `aiDelight` is enabled, replacing their bytes before grow_paint. */
async function delightPictures(context: StageContext, files: { name: string; bytes: Uint8Array }[]): Promise<{ name: string; bytes: Uint8Array }[]> {
  if (context.params.aiDelight !== true) return files
  const pictures = files.filter((file) => /\.png$/i.test(file.name))
  if (!pictures.length) return files
  await paintBackend.weights(context, STAGES.delight, 'Fetching StableDelight')
  const delit = await paintBackend.engine(context, {
    label: `Delighting ${pictures.length} pictures (StableDelight)`, engine: 'delight', tool: 'delight', card: 'fast',
    args: delightArgs(pictures.map((file) => file.name)),
    inputs: pictures,
  }, async (outcome) => {
    const map = new Map<string, Uint8Array>()
    for (const file of pictures) map.set(file.name, await outFile(outcome, file.name))
    return map
  }, (map) => `${map.size} pictures delit`)
  const out = files.map((file) => {
    const updated = delit.get(file.name)
    return updated ? { name: file.name, bytes: updated } : file
  })
  // Keep the raw un-delit portrait beside the delit one so grow_paint measures true vibrant iris & sclera colours without specular darkening,
  // and extract high-res Marigold portrait normals from the raw portrait for facial micro-relief (eyelid creases, nostrils, lips, stubble).
  const rawPortrait = files.find((file) => file.name === 'portrait.png')
  if (rawPortrait && delit.has('portrait.png')) {
    out.push({ name: 'portrait.eyes.png', bytes: rawPortrait.bytes })
    await paintBackend.weights(context, STAGES.normals, 'Fetching Marigold Normals')
    const portraitNormal = await paintBackend.engine(context, {
      label: 'Reading portrait surface normals (Marigold v1.1)', engine: 'delight', tool: 'normal', card: 'fast',
      args: normalsArgs(['portrait.png']),
      inputs: [rawPortrait],
    }, async (outcome) => await outFile(outcome, 'portrait.normal.png'), () => 'Portrait normals extracted')
    out.push({ name: 'portrait.normal.png', bytes: portraitNormal })
  }
  return out
}

/** Colour from the views on the skin's UVs, optionally AI-delit with StableDelight, or the brief's tone: `grow_paint`. */
export const paint: StageExecutor = (context) => runGrow(context, {
  op: 'grow_paint', label: 'Painting the skin from the views', params: growParams(context),
  more: async (context) => await delightPictures(context, [...await views(context), ...await shared(context)]),
  inputs: [
    { name: 'skin.npz', stage: 'skin', role: 'skin-data' },
    { name: 'mold.glb', stage: 'sculpt', role: 'mold' },
    { name: 'hair.glb', stage: 'skin', role: 'hair', optional: true },
  ],
})
