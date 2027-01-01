import type { VisionResult } from '~/lib/vision/types'
import type { StageContext, StageExecutor } from '../../contracts/runner'
import { hasHeadRing, ringFiles, runFileOf, viewFiles } from '../../domain/files'
import { keypointsOf, type KeypointsView } from '../../domain/keypoints'
import { sexHint } from '../../domain/words'
import { growParams, runGrow } from './grow'
import { designPoints } from './points'

/**
 * The views and their points, what `grow_skeleton` places the joints from first (`keypoints.json` and each view's picture under
 * the name its camera row gives it): every view the sculpt was made from, in the character's own colours (domain/files `viewFiles`),
 * is read by the vision service (the stored reading beside it when it has one, else analysed now without storing), and the largest
 * person of each is kept with its camera row; the op
 * aligns each picture to the mold, triangulates the joints across the views and reads the hair's colour from them. Skipped, saying
 * so, when the sculpt was brought in with no views: the rules place everything from the sculpt alone. A vision failure fails the
 * step and the run in words.
 *
 * When the views have a head ring, its front view is read too (`head` in `keypoints.json`: its camera row, its picture under
 * `head_<file>`, and the views' `bust.json` beside it): the head was sculpted from that ring, so this picture shows the sculpt's own
 * face about five times larger than the body's front view does, which is another drawing of the same face.
 */
async function keypoints(context: StageContext): Promise<{ name: string; bytes: Uint8Array }[]> {
  const step = context.step('Reading the views and their points', 'vision')
  const views = context.madeFrom('sculpt', 'views')
  const cameras = views?.run.files.findLast((file) => file.role === 'cameras')
  if (!views || !cameras) {
    step.done('The sculpt was not made from views: the skeleton is placed from the sculpt alone.')
    return []
  }
  // the character's own colours (the 2048 px references), never the copies lifted for the sculptor: the hair is found by colour
  const table = viewFiles(JSON.parse(new TextDecoder().decode(await views.read(cameras.path))) as unknown, views.run.files, 'true')
  const { analyzePicture } = await import('~/server/vision')
  const read: KeypointsView[] = []
  const pictures: { name: string; bytes: Uint8Array }[] = []
  for (const [index, view] of table.entries()) {
    context.signal.throwIfAborted()
    const { picture } = view
    step.progress(index / table.length, `Reading ${picture.label}`)
    const bytes = await views.read(picture.path)
    pictures.push({ name: view.name, bytes })
    const stored = views.run.files.find((file) => file.path === `${picture.path}.vision.json`)
    let result: VisionResult
    try {
      result = stored ? JSON.parse(new TextDecoder().decode(await views.read(stored.path))) as VisionResult
        : await analyzePicture(bytes, { signal: context.signal })
    } catch (error) {
      if (context.signal.aborted) throw error
      throw new Error(`The vision service could not read ${picture.label}: ${error instanceof Error ? error.message : String(error)}`)
    }
    const entry = keypointsOf(view.row, result)
    if (entry) read.push(entry)
    else step.log(`No person found in ${picture.label}: left out.`)
  }
  // the head ring's front view, when the views have one: where the face's points are the sculpt's own
  const more: { name: string; bytes: Uint8Array }[] = []
  let head: (KeypointsView & { file: string }) | null = null
  if (hasHeadRing(views.run.files)) {
    const ring = ringFiles(views.run.files, 'head')
    const ringCameras = ring.findLast((file) => file.role === 'cameras')
    const front = ringCameras
      ? viewFiles(JSON.parse(new TextDecoder().decode(await views.read(ringCameras.path))) as unknown, ring, 'true').find((view) => view.id === 'front')
      : undefined
    if (front) {
      context.signal.throwIfAborted()
      step.progress(1, 'Reading the head ring\'s front view')
      const bytes = await views.read(front.picture.path)
      let result: VisionResult
      try {
        result = await analyzePicture(bytes, { signal: context.signal })
      } catch (error) {
        if (context.signal.aborted) throw error
        throw new Error(`The vision service could not read the head ring's front view: ${error instanceof Error ? error.message : String(error)}`)
      }
      const entry = keypointsOf(front.row, result)
      if (entry) {
        head = { ...entry, file: `head_${front.name}` }
        more.push({ name: head.file, bytes })
        const facts = views.run.files.findLast((file) => file.role === 'bust-facts')
        if (facts) more.push({ name: 'bust.json', bytes: await views.read(facts.path) })
        step.log('The head ring\'s front view read: the picture the head was sculpted from, with its points.')
      } else step.log('No person found in the head ring\'s front view: left out.')
    } else step.log('The head ring has no front view: left out.')
  }
  // the design run the views were made from: the body picture's and the portrait's points, beside the views'
  const design = context.madeFrom('sculpt', 'views', 'design')
  const extra: Record<string, unknown> = head ? { head } : {}
  for (const which of ['design', 'portrait'] as const) {
    const { entry, note } = await designPoints(design, which)
    step.log(note)
    if (entry) extra[which] = entry
  }
  const bytes = new TextEncoder().encode(JSON.stringify({ views: read, ...extra }))
  await context.write({ ...runFileOf('keypoints.json'), label: 'Points read on the views' }, bytes)
  step.done(`${table.length} views, ${read.length} with a person${head ? '; the head ring\'s front view' : ''}`)
  return [{ name: 'keypoints.json', bytes }, ...pictures, ...more]
}

/**
 * Landmarks measured on the mold and the carrier fitted to them: `grow_skeleton`. With the Body build setting left on reading the
 * sculpt, the build the brief's own words state (a woman, a man) goes along as the op's `sexHint`: it decides the head's build,
 * which a sculpt's trunk cannot (the body's own build is still fitted to the sculpt); a first step says which it was.
 */
export const skeleton: StageExecutor = (context) => {
  const params = growParams(context)
  const said = context.step('Reading the body build', 'app')
  let hint: ReturnType<typeof sexHint> = null
  if (params.sex === 'female' || params.sex === 'male') said.done(`Set in this run's settings: ${params.sex}.`)
  else {
    hint = sexHint(context.character.brief.description)
    said.done(hint ? `The brief describes a ${hint === 'female' ? 'woman' : 'man'}: the head takes that build, the body's is fitted to the sculpt.` : 'The brief does not say: the build is read from the sculpt.')
  }
  return runGrow(context, {
    op: 'grow_skeleton', label: 'Measuring the mold and placing the skeleton', params: hint ? { ...params, sexHint: hint } : params, more: keypoints,
    inputs: [
      { name: 'mold.glb', stage: 'sculpt', role: 'mold' },
      { name: 'mold.json', stage: 'sculpt', role: 'mold-facts' },
      // how a head sculpted on its own was set onto the body: where the head ring's cameras stand about this mold
      { name: 'graft.json', stage: 'sculpt', role: 'graft', optional: true },
    ],
  })
}
