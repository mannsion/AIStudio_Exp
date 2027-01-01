import type { VisionResult } from '~/lib/vision/types'
import type { StageContext } from '../../contracts/runner'
import { hasHeadRing, pointsFile, ringFiles, viewFiles } from '../../domain/files'
import { pictureEntry, type KeypointsPicture } from '../../domain/keypoints'

const NAMES = { design: 'the design', portrait: 'the portrait' } as const

/**
 * The largest person of a design run's picture (`design`: the body, `portrait`: the face) from its stored vision record, with what
 * to note when there is none (no record, or no person in it).
 */
export async function designPoints(design: NonNullable<ReturnType<StageContext['madeFrom']>> | null, which: 'design' | 'portrait'): Promise<{ entry: KeypointsPicture | null; note: string }> {
  if (!design) return { entry: null, note: `No design run: ${NAMES[which]}'s points are left out.` }
  const file = pointsFile(design.run.files, which)
  if (!file) return { entry: null, note: `The design run has no reading of ${NAMES[which]}: its points are left out.` }
  const entry = pictureEntry(JSON.parse(new TextDecoder().decode(await design.read(file.path))) as VisionResult)
  return entry ? { entry, note: `${NAMES[which][0].toUpperCase()}${NAMES[which].slice(1)}'s points read.` } : { entry: null, note: `No person found in ${NAMES[which]}: its points are left out.` }
}

/**
 * A design run's portrait as the grow ops read it: `portrait.png` and, when the vision service read it, `portrait.json` (its
 * largest person's points), with what to note. No files when the design has no portrait.
 */
export async function portraitInputs(design: NonNullable<ReturnType<StageContext['madeFrom']>> | null): Promise<{ files: { name: string; bytes: Uint8Array }[]; note: string }> {
  const portrait = design?.run.files.findLast((file) => file.role === 'portrait' && file.kind === 'image')
  if (!design || !portrait) return { files: [], note: 'The design has no portrait.' }
  const { entry, note } = await designPoints(design, 'portrait')
  const files = [{ name: 'portrait.png', bytes: await design.read(portrait.path) }]
  if (entry) files.push({ name: 'portrait.json', bytes: new TextEncoder().encode(JSON.stringify(entry)) })
  return { files, note }
}

/**
 * The pictures the body boundary and the skin are fitted to the face by, and shown beside in their contact sheets: the front view the sculpt was made
 * from, in the character's own colours under its camera row's flat name; the head ring's front view when the views have one, under
 * `head_` and that name (the skeleton stage reads the face's points from it then, and `landmarks.json` `face.file` names it); and the
 * design's portrait with its points. Each is optional (a brought-in sculpt has none); the step says what was found. Both the flesh
 * stage's `grow_body` and the skin stage send them.
 */
export async function facePictures(context: StageContext): Promise<{ name: string; bytes: Uint8Array }[]> {
  const step = context.step('Reading the front view and the portrait', 'app')
  const out: { name: string; bytes: Uint8Array }[] = []
  const views = context.madeFrom('sculpt', 'views')
  const cameras = views?.run.files.findLast((file) => file.role === 'cameras')
  if (views && cameras) {
    const front = viewFiles(JSON.parse(new TextDecoder().decode(await views.read(cameras.path))) as unknown, views.run.files, 'true').find((view) => view.id === 'front')
    if (front) out.push({ name: front.name, bytes: await views.read(front.picture.path) })
    else step.log('The views have no front view.')
    if (hasHeadRing(views.run.files)) {
      const ring = ringFiles(views.run.files, 'head')
      const ringCameras = ring.findLast((file) => file.role === 'cameras')
      const headFront = ringCameras
        ? viewFiles(JSON.parse(new TextDecoder().decode(await views.read(ringCameras.path))) as unknown, ring, 'true').find((view) => view.id === 'front')
        : undefined
      if (headFront) out.push({ name: `head_${headFront.name}`, bytes: await views.read(headFront.picture.path) })
      else step.log('The head ring has no front view.')
    }
  } else step.log('The sculpt was not made from views: no front view.')
  const portrait = await portraitInputs(context.madeFrom('sculpt', 'views', 'design'))
  step.log(portrait.note)
  out.push(...portrait.files)
  step.done(out.map((file) => file.name).join(', ') || 'None found')
  return out
}

