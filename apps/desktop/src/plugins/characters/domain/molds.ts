import { CAMERAS, viewPath, type CameraId } from './cameras'
import { HEAD_RING_ROLES } from './files'

/**
 * What the sculpt is built from: which views go to Pixal3D, under the names its engine reads, and the rules its engine holds them
 * to (infrastructure/engines/espalier/run.py `transforms`): the four cardinal views are required, the four diagonals come all or
 * none, and the two high views need the diagonals and each other. Checked here first, so a run that cannot be built says so before
 * a card is taken. Pure.
 */

const CARDINAL: readonly CameraId[] = ['front', 'left', 'back', 'right']
const DIAGONAL: readonly CameraId[] = ['frontLeft', 'backLeft', 'backRight', 'frontRight']
const HIGH: readonly CameraId[] = ['frontLeftHigh', 'frontRightHigh']

/** Why these views cannot be built into a sculpt, or null. */
export function viewSetProblem(have: readonly string[]): string | null {
  const missing = CARDINAL.filter((id) => !have.includes(id))
  if (missing.length) return `The sculpt needs the front, left, back and right views; the views run has no ${missing.join(', ')} view.`
  const diagonals = DIAGONAL.filter((id) => have.includes(id)).length
  if (diagonals && diagonals < DIAGONAL.length) return 'The sculpt takes the four diagonal views together or none of them; the views run has only some.'
  const highs = HIGH.filter((id) => have.includes(id)).length
  if (highs && (highs < HIGH.length || diagonals < DIAGONAL.length)) return 'The two high views go to the sculpt only together and with all four diagonal views.'
  return null
}

/** The views Pixal3D reads, in the rig's order, each with the name its engine reads it under (`views/view00_azim000.png`…). */
export function pixalInputs(have: readonly string[]): { id: CameraId; name: string }[] {
  const problem = viewSetProblem(have)
  if (problem) throw new Error(problem)
  return CAMERAS.filter((camera) => have.includes(camera.id)).map((camera) => ({ id: camera.id, name: viewPath(camera) }))
}

/**
 * The head ring's views Pixal3D reads, as `pixalInputs` picks the body's (the same rules, the same names), each with the path of its
 * picture in the views run (`bust/views/…`, role `bust-view`). Throws in words when the ring cannot be built.
 */
export function headRingInputs(files: readonly { role: string; kind: string; view: string | null; path: string }[]): { id: CameraId; name: string; path: string }[] {
  const views = files.filter((file) => file.role === HEAD_RING_ROLES.view && file.kind === 'image' && file.view)
  try {
    return pixalInputs(views.map((file) => file.view!)).map((input) => ({ ...input, path: views.findLast((file) => file.view === input.id)!.path }))
  } catch (error) {
    throw new Error(`The head ring: ${error instanceof Error ? error.message : String(error)}`)
  }
}
