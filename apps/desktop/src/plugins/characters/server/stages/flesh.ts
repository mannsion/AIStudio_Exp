import type { StageExecutor } from '../../contracts/runner'
import { growParams, runGrow } from './grow'
import { facePictures } from './points'

/**
 * Muscle and fat, grown inside a body boundary of the stage's own, in two visible ops on the anatomy worker:
 * 1. `grow_body` fits the boundary to the sculpt (`body.npz`, `body.glb`): the surface the flesh fills and the skin is later solved
 *    over. It reads the mold, the skeleton's fit and landmarks, the sculpt's `graft.json` when it has one and the face's pictures.
 * 2. `grow_flesh` places the bones from the fitted joints, grows muscle to fill the boundary and leaves the rest as fat. It reads the
 *    `body.npz` of step 1, in this same run.
 * Both ops' measurements and checks are the run's. A missed check of step 1 does not stop the stage: step 2 always runs.
 * The stage's settings are shared out by op: the boundary's (`BOUNDARY`) go to step 1, the others to step 2.
 */

/** The settings `grow_body` reads, by the op's own names; every other setting of the stage is `grow_flesh`'s. */
const BOUNDARY: ReadonlySet<string> = new Set(['fairness', 'symmetry'])

export const flesh: StageExecutor = async (context) => {
  const params = Object.entries(growParams(context))
  const body = await runGrow(context, {
    op: 'grow_body', label: "Fitting the body's boundary to the sculpt", params: Object.fromEntries(params.filter(([name]) => BOUNDARY.has(name))), more: facePictures,
    inputs: [
      { name: 'mold.glb', stage: 'sculpt', role: 'mold' },
      { name: 'fit.json', stage: 'skeleton', role: 'fit' },
      { name: 'landmarks.json', stage: 'skeleton', role: 'landmarks' },
      { name: 'graft.json', stage: 'sculpt', role: 'graft', optional: true },
    ],
  })
  const boundary = body.files.get('body.npz')
  if (!boundary) throw new Error('Fitting the body boundary finished without its body.npz.')
  const grown = await runGrow(context, {
    op: 'grow_flesh', label: 'Growing bones, muscle and fat inside the body boundary', params: Object.fromEntries(params.filter(([name]) => !BOUNDARY.has(name))),
    extra: [{ name: 'body.npz', bytes: boundary }],
    inputs: [
      { name: 'fit.json', stage: 'skeleton', role: 'fit' },
      { name: 'skeleton.json', stage: 'skeleton', role: 'skeleton-data' },
    ],
  })
  return { metrics: [...body.metrics, ...grown.metrics], gates: [...body.gates, ...grown.gates] }
}
