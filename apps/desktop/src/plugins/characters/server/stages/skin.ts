import type { StageExecutor } from '../../contracts/runner'
import { growParams, runGrow } from './grow'
import { facePictures } from './points'

/**
 * The skin, the last layer over the flesh: `grow_skin` solves it against the mold, held to the body where the mold is not trusted,
 * and finishes it over the fat, muscle and bones the flesh stage grew inside the body boundary it fitted (`body.npz`). A sculpt
 * whose head was sculpted on its own and grafted on sends its `graft.json` too: the op then reads the cranium from the tied hair's
 * thin cap and checks the head's sides and the throat against the sculpt.
 */
export const skin: StageExecutor = (context) => runGrow(context, {
  op: 'grow_skin', label: 'Solving the skin over the fat', params: growParams(context), more: facePictures,
  inputs: [
    { name: 'body.npz', stage: 'flesh', role: 'body-data' },
    { name: 'fat.glb', stage: 'flesh', role: 'fat' },
    { name: 'muscles.glb', stage: 'flesh', role: 'muscles' },
    { name: 'bones.glb', stage: 'flesh', role: 'bones' },
    { name: 'mold.glb', stage: 'sculpt', role: 'mold' },
    { name: 'fit.json', stage: 'skeleton', role: 'fit' },
    { name: 'landmarks.json', stage: 'skeleton', role: 'landmarks' },
    { name: 'graft.json', stage: 'sculpt', role: 'graft', optional: true },
  ],
})
