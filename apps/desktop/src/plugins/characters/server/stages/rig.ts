import type { StageContext, StageExecutor } from '../../contracts/runner'
import { rigHairInputs } from '../../domain/hair'
import { growParams, runGrow } from './grow'

/** The picked hair run's files, or null when the hair stage has no picked run (the character is then rigged without hair). */
function hairFiles(context: StageContext) {
  try {
    return context.upstream('hair').run.files
  } catch {
    return null
  }
}

/**
 * Joints, weights, face shapes, eyes and test clips in one file: `grow_rig`. Its hair is the hair stage's, fitted to the head
 * (`hair.cards.glb` with its chains `hair.rig.json`, the chains moving in every clip), when the picked hair run has both; else
 * the character has no hair (a bald sculpt, or hair not made yet). The gathering step's log says which hair files were sent.
 */
export const rig: StageExecutor = (context) => runGrow(context, {
  op: 'grow_rig', label: 'Rigging the character', params: growParams(context),
  inputs: [
    { name: 'skin.npz', stage: 'skin', role: 'skin-data' },
    // the fine skin, when the picked skin run has one: the rig then draws it (a skin made before it rigs the solved skin as before)
    { name: 'skin.fine.npz', stage: 'skin', role: 'skin-fine', optional: true },
    { name: 'fit.json', stage: 'skeleton', role: 'fit' },
    { name: 'skeleton.json', stage: 'skeleton', role: 'skeleton-data' },
    { name: 'skin.hi.glb', stage: 'skin', role: 'skin-detail', optional: true },
    { name: 'albedo.png', stage: 'paint', role: 'albedo', optional: true },
    { name: 'face.normal.png', stage: 'paint', role: 'face-normal', optional: true },
    { name: 'eyes.json', stage: 'paint', role: 'eyes', optional: true },
    ...rigHairInputs(hairFiles(context)),
  ],
})
