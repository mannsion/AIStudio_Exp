import type { GateModel } from '../../../../../infrastructure/conductor/contracts/model-status'
export type { GateGroup, GateModel, ModelProgress, ModelState } from '../../../../../infrastructure/conductor/contracts/model-status'

export type ModelsStatus = {
  weightroom: { ok: true } | { ok: false; error: string }
  /** Only the plugins' requested image and video requirement set. */
  models: GateModel[]
  /** every required model is present */
  ready: boolean
  /** requirement files that could not be read */
  problems: string[]
}
