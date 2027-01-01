import type { ControlService } from '../../../../../infrastructure/conductor/server/control/types'

export type StartupStatus = {
  foundation: ControlService[]
  ready: boolean
  pollMs: number
}
