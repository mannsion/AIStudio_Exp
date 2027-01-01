import type { PluginSetupIssue } from '../../lib/plugins/contracts'
import type { GateGroup } from '../../lib/models-gate/types'
import type { ControlStatus, StartServicesRequest } from '../../../../../infrastructure/conductor/server/control/types'
import type { ModelsGate } from '../models-gate/gate'
import { modelsGate } from '../models-gate/gate'
import { conductorControl } from '../startup/conductor'

type Requirements = { services: readonly string[]; modelGroups: readonly GateGroup[] }
type Dependencies = {
  models: Pick<ModelsGate, 'status' | 'start'>
  control: { status(): Promise<ControlStatus>; start(input: StartServicesRequest): Promise<ControlStatus> }
}

/** Plugin manifests and their validated configuration own this set; clients cannot submit arbitrary services. */
export function createRequirementService(deps: Dependencies) {
  const requested = (requirements: Requirements) => ({ groups: [...new Set(requirements.modelGroups)] })
  async function read(requirements: Requirements) {
    const [control, models] = await Promise.all([deps.control.status(), deps.models.status(requested(requirements))])
    const services = control.services.filter((service) => requirements.services.includes(service.id))
    const issues: PluginSetupIssue[] = []
    if (!models.weightroom.ok) issues.push({ id: 'library', label: 'Model library', message: models.weightroom.error, action: 'Open runtime setup', href: '/settings/setup' })
    for (const message of models.problems) issues.push({ id: `models:${issues.length}`, label: 'Models', message, action: 'Open runtime setup', href: '/settings/setup' })
    for (const id of new Set(requirements.services)) {
      const service = services.find((service) => service.id === id)
      if (!service || service.state !== 'healthy') issues.push({ id: `service:${id}`, label: service?.label ?? id, message: service?.detail || 'It is not running.', action: 'Open runtime setup', href: '/settings/setup' })
    }
    return { ready: models.ready && issues.length === 0, issues, models: models.models, services }
  }
  return {
    read,
    async install(requirements: Requirements) {
      const before = await deps.control.status()
      const missing = requirements.services.filter((id) => !before.services.some((service) => service.id === id))
      if (missing.length) throw new Error(`Unknown required services: ${missing.join(', ')}.`)
      const blocked = before.services.some((service) => requirements.services.includes(service.id) && (['disabled', 'needs-configuration', 'unavailable'].includes(service.state) || (service.mode === 'remote' && service.state !== 'healthy')))
      if (blocked || before.docker.state !== 'available') return read(requirements)
      const models = await deps.models.start(requested(requirements))
      // Container admission follows model acquisition. Paused/failed jobs retain their explicit state.
      if (!models.ready) return read(requirements)
      const control = await deps.control.status()
      const pending = control.services.filter((service) => requirements.services.includes(service.id) && service.mode === 'local' && !control.bootstrapServices.includes(service.id) && !['healthy', 'starting', 'model-loading'].includes(service.state))
      if (pending.length) await deps.control.start({ services: pending.map((service) => service.id) })
      return read(requirements)
    },
  }
}

const requirements = () => createRequirementService({ models: modelsGate(), control: conductorControl })
export const readRequirementStatus = (input: Requirements) => requirements().read(input)
export const installRequirements = (input: Requirements) => requirements().install(input)
