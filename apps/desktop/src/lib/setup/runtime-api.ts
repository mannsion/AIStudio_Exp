import { createServerFn } from '@tanstack/react-start'
import type { ConfigureRuntimeServicesRequest, ConfigureWeightroomRequest } from '../../../../../infrastructure/conductor/contracts/runtime-setup'
import type { SetupStatus } from '../../../../../infrastructure/conductor/contracts/setup-status'
import { configureServicesSchema, configureWeightroomSchema, parseRuntimeRequest } from './runtime-validation'
import type { ControlStatus } from '../../../../../infrastructure/conductor/server/control/types'
import bootstrap from '../../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }
export const configureSetupWeightroom = createServerFn({ method: 'POST' })
  .validator((data: ConfigureWeightroomRequest) => parseRuntimeRequest(configureWeightroomSchema, data))
  .handler(async ({ data }): Promise<SetupStatus> => (await import('~/server/setup/client')).conductorSetup.configureWeightroom(data))
export const startSetupWeightroom = createServerFn({ method: 'POST' })
  .handler(async (): Promise<SetupStatus> => (await import('~/server/setup/client')).conductorSetup.startWeightroom())
/**
 * Restart managed local services with their saved configuration (to apply a rebuilt image or a swapped GPU, or recover
 * one), in one Conductor start: it holds one reservation until Compose is done, so a second start meanwhile is refused.
 * Conductor recreates them through Compose and delivers their credentials again; it refuses foundation services and
 * non-local ones.
 */
export const restartRuntimeService = createServerFn({ method: 'POST' })
  .validator((data: { ids: string[] }) => {
    const ids = Array.isArray(data?.ids) ? data.ids.filter((id): id is string => typeof id === 'string') : []
    if (!ids.length || new Set(ids).size !== ids.length || ids.some((id) => !bootstrap.services.some((service) => service.id === id) || bootstrap.groups.foundation.includes(id))) throw new Error('Choose managed services to restart.')
    return { ids }
  })
  .handler(async ({ data }): Promise<ControlStatus> => {
    // Conductor answers as soon as it has the start; the page waits for the start itself, so a refused or failed
    // restart says why instead of looking done (a start that could not verify the model library once answered OK)
    const { conductorControl } = await import('~/server/startup/conductor')
    const { settledStart } = await import('./restart')
    return settledStart(await conductorControl.start({ services: data.ids, restart: data.ids }), data.ids, () => conductorControl.status())
  })
export const configureRuntimeServices = createServerFn({ method: 'POST' })
  .validator((data: ConfigureRuntimeServicesRequest) => parseRuntimeRequest(configureServicesSchema, data))
  .handler(async ({ data }): Promise<SetupStatus> => (await import('~/server/setup/client')).conductorSetup.configureServices(data))
