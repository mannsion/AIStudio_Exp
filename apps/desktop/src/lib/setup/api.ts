import { resources } from '~/lib/events/resources'
import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import type { ConfigureServiceRequest } from '../../../../../infrastructure/conductor/contracts/setup'
import type { SetupGpuStatus, SetupStatus } from '../../../../../infrastructure/conductor/contracts/setup-status'
import { serviceConnectionSchema } from '../services/config'
import { desktopBootstrap } from '../policies/bootstrap'
import { APP_SCOPE, applying } from '~/lib/query-scope'

export const getSetupState = createServerFn({ method: 'GET' }).handler(async (): Promise<SetupStatus> => (await import('~/server/setup/client')).conductorSetup.status())
export const installSetup = createServerFn({ method: 'POST' }).handler(async (): Promise<SetupStatus> => await (await import('~/server/setup/client')).conductorSetup.install())
export const completeSetup = createServerFn({ method: 'POST' })
  .validator((data: { fingerprint: string }) => v.parse(v.strictObject({ fingerprint: v.pipe(v.string(), v.regex(/^[0-9a-f]{64}$/)) }), data))
  .handler(async ({ data }): Promise<SetupStatus> => await (await import('~/server/setup/client')).conductorSetup.complete(data.fingerprint))
export const configureSetupService = createServerFn({ method: 'POST' })
  .validator((data: ConfigureServiceRequest) => {
    const result = v.safeParse(v.strictObject({ service: v.string(), connection: serviceConnectionSchema, revision: v.pipe(v.string(), v.maxLength(desktopBootstrap.settings.documentBytes)), credential: v.optional(v.nullable(v.pipe(v.string(), v.maxLength(desktopBootstrap.secrets.valueChars)))) }), data)
    if (!result.success) throw new Error('Invalid service configuration request.')
    return result.output
  })
  .handler(async ({ data }): Promise<SetupStatus> => await (await import('~/server/setup/client')).conductorSetup.configure(data))
export const getSetupGpus = createServerFn({ method: 'GET' }).handler(async (): Promise<SetupGpuStatus> => (await import('~/server/setup/client')).conductorSetup.gpus())
export const discoverSetupGpus = createServerFn({ method: 'POST' })
  .validator((data: { prepare: boolean; refresh: boolean }) => v.parse(v.strictObject({ prepare: v.boolean(), refresh: v.boolean() }), data))
  .handler(async ({ data }): Promise<SetupGpuStatus> => (await import('~/server/setup/client')).conductorSetup.gpus(data))
/** Everything runtime and plugin setup reads: Conductor's setup and services, the setup documents, the private credentials, account sign-ins and the model library. */
export const SETUP_READS = [
  resources.setup, resources.services, resources.settings('global', 'app/services'), resources.settings('global', 'app/startup'),
  resources.settings('global', 'app/plugins'), resources.settings('global', 'app/settings'), resources.files('global', 'private/'), resources.files('global', 'state/'),
  resources.signIn(''), resources.weightroom,
]
export const setupStateQuery = queryOptions({ queryKey: ['setup'], meta: { ...APP_SCOPE, reads: SETUP_READS }, queryFn: () => getSetupState(), retry: false })
export const setupGpusQuery = queryOptions({ queryKey: ['setup-gpus'], meta: { ...APP_SCOPE, reads: [resources.gpus], apply: applying<SetupGpuStatus>((_data, event) => event.topic === 'gpu.inventory' ? event.payload : undefined) }, queryFn: () => getSetupGpus(), retry: false })
