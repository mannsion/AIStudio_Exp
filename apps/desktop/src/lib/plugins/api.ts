import { SETUP_READS } from '../setup/api'
import { resources } from '~/lib/events/resources'
import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import type { PluginSetupStatus } from './contracts'
import { getPluginManifest } from '~/plugins/registry/manifests'
import { APP_SCOPE } from '~/lib/query-scope'

const id = v.pipe(v.string(), v.check((value) => Boolean(getPluginManifest(value)), 'That plugin is not installed.'))
export const listPluginSetup = createServerFn({ method: 'GET' }).handler(async (): Promise<PluginSetupStatus[]> => {
  return await (await import('~/server/plugins/setup')).pluginSetup.list()
})
export const getPluginSetup = createServerFn({ method: 'POST' })
  .validator((value: { id: string }) => v.parse(v.strictObject({ id }), value))
  .handler(async ({ data }): Promise<PluginSetupStatus> => (await import('~/server/plugins/setup')).pluginSetup.read(data.id))
export const installPluginRequirements = createServerFn({ method: 'POST' })
  .validator((value: { id: string }) => v.parse(v.strictObject({ id }), value))
  .handler(async ({ data }): Promise<PluginSetupStatus> => (await import('~/server/plugins/setup')).pluginSetup.install(data.id))
export const setPluginEnabled = createServerFn({ method: 'POST' })
  .validator((value: { id: string; enabled: boolean }) => v.parse(v.strictObject({ id, enabled: v.boolean() }), value))
  .handler(async ({ data }): Promise<PluginSetupStatus> => (await import('~/server/plugins/setup')).setPluginEnabled(data.id, data.enabled))

/** Plugin readiness also follows the workspace's allowed models. */
const PLUGIN_SETUP_READS = [...SETUP_READS, resources.library]
export const pluginsSetupQuery = queryOptions({ queryKey: ['setup', 'plugins'], meta: { ...APP_SCOPE, reads: PLUGIN_SETUP_READS }, queryFn: () => listPluginSetup(), retry: false })
export const pluginSetupQuery = (id: string) => queryOptions({ queryKey: ['setup', 'plugins', id], meta: { ...APP_SCOPE, reads: PLUGIN_SETUP_READS }, queryFn: () => getPluginSetup({ data: { id } }), enabled: Boolean(id), retry: false })
