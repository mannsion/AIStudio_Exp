import { resources } from '~/lib/events/resources'
import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { MAX_SETTINGS_DOCUMENT_BYTES } from './documents'
import type { SettingsDetail, SettingsEngine, SettingsScope } from './types'
import { desktopBootstrap } from '../policies/bootstrap'
import { APP_SCOPE } from '~/lib/query-scope'

const scope = v.picklist(['global', 'workspace'])

/** A native attachment download, using the same protected request boundary as the editor. */
export const exportSettings = createServerFn({ method: 'POST' })
  .validator((input: unknown) => input)
  .handler(async ({ data }): Promise<Response> => {
    const { getRequest } = await import('@tanstack/react-start/server')
    const { settingsExportResponse } = await import('~/server/settings-engine/export')
    return settingsExportResponse(data, getRequest())
  })
const id = v.pipe(v.string(), v.minLength(1), v.maxLength(desktopBootstrap.settings.idChars))
const storeId = v.optional(v.pipe(v.string(), v.uuid()))
const scopeFields = { scope, storeId }
const selection = v.strictObject({ ...scopeFields, id })
const documentSource = v.pipe(v.string(), v.maxLength(MAX_SETTINGS_DOCUMENT_BYTES), v.check((value) => new TextEncoder().encode(value).byteLength <= MAX_SETTINGS_DOCUMENT_BYTES, 'Settings document exceeds the size limit.'))
type ScopedInput = { scope: SettingsScope; storeId?: string }

function requireWorkspaceId<T extends ScopedInput>(input: T): T {
  if (input.scope === 'workspace' && !input.storeId) throw new Error('The workspace selection is missing. Reload its settings.')
  return input
}

/** Check the requested workspace immediately before the engine captures its store. */
async function inSettingsScope<T>(input: ScopedInput, operation: (engine: SettingsEngine) => Promise<T>): Promise<T> {
  const [{ settingsEngine }, { activeWorkspace }] = await Promise.all([
    import('~/server/settings-engine/service'),
    import('~/server/workspaces/session'),
  ])
  if (input.scope === 'workspace' && (!input.storeId || activeWorkspace()?.storeId !== input.storeId)) {
    throw new Error('The workspace changed. Open its settings again.')
  }
  return operation(settingsEngine)
}

export const listSettings = createServerFn({ method: 'POST' })
  .validator((input: ScopedInput) => requireWorkspaceId(v.parse(v.strictObject(scopeFields), input)))
  .handler(async ({ data }): Promise<SettingsDetail[]> => inSettingsScope(data, (engine) => engine.list(data.scope)))

export const getSetting = createServerFn({ method: 'POST' })
  .validator((input: ScopedInput & { id: string }) => requireWorkspaceId(v.parse(selection, input)))
  .handler(async ({ data }): Promise<SettingsDetail> => inSettingsScope(data, (engine) => engine.read(data.scope, data.id)))

export const saveSetting = createServerFn({ method: 'POST' })
  .validator((input: ScopedInput & { id: string; source: string; baseline: string }) => requireWorkspaceId(v.parse(v.strictObject({ ...scopeFields, id, source: documentSource, baseline: documentSource }), input)))
  .handler(async ({ data }): Promise<SettingsDetail> => inSettingsScope(data, (engine) => engine.save(data.scope, data.id, data.source, data.baseline)))

export const resetSetting = createServerFn({ method: 'POST' })
  .validator((input: ScopedInput & { id: string }) => requireWorkspaceId(v.parse(selection, input)))
  .handler(async ({ data }): Promise<SettingsDetail | null> => inSettingsScope(data, (engine) => engine.reset(data.scope, data.id)))

export const resolveSetting = createServerFn({ method: 'POST' })
  .validator((input: ScopedInput & { id: string; choice: 'current' | 'incoming' }) => requireWorkspaceId(v.parse(v.strictObject({ ...scopeFields, id, choice: v.picklist(['current', 'incoming']) }), input)))
  .handler(async ({ data }): Promise<SettingsDetail | null> => inSettingsScope(data, (engine) => engine.resolve(data.scope, data.id, data.choice)))

export const restoreSettings = createServerFn({ method: 'POST' })
  .validator((input: ScopedInput) => requireWorkspaceId(v.parse(v.strictObject(scopeFields), input)))
  .handler(async ({ data }) => {
    await inSettingsScope(data, (engine) => engine.restore(data.scope))
  })

export const promoteWorkspaceSettings = createServerFn({ method: 'POST' })
  .validator((input: { storeId: string; ids?: string[] }) => v.parse(v.strictObject({ storeId: v.pipe(v.string(), v.uuid()), ids: v.optional(v.array(id)) }), input))
  .handler(async ({ data }) => {
    await inSettingsScope({ scope: 'workspace', storeId: data.storeId }, (engine) => engine.promoteWorkspace(data.ids))
  })

export const applyGlobalSettingsToWorkspaces = createServerFn({ method: 'POST' })
  .validator((input: { ids?: string[] }) => v.parse(v.strictObject({ ids: v.optional(v.array(id)) }), input))
  .handler(async ({ data }) => {
    await inSettingsScope({ scope: 'global' }, (engine) => engine.applyGlobalToWorkspaces(data.ids))
  })

export const settingsListQuery = (scope: SettingsScope, storeId?: string) => queryOptions({
  queryKey: ['settings-engine', scope, storeId ?? (scope === 'global' ? 'global' : 'locked')],
  queryFn: () => listSettings({ data: { scope, storeId } }),
  // A workspace's effective settings include what it inherits from the global scope.
  meta: scope === 'global' ? { ...APP_SCOPE, reads: [resources.settings('global', '')] } : { reads: [resources.settings('global', ''), resources.settings('workspace', '')] },
  enabled: scope === 'global' || Boolean(storeId),
})
export const settingQuery = (scope: SettingsScope, id: string, storeId?: string) => queryOptions({
  queryKey: [...settingsListQuery(scope, storeId).queryKey, id],
  queryFn: () => getSetting({ data: { scope, id, storeId } }),
  meta: scope === 'global' ? { ...APP_SCOPE, reads: [resources.settings('global', id)] } : { reads: resources.effectiveSettings(id) },
  enabled: scope === 'global' || Boolean(storeId),
})
