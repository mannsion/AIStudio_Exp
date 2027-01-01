import { zipSync } from 'fflate'
import * as v from 'valibot'
import type { SettingsEngine, SettingsScope } from '../../lib/settings-engine/types'
import { MAX_SETTINGS_DOCUMENTS, MAX_SETTINGS_TOTAL_BYTES } from '../../lib/settings-engine/documents'
import { SETTINGS_ARCHIVE, type SettingsExportErrorCode } from '../../lib/settings-engine/export'
import { StorageLockedError } from '../storage/file-store'
import { StorageUnavailableError } from '../storage/contract'
import { storage } from '../storage/service'
import { activeWorkspace, beforeWorkspaceChange } from '../workspaces/session'
import { settingsEngine } from './service'

/** A complete settings tree, using the same paths and headers as defaultSettings. */
export async function createSettingsArchive(engine: Pick<SettingsEngine, 'export'>, scope: SettingsScope, signal?: AbortSignal): Promise<Uint8Array> {
  signal?.throwIfAborted()
  const sources = await engine.export(scope)
  const entries: Record<string, Uint8Array> = Object.create(null)
  let total = 0
  if (Object.keys(sources).length > MAX_SETTINGS_DOCUMENTS) throw new Error('Too many settings documents to export.')
  for (const [path, source] of Object.entries(sources)) {
    const bytes = new TextEncoder().encode(source)
    total += bytes.byteLength
    if (total > MAX_SETTINGS_TOTAL_BYTES) throw new Error('Settings exceed the export size limit.')
    entries[path] = bytes
  }
  signal?.throwIfAborted()
  return zipSync(entries, { level: 6, mtime: new Date(1980, 0, 1) })
}

export function createSettingsExporter(deps: {
  engine: Pick<SettingsEngine, 'export'>
  activeWorkspace: () => { storeId: string } | null
  beforeWorkspaceChange: (stop: () => Promise<void>) => () => void
  assertStorageReady: () => Promise<void>
}) {
  return async (scope: SettingsScope, expectedStoreId?: string, requestSignal?: AbortSignal): Promise<Response> => {
    const workspace = scope === 'workspace' ? deps.activeWorkspace() : null
    if (scope === 'workspace' && (!workspace || workspace.storeId !== expectedStoreId)) throw new StorageLockedError('The workspace changed. Start the export again.')
    const change = new AbortController()
    const signal = requestSignal ? AbortSignal.any([requestSignal, change.signal]) : change.signal
    const unsubscribe = scope === 'workspace' ? deps.beforeWorkspaceChange(async () => {
      change.abort(new Error('The workspace changed. Settings were not exported.'))
    }) : () => {}
    try {
      const bytes = await createSettingsArchive(deps.engine, scope, signal)
      await deps.assertStorageReady()
      signal.throwIfAborted()
      if (scope === 'workspace' && deps.activeWorkspace() !== workspace) throw new StorageLockedError('The workspace was closed. Settings were not exported.')
      return new Response(bytes as Uint8Array<ArrayBuffer>, { headers: {
        'content-type': 'application/zip', 'content-disposition': `attachment; filename="${SETTINGS_ARCHIVE}"`,
        'content-length': String(bytes.byteLength), 'cache-control': 'no-store', 'x-content-type-options': 'nosniff',
      } })
    } finally { unsubscribe() }
  }
}

const exportSettings = createSettingsExporter({
  engine: settingsEngine, activeWorkspace, beforeWorkspaceChange,
  assertStorageReady: async () => { const check = await storage.check(); if (!check.ok) throw new StorageUnavailableError(check.path) },
})
const requestSchema = v.strictObject({ scope: v.picklist(['global', 'workspace']), storeId: v.optional(v.pipe(v.string(), v.uuid())) })

export async function settingsExportResponse(input: unknown, request: Request, exporter = exportSettings): Promise<Response> {
  let scope: SettingsScope = 'global'
  let code: SettingsExportErrorCode = 'invalid'
  try {
    let value = input
    if (input instanceof FormData) {
      const entries = [...input.entries()]
      if (new Set(entries.map(([key]) => key)).size !== entries.length) throw new Error('Repeated form field.')
      value = Object.fromEntries(entries)
    }
    const data = v.parse(requestSchema, value)
    scope = data.scope
    if (scope === 'workspace' && !data.storeId) throw new Error('Choose a workspace.')
    code = 'failed'
    return await exporter(scope, data.storeId, request.signal)
  } catch (error) {
    if (request.headers.get('x-tsr-serverFn') === 'true') throw error
    if (error instanceof StorageLockedError) code = 'locked'
    if (error instanceof StorageUnavailableError) code = 'unavailable'
    return new Response(null, { status: 303, headers: {
      location: `/settings/${scope === 'workspace' ? 'workspace' : 'global'}?exportError=${code}`, 'cache-control': 'no-store',
    } })
  }
}
