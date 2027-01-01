import { normalizeAccessPath } from '../access/path'
import { EVENT_STREAM_PATH } from '../global-store/access'
import { pluginManifests } from '~/plugins/registry/manifests'

type Target = { kind: 'request'; pathname: string } | { kind: 'serverFn'; meta?: { name?: string; filename?: string } }
const setupFiles = new Set([
  'src/lib/setup/api.ts', 'src/lib/setup/runtime-api.ts',
])
const entryPoints = new Map([
  ['src/lib/startup/api.ts', new Set(['getStartupStatus'])],
  ['src/lib/global-settings/api.ts', new Set(['prepareGlobalSettings', 'restoreGlobalSettingsDefaults'])],
  ['src/lib/storage/api.ts', new Set(['getStorageCheck', 'setStorageRoot'])],
  ['src/lib/catalog/api.ts', new Set(['getCatalog'])],
  ['src/lib/policies/api.ts', new Set(['getPolicies'])],
  ['src/lib/workspaces/api.ts', new Set(['closeWorkspace'])],
  ['src/lib/agents/api.ts', new Set(['stopAgentSession', 'cancelQueuedAgentMessage'])],
])

export function createSetupAccess(read: () => Promise<{ ready: boolean }>) {
  // Once the runtime was ready, requests are admitted without asking Conductor again.
  let admitted = false
  return async (target: Target): Promise<Response | null> => {
    if (admitted) return null
    if (target.kind === 'serverFn') {
      const filename = target.meta?.filename?.replaceAll('\\', '/') ?? ''
      if (setupFiles.has(filename) || entryPoints.get(filename)?.has(target.meta?.name ?? '')) return null
      if (pluginManifests.some((plugin) => plugin.api.modules.includes(filename) && plugin.api.cleanup?.includes(target.meta?.name ?? ''))) return null
    } else {
      const path = normalizeAccessPath(target.pathname)
      if (path === '/api/internal/setup') return null // This route requires Conductor's server credential itself.
      if (path === EVENT_STREAM_PATH) return null // Setup screens follow the runtime through events; workspace scopes need an attached workspace.
      if (path !== null && !/^\/api(?:\/|$)/.test(path)) return null
    }
    try { if ((await read()).ready) { admitted = true; return null } } catch { /* Unavailable runtime evidence cannot admit application operations. */ }
    return new Response('Finish runtime setup and wait for its services before entering AIStudio.', { status: 428, headers: { 'cache-control': 'no-store', 'content-type': 'text/plain; charset=utf-8' } })
  }
}

export const setupAccess = createSetupAccess(async () => {
  const status = await (await import('./client')).conductorSetup.access()
  return { ready: status.ready }
})

export function rejectSetupFunction(request: Request, response: { setStatus: (status: number) => void; setHeader: (name: string, value: string) => void }): never {
  response.setHeader('cache-control', 'no-store')
  if (request.headers.get('x-tsr-serverFn') === 'true') {
    response.setStatus(428)
    throw new Error('Finish runtime setup and wait for its services before entering AIStudio.')
  }
  throw new Response(null, { status: 303, headers: { location: '/', 'cache-control': 'no-store' } })
}
