import { test } from 'bun:test'
import bootstrap from '../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }
import { createInfrastructureNamespaceGuard, infrastructureNamespaceResponse } from '../../src/server/startup/namespace.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
test('the app refuses every declared infrastructure namespace before SSR with a non-cacheable retry response', async () => {
  for (const service of bootstrap.services.filter((service) => service.route.path)) {
    for (const path of [service.route.path, `${service.route.path}/`, `${service.route.path}/health`, `${service.route.path}/nested/action`]) {
      const response = infrastructureNamespaceResponse(path)
      assert(response?.status === 503, `Infrastructure URL reached the app: ${path}`)
      assert(response.headers.get('cache-control') === 'no-store')
      assert(response.headers.get('retry-after') === String(Math.ceil(bootstrap.timings.pollMs / 1000)))
      assert(response.headers.get('content-type')?.includes('application/json'))
      assert((await response.json()).error.code === 'service_unavailable')
    }
  }
})

test('namespace matching uses routing-equivalent decoded paths and exact segment boundaries', () => {
  for (const path of ['/comfyui/system_stats', '/%63omfyui/system_stats', '/comfyui%2fsystem_stats', '/%63%6f%6d%66%79%75%69%2Fsystem_stats', '/COMFYUI/system_stats', '//comfyui///system_stats', '/app/../comfyui/system_stats', '/app/%2e%2e/%63omfyui/system_stats', '/comfyui%5csystem_stats']) {
    assert(infrastructureNamespaceResponse(path)?.status === 503, `Reserved path was not recognized: ${path}`)
  }
  for (const path of ['/', '/health', '/settings/setup', '/settings/documents/app/services', '/api/internal/setup', '/api/workspace/events', '/_serverFn/function-id', '/comfyui-tools', '/comfyuix/system_stats', '/plugins/comfyui', '/comfyui/../settings/setup']) {
    assert(infrastructureNamespaceResponse(path) === null, `Application path was incorrectly reserved: ${path}`)
  }
})

test('new and nested infrastructure namespaces come only from catalog data and use configured retry timing', async () => {
  const guard = createInfrastructureNamespaceGuard({ timings: { pollMs: 2500 }, services: [{ label: 'App', route: { path: '' } }, { label: 'Future engine', route: { path: '/future' } }, { label: 'Nested service', route: { path: '/future/jobs' } }] })
  const response = guard('/future/jobs/status')!
  assert(response.status === 503 && response.headers.get('retry-after') === '3')
  assert((await response.json()).error.message === 'Nested service is starting or unavailable.')
  assert(guard('/future-old') === null && guard('/comfyui/system_stats') === null)
})
