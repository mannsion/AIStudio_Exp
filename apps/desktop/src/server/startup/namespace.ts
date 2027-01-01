import bootstrap from '../../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }
import { normalizeAccessPath } from '../access/path'

type NamespaceConfiguration = {
  services: readonly { label: string; route: { path: string } }[]
  timings: { pollMs: number }
}

/** Infrastructure routes belong to the gateway even before their backend is published or healthy. */
export function createInfrastructureNamespaceGuard(configuration: NamespaceConfiguration) {
  const routes = configuration.services.filter((service) => service.route.path).map((service) => {
    const path = normalizeAccessPath(service.route.path)
    if (!path || path === '/') throw new Error('Infrastructure namespaces must be non-root paths.')
    return { path, label: service.label }
  }).sort((left, right) => right.path.length - left.path.length)
  if (!Number.isFinite(configuration.timings.pollMs) || configuration.timings.pollMs <= 0) throw new Error('Infrastructure retry timing must be configured.')
  const retryAfter = String(Math.ceil(configuration.timings.pollMs / 1000))
  return (pathname: string): Response | null => {
    const path = normalizeAccessPath(pathname)
    if (path === null) return null
    const service = routes.find((route) => path === route.path || path.startsWith(`${route.path}/`))
    if (!service) return null
    return Response.json({ error: { code: 'service_unavailable', message: `${service.label} is starting or unavailable.` } }, { status: 503, headers: {
      'cache-control': 'no-store', 'retry-after': retryAfter, 'x-content-type-options': 'nosniff',
    } })
  }
}

export const infrastructureNamespaceResponse = createInfrastructureNamespaceGuard(bootstrap)
