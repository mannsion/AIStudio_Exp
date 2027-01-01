import bootstrap from '../../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }
import { probeHttpReadiness, type HttpHealthStrategy } from '../../../../../infrastructure/conductor/contracts/readiness'
import type { ControlService } from '../../../../../infrastructure/conductor/server/control/types'
import type { StartupStatus } from '../../lib/startup/types'
import { gatewayBaseUrl } from '../services/local-service'

type FoundationConfiguration = {
  groups: { foundation: string[] }
  services: Array<{ id: string; label: string; dependencies: string[]; route: { path: string }; health: HttpHealthStrategy | { kind: 'docker' } }>
  timings: { pollMs: number; healthTimeoutMs: number }
  limits: { healthResponseBytes: number }
}

/** Public foundation health remains readable before Conductor starts and while storage is unavailable. */
export function createStartupStatusReader(deps: {
  configuration: FoundationConfiguration
  gateway: () => string
  fetch?: typeof fetch
}) {
  return async (): Promise<StartupStatus> => {
    const config = deps.configuration
    const gateway = deps.gateway().replace(/\/+$/, '')
    const foundation: ControlService[] = []
    for (const id of config.groups.foundation) {
      const service = config.services.find((service) => service.id === id)
      if (!service) throw new Error('The foundation names an unknown service.')
      // Probed over HTTP, not inspected: no container is known to match a saved configuration (`current`).
      const base = { id, label: service.label, model: null, modelService: false, mode: 'local' as const, allowedModes: ['local' as const], current: false, imageCurrent: true }
      const waiting = foundation.find((dependency) => service.dependencies.includes(dependency.id) && dependency.state !== 'healthy')
      if (waiting) {
        foundation.push({ ...base, state: 'starting', detail: `Waiting for ${waiting.label}.` })
        continue
      }
      if (service.health.kind === 'docker') {
        foundation.push({ ...base, state: 'unhealthy', detail: 'A foundation service requires a public HTTP readiness endpoint.' })
        continue
      }
      const result = await probeHttpReadiness({
        url: `${gateway}${service.route.path}${service.health.path}`, strategy: service.health,
        timeoutMs: config.timings.healthTimeoutMs, maxBytes: config.limits.healthResponseBytes, fetch: deps.fetch,
      })
      // Traefik omits routes until Docker HEALTHCHECK succeeds; its fallback can be an app 404.
      // Neither this temporary absence nor transport failure proves a container fault.
      const absent = result.state === 'unhealthy' && result.httpStatus === 404
      foundation.push({ ...base, state: result.state === 'ready' ? 'healthy' : result.state === 'unhealthy' && !absent ? 'unhealthy' : 'starting', detail: absent ? 'Waiting for its health check and gateway route.' : result.detail })
    }
    return { foundation, ready: foundation.length > 0 && foundation.every((service) => service.state === 'healthy'), pollMs: config.timings.pollMs }
  }
}

export const readStartupStatus = createStartupStatusReader({ configuration: bootstrap as FoundationConfiguration, gateway: gatewayBaseUrl })
