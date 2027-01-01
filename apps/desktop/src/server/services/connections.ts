import { parseServiceSettings, validateServiceConnection, type ServiceConnection } from '../../lib/services/config'
import { settingsEngine } from '../settings-engine/service'
import { gatewayBaseUrl, stackGatewayUrl } from './local-service'
import bootstrap from '../../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }

export async function readServiceConnections() {
  return parseServiceSettings((await settingsEngine.read('global', 'app/services')).value).connections
}

/** Resolve declared service routes from a validated settings snapshot without probing containers. */
export function resolveServiceEndpoint(id: string, connections: Record<string, ServiceConnection>, gatewayUrl: string): string {
  const service = bootstrap.services.find((item) => item.id === id)
  if (!service) throw new Error(`Unknown service: ${id}.`)
  const connection = connections[id]
  if (!connection || connection.mode === 'disabled') throw new Error(`Service ${id} is disabled.`)
  validateServiceConnection(id, connection)
  if (connection.mode === 'remote') return connection.url.replace(/\/+$/, '')
  return `${gatewayUrl.replace(/\/+$/, '')}${service.route.path}${service.route.apiBasePath}`
}

export async function serviceEndpoint(id: string): Promise<string> {
  return resolveServiceEndpoint(id, await readServiceConnections(), gatewayBaseUrl())
}

/** The service as Conductor reaches it; every model API call goes through Conductor. */
export async function stackServiceEndpoint(id: string): Promise<string> {
  return resolveServiceEndpoint(id, await readServiceConnections(), stackGatewayUrl())
}
