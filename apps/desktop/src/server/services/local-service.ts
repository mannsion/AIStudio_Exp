import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { findRepositoryPath } from '../workspace-root'
import startup from '../../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }

/**
 * The one local entry point every service sits behind (infrastructure/traefik), reached by path:
 * `<gateway>/conductor`, `/media`, `/browser`, `/comfyui`, `/weightroom`. Resolved from
 * AISTUDIO_GATEWAY_URL, else AISTUDIO_PORT in infrastructure/configuration/services/traefik/local.env, else
 * the default port. Mirrored by Get-AIStudioGatewayUrl in
 * infrastructure/conductor/scripts/bootstrap.ps1 for the PowerShell launchers.
 */
export const GATEWAY_URL_ENV = 'AISTUDIO_GATEWAY_URL'
export const DEFAULT_GATEWAY_PORT = startup.gateway.port

/** AISTUDIO_PORT from the gateway's central local.env file. */
export function gatewayPortFromEnv(envText: string): string | null {
  return localValue(envText, 'AISTUDIO_GATEWAY_PORT') ?? localValue(envText, 'AISTUDIO_PORT')
}

function localValue(text: string, key: string): string | null {
  return text.split('\n').find((item) => new RegExp(`^\\s*${key}\\s*=`).test(item))?.split('=')[1]?.trim().replace(/^["']|["']$/g, '') || null
}

// Repository folders and their machine files do not move while the server runs; read them once, not per request.
const repositoryPaths = new Map<string, string | null>()
function repositoryPath(relativePath: string) {
  if (!repositoryPaths.has(relativePath)) repositoryPaths.set(relativePath, findRepositoryPath(relativePath))
  return repositoryPaths.get(relativePath)!
}
let gatewayPort: string | null = null

export function gatewayBaseUrl(env: Record<string, string | undefined> = process.env): string {
  const override = env[GATEWAY_URL_ENV]?.trim()
  if (override) return override.replace(/\/+$/, '')
  if (gatewayPort === null) {
    gatewayPort = String(DEFAULT_GATEWAY_PORT)
    const root = repositoryPath(join('infrastructure', 'configuration', 'services', 'traefik'))
    if (root) {
      try { gatewayPort = gatewayPortFromEnv(readFileSync(join(root, 'local.env'), 'utf8')) ?? gatewayPort } catch { /* defaults */ }
    }
  }
  return `http://127.0.0.1:${gatewayPort}`
}

/**
 * The gateway as the stack's containers (Conductor, workers) reach it on the Docker network. Addresses handed to
 * Conductor use this; the app's own address (gatewayBaseUrl) is 127.0.0.1 when it runs on the host in development.
 */
export function stackGatewayUrl(): string {
  return `http://${startup.gateway.host}:${startup.gateway.port}`
}

/** Conductor is private in the Docker stack and exposed only through the gateway. */
export function conductorServiceConfig(env: Record<string, string | undefined> = process.env): LocalServiceConfig {
  return localServiceConfig({ folder: 'conductor', gatewayPath: 'conductor', urlEnv: 'AISTUDIO_CONDUCTOR_URL', tokenEnv: 'AISTUDIO_CONDUCTOR_TOKEN' }, env)
}

/**
 * Address and API token of a service in infrastructure/<folder> that the app talks to over HTTP
 * through the gateway (the AI proxy, the browser service). The address comes from the
 * `urlEnv` variable (an explicit override, still supported for pointing at something other than
 * the gateway), else `<gateway>/<gatewayPath>`; the token from `tokenEnv`, else the service's
 * data/api.token, which it writes on its first start.
 */
export type LocalServiceConfig = { baseUrl: string; token: string }

// A service writes its token once on first start; it is read from disk until found, then kept.
const serviceTokens = new Map<string, string>()
function serviceToken(folder: string) {
  const known = serviceTokens.get(folder)
  if (known) return known
  const root = repositoryPath(join('infrastructure', folder))
  let token = ''
  if (root) { try { token = readFileSync(join(root, 'data', 'api.token'), 'utf8').trim() } catch { /* not started yet */ } }
  if (token) serviceTokens.set(folder, token)
  return token
}

export function localServiceConfig(service: { folder: string; gatewayPath: string; urlEnv: string; tokenEnv: string; gateway?: string }, env: Record<string, string | undefined> = process.env): LocalServiceConfig {
  const override = env[service.urlEnv]?.trim() ?? ''
  const baseUrl = override ? override.replace(/\/+$/, '') : `${service.gateway ?? gatewayBaseUrl(env)}/${service.gatewayPath}`
  const token = env[service.tokenEnv]?.trim() || serviceToken(service.folder)
  return { baseUrl, token }
}
