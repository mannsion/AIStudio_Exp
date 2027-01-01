import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { hasComputeAdapter } from './compute/index.ts'
import * as v from 'valibot'
import { CONFIGURATION_OPTION_ID } from '../../contracts/configuration.ts'

const id = v.pipe(v.string(), v.regex(/^[a-z][a-z0-9-]*$/))
// Configuration field ids are also used as their saved-connection record keys; camelCase ids read better there than service/group ids do.
const fieldId = v.pipe(v.string(), v.regex(/^[a-z][a-zA-Z0-9]*$/))
const port = v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(65535))
const host = v.pipe(v.string(), v.regex(/^[a-zA-Z0-9.:-]+$/))
const path = v.pipe(v.string(), v.regex(/^\/[a-z0-9/_-]*$/), v.check((value) => !value.includes('//')))
const routePath = v.union([v.literal(''), path])
const environment = v.pipe(v.string(), v.regex(/^[A-Z][A-Z0-9_]*$/))
// Timer implementations accept a signed 32-bit millisecond delay; operational values come from disk.
const duration = v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(2 ** 31 - 1))
const healthCondition = v.strictObject({ path: v.pipe(v.array(v.pipe(v.string(), v.minLength(1))), v.minLength(1)), equals: v.union([v.string(), v.number(), v.boolean(), v.null()]) })
const healthMatch = v.strictObject({ statuses: v.pipe(v.array(v.pipe(v.number(), v.integer(), v.minValue(100), v.maxValue(599))), v.minLength(1)), conditions: v.array(healthCondition) })
const httpHealth = v.strictObject({ path, kind: v.picklist(['text', 'ok', 'status', 'array', 'conditions']), field: v.nullable(v.string()), readyConditions: v.array(healthCondition), loading: v.array(healthMatch), unavailable: v.array(healthMatch), errors: v.array(healthMatch) })
const health = v.union([httpHealth, v.strictObject({ kind: v.literal('docker') })])
const schema = v.strictObject({
  version: v.literal(1),
  app: v.strictObject({ host, port }),
  gateway: v.strictObject({ host, port, publicHost: host }),
  conductor: v.strictObject({ host, port }),
  docker: v.strictObject({ project: id, socket: v.string(), stackRoot: v.string(), controllerService: id, identityProbeImage: v.pipe(v.string(), v.minLength(1)) }),
  timings: v.strictObject({ pollMs: duration, healthTimeoutMs: duration, dockerTimeoutMs: duration, requestTimeoutMs: duration, commandTimeoutMs: duration, readinessTimeoutMs: duration, cacheMs: duration }),
  limits: v.strictObject({ healthResponseBytes: v.pipe(v.number(), v.integer(), v.minValue(1)), probeParallelism: v.pipe(v.number(), v.integer(), v.minValue(1)), configurationChars: v.pipe(v.number(), v.integer(), v.minValue(1)), composeOutputBytes: v.pipe(v.number(), v.integer(), v.minValue(1)), launcherDiagnosticChars: v.pipe(v.number(), v.integer(), v.minValue(1)) }),
  groups: v.record(id, v.array(id)),
  services: v.array(v.strictObject({
    id, label: v.string(), containerRequired: v.boolean(), dependencies: v.array(id), route: v.strictObject({ path: routePath, apiBasePath: routePath, ui: v.boolean() }),
    allowedModes: v.pipe(v.array(v.picklist(['local', 'remote', 'disabled'])), v.minLength(1)),
    health,
    remoteHealth: v.optional(httpHealth),
    loadsModel: v.boolean(),
    libraryMounts: v.optional(v.array(v.strictObject({ target: v.pipe(v.string(), v.regex(/^\//)), path: v.string() })), []),
    configuration: v.array(v.strictObject({ id: fieldId, label: v.string(), environment, required: v.boolean(), kind: v.picklist(['model-file', 'text', 'directory', 'options']), extensions: v.array(v.string()),
      // An options field's choices (contracts/configuration.ts); only that kind declares them.
      options: v.optional(v.array(v.strictObject({ id: v.pipe(v.string(), v.regex(CONFIGURATION_OPTION_ID)), label: v.pipe(v.string(), v.minLength(1)), detail: v.string() }))),
      // A model file's Weightroom compatibility target, its role within that target ('model', the default, or 'projector') and a 'model' role's suggested Hugging Face search.
      library: v.optional(v.strictObject({ target: v.pipe(v.string(), v.minLength(1)), role: v.optional(v.picklist(['model', 'projector']), 'model'), search: v.optional(v.strictObject({ query: v.pipe(v.string(), v.minLength(1)), library: v.optional(v.string()), task: v.optional(v.string()) })) })) })),
    hardware: v.nullable(v.strictObject({ allowed: v.array(v.picklist(['nvidia', 'cpu'])), exclusive: v.boolean(), environment, backendEnvironment: environment, defaultBackend: id, computeBackends: v.array(v.strictObject({ id, label: v.string(), available: v.boolean() })) })),
  })),
})

export type StartupBootstrap = v.InferOutput<typeof schema>
export type ServiceDefinition = StartupBootstrap['services'][number]

export function parseStartupBootstrap(value: unknown): StartupBootstrap {
  const config = v.parse(schema, value)
  const services = new Map(config.services.map((service) => [service.id, service]))
  for (const service of config.services) if (service.hardware) {
    const hardware = service.hardware
    if (new Set(hardware.computeBackends.map((backend) => backend.id)).size !== hardware.computeBackends.length) throw new Error('Compute backend identifiers must be unique per service.')
    if (!hardware.computeBackends.some((backend) => backend.id === hardware.defaultBackend && backend.available)) throw new Error('The default compute backend must be available.')
    if (hardware.computeBackends.some((backend) => backend.available && !hasComputeAdapter(backend.id))) throw new Error('An available compute backend has no installed launch adapter.')
  }
  if (services.size !== config.services.length) throw new Error('Startup service IDs must be unique.')
  for (const service of config.services) {
    const modelFields = service.configuration.filter((field) => field.kind === 'model-file' && field.library?.role === 'model')
    if (modelFields.length > 1) throw new Error('A service can have at most one model-role model file.')
    for (const field of modelFields) if (!field.library!.search) throw new Error('A model-role model file requires a Hugging Face search.')
    for (const field of service.configuration) {
      if ((field.kind === 'options') !== Boolean(field.options?.length)) throw new Error('Options fields, and only they, declare their options.')
      if (field.kind === 'options' && field.required) throw new Error('An options field is optional: selecting none is valid.')
      if (field.options && new Set(field.options.map((option) => option.id)).size !== field.options.length) throw new Error('A field\'s option identifiers must be unique.')
    }
  }
  for (const service of config.services) for (const mount of service.libraryMounts) if (mount.path.startsWith('/') || mount.path.includes('\\') || mount.path.split('/').some((part) => part === '..' || part === '.')) throw new Error('Library mounts must use safe relative paths.')
  for (const service of config.services) if (!service.containerRequired && (service.hardware || service.health.kind === 'docker')) throw new Error('Hardware allocation and Docker health checks require a managed container.')
  for (const service of config.services) if (service.allowedModes.includes('remote') && !service.remoteHealth) throw new Error('A remote-capable service requires an explicit remote readiness strategy.')
  for (const group of Object.values(config.groups)) for (const id of group) if (!services.has(id)) throw new Error('Unknown service in a startup group.')
  for (const id of [...(config.groups.bootstrap ?? []), ...(config.groups.unlock ?? [])]) if (services.get(id)!.allowedModes.join() !== 'local') throw new Error('Bootstrap services must remain local.')
  if (!(config.groups.bootstrap?.length) || !(config.groups.unlock?.length) || !(config.groups.foundation?.length)) throw new Error('Startup requires bootstrap, foundation and unlock service groups.')
  if (config.groups.foundation.some((id) => !config.groups.bootstrap.includes(id)) || config.groups.unlock.some((id) => !config.groups.foundation.includes(id))) throw new Error('Foundation services must belong to bootstrap, and unlock services must belong to the foundation.')
  const foundationOrder = new Map(config.groups.foundation.map((id, index) => [id, index]))
  if (foundationOrder.size !== config.groups.foundation.length) throw new Error('Foundation service IDs must be unique.')
  for (const [id, index] of foundationOrder) {
    const service = services.get(id)!
    if (service.health.kind === 'docker') throw new Error('Foundation readiness requires a public HTTP strategy.')
    if (service.dependencies.some((dependency) => !foundationOrder.has(dependency) || foundationOrder.get(dependency)! >= index)) throw new Error('Foundation services must be ordered after their foundation dependencies.')
  }
  const visiting = new Set<string>()
  const done = new Set<string>()
  function visit(id: string) {
    if (done.has(id)) return
    if (visiting.has(id)) throw new Error('Startup service dependencies contain a cycle.')
    const service = services.get(id)
    if (!service) throw new Error('Unknown startup service dependency.')
    visiting.add(id)
    for (const dependency of service.dependencies) visit(dependency)
    visiting.delete(id)
    done.add(id)
  }
  for (const id of services.keys()) visit(id)
  return config
}

export async function readStartupBootstrap(root: string): Promise<StartupBootstrap> {
  return parseStartupBootstrap(JSON.parse(await readFile(join(root, 'infrastructure', 'configuration', 'bootstrap', 'startup.json'), 'utf8')))
}

function configuredPort(text: string, key: string): number | null {
  const line = text.split(/\r?\n/).find((line) => new RegExp(`^\\s*${key}\\s*=`).test(line))
  if (!line) return null
  const raw = line.slice(line.indexOf('=') + 1).trim().replace(/^["']|["']$/g, '')
  const value = Number(raw)
  if (!Number.isInteger(value) || value < 1 || value > 65535) throw new Error(`The configured ${key} port is invalid.`)
  return value
}

const address = (host: string, port: number) => `http://${host.includes(':') ? `[${host}]` : host}:${port}`

/** One published gateway; app and Conductor addresses are Docker-network-only. */
export function startupNetwork(config: StartupBootstrap, gatewayLocalEnv = '') {
  const gatewayPort = configuredPort(gatewayLocalEnv, 'AISTUDIO_GATEWAY_PORT') ?? configuredPort(gatewayLocalEnv, 'AISTUDIO_PORT') ?? config.gateway.port
  return {
    appPort: config.app.port, gatewayPort,
    app: address(config.gateway.publicHost, gatewayPort), gateway: address(config.gateway.host, config.gateway.port), notice: null,
  }
}

export async function readStartupNetwork(root: string, config: StartupBootstrap) {
  const file = join(root, 'infrastructure', 'configuration', 'services', 'traefik', 'local.env')
  let content = ''
  try { content = await readFile(file, 'utf8') } catch (error) { if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error }
  return startupNetwork(config, content)
}

export function serviceEndpoint(config: StartupBootstrap, id: string, gateway: string): string {
  const service = config.services.find((service) => service.id === id)
  if (!service) throw new Error('Unknown service endpoint.')
  return `${gateway.replace(/\/+$/, '')}${service.route.path}${service.route.apiBasePath}`
}
