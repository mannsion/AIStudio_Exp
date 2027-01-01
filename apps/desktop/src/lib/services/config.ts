import * as v from 'valibot'
import bootstrap from '../../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }
import type { ServiceConnection, ServiceSettings } from '../../../../../infrastructure/conductor/contracts/setup'
import { validateAllocation } from '../../../../../infrastructure/conductor/contracts/gpu'
import { validateComputeSelection } from '../../../../../infrastructure/conductor/contracts/compute'
import { configurationProblem, isSetupEvidence } from '../../../../../infrastructure/conductor/contracts/configuration'
export type { ComputeDevice, ServiceConnection, ServiceSettings } from '../../../../../infrastructure/conductor/contracts/setup'
const serviceDefinitions = bootstrap.services.map((service) => ({ ...service, hardware: service.hardware ? { ...service.hardware, allowed: service.hardware.allowed as ('nvidia' | 'cpu')[] } : null }))

const device = v.nullable(v.variant('kind', [v.strictObject({ kind: v.literal('cpu') }), v.strictObject({ kind: v.literal('nvidia'), id: v.pipe(v.string(), v.minLength(1)) })]))
export const serviceConnectionSchema = v.strictObject({ mode: v.picklist(['local', 'remote', 'disabled']), url: v.string(), device, computeBackend: v.nullable(v.pipe(v.string(), v.minLength(1))), configuration: v.record(v.string(), v.string()) })
export const serviceSettingsSchema = v.strictObject({ connections: v.record(v.string(), serviceConnectionSchema) })

/** Capabilities are operator-owned registry data; unsupported remote modes fail on save. */
export function parseServiceSettings(value: unknown): ServiceSettings {
  const settings = v.parse(serviceSettingsSchema, value)
  for (const [id, connection] of Object.entries(settings.connections)) {
    validateServiceConnection(id, connection)
  }
  validateAllocation({ services: serviceDefinitions }, settings.connections)
  for (const service of bootstrap.services) if (!settings.connections[service.id]) throw new Error(`Missing service configuration: ${service.id}. Restore current defaults.`)
  return settings
}

export function validateServiceConnection(id: string, connection: ServiceConnection) {
  const service = serviceDefinitions.find((item) => item.id === id)
  if (!service) throw new Error(`Unknown service: ${id}.`)
  if (!(service.allowedModes as readonly string[]).includes(connection.mode)) throw new Error(`${service.label} does not support ${connection.mode} mode.`)
  validateComputeSelection(service, connection)
  if (connection.mode === 'remote') {
    const url = new URL(connection.url)
    if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash) throw new Error('Use an HTTP(S) service URL without credentials, query parameters, or fragments.')
    if (connection.device) throw new Error('Remote services do not reserve a local GPU.')
  } else if (connection.url) throw new Error('Only remote services have a custom URL.')
  if (connection.mode === 'disabled' && connection.device) throw new Error('Disabled services cannot reserve a GPU.')
  if (connection.device && (!service.hardware || !(service.hardware.allowed as readonly string[]).includes(connection.device.kind))) throw new Error(`${service.label} does not support that compute device.`)
  const fields = service.configuration.map((field) => field.id)
  if (Object.keys(connection.configuration).sort().join() !== [...fields].sort().join()) throw new Error(`${service.label} configuration has missing or unknown fields.`)
  for (const field of service.configuration) {
    const problem = configurationProblem(field, connection.configuration[field.id], bootstrap.limits.configurationChars)
    if (problem) throw new Error(problem)
  }
}

export const serviceCredentialId = (id: string) => `services.${id}.apiKey`

/**
 * A connection as setup evidence (runtime and plugin setup fingerprints): unset optional configuration fields are left
 * out, so declaring a new optional field (the vision projector) doesn't invalidate completed setups, while choosing a
 * value changes the evidence like any other selection. Tuning fields (ComfyUI's optimizations) are never evidence.
 */
export function connectionEvidence(id: string, connection: ServiceConnection | undefined): ServiceConnection | undefined {
  if (!connection) return connection
  const fields = serviceDefinitions.find((service) => service.id === id)?.configuration ?? []
  const optional = new Set(fields.filter((field) => !field.required).map((field) => field.id))
  const ignored = new Set(fields.filter((field) => !isSetupEvidence(field)).map((field) => field.id))
  return { ...connection, configuration: Object.fromEntries(Object.entries(connection.configuration).filter(([field, value]) => !ignored.has(field) && (value || !optional.has(field)))) }
}
