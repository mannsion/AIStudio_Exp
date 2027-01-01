import * as v from 'valibot'
import bootstrap from '../../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }

const id = v.pipe(v.string(), v.regex(/^[a-z][a-z0-9-]*$/))
const ids = v.pipe(v.array(id), v.check((values) => new Set(values).size === values.length, 'Startup selections must be unique.'))

export const startupSettingsSchema = v.strictObject({
  required: v.boolean(),
  requiredServices: ids,
  libraryService: id,
  libraryCredentials: v.pipe(v.array(v.picklist(['hf', 'civitai'])), v.check((values) => new Set(values).size === values.length, 'Library credentials must be unique.')),
})

export type StartupSettings = v.InferOutput<typeof startupSettingsSchema>

export function parseStartupSettings(value: unknown): StartupSettings {
  const result = v.parse(startupSettingsSchema, value)
  const services = new Map(bootstrap.services.map((service) => [service.id, service]))
  if (result.requiredServices.some((id) => !services.has(id))) throw new Error('Runtime startup references an unknown service.')
  const library = services.get(result.libraryService)
  if (!library || !bootstrap.groups.provisioning.includes(library.id) || library.allowedModes.join() !== 'local' || !library.configuration.some((field) => field.id === 'home' && field.kind === 'directory')) throw new Error('The model library role requires the configured local provisioning adapter.')
  return result
}
