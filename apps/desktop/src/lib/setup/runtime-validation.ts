import * as v from 'valibot'
import { desktopBootstrap } from '../policies/bootstrap'
import { serviceConnectionSchema, validateServiceConnection } from '../services/config'
const revision = v.pipe(v.string(), v.maxLength(desktopBootstrap.settings.documentBytes))
const credential = v.nullable(v.pipe(v.string(), v.maxLength(desktopBootstrap.secrets.valueChars), v.check((value) => Boolean(value.trim()) && !/[\u0000-\u001f\u007f]/.test(value), 'Enter a nonempty credential without control characters.')))
export const configureWeightroomSchema = v.strictObject({ revision, home: v.pipe(v.string(), v.minLength(1), v.maxLength(desktopBootstrap.settings.documentBytes)), credentials: v.optional(v.strictObject({ hf: v.optional(credential), civitai: v.optional(credential) })) })
export const configureServicesSchema = v.strictObject({
  revision, connections: v.pipe(v.record(v.string(), serviceConnectionSchema), v.check((connections) => {
    try { for (const [id, connection] of Object.entries(connections)) validateServiceConnection(id, connection); return true } catch { return false }
  }, 'Choose supported service connections and compute backends.')), credentials: v.optional(v.record(v.string(), credential)),
})
export function parseRuntimeRequest<T>(schema: v.GenericSchema<unknown, T>, value: unknown): T {
  const result = v.safeParse(schema, value)
  if (!result.success) throw new Error('Invalid runtime setup request.')
  return result.output
}
