import * as v from 'valibot'
import { createPluginCreationSchema } from '~/plugins/registry/settings'
import type { AppCatalog } from '../catalog/schema'
import type { AppPolicies } from '../policies/schema'

export const createCreationSettingsSchema = createPluginCreationSchema

export type CreationSettings = v.InferOutput<ReturnType<typeof createCreationSettingsSchema>>

export function parseCreationSettings(value: unknown, catalog: AppCatalog, policies: AppPolicies): CreationSettings {
  return v.parse(createCreationSettingsSchema(catalog, policies), value)
}
