import * as v from 'valibot'
import type { AppCatalog } from '~/lib/catalog/schema'
import type { AppPolicies } from '~/lib/policies/schema'
import { imageCreationSchemaEntries } from '../image-edit/make/contracts/settings'

/** Registered data fragments preserve their existing settings/export paths. */
export const pluginCatalogSchemaEntries = {}
export type PluginCatalogValues = { [Key in keyof typeof pluginCatalogSchemaEntries]: v.InferOutput<(typeof pluginCatalogSchemaEntries)[Key]> }

export function createPluginCreationSchema(catalog: AppCatalog, policies: AppPolicies) {
  return v.strictObject({ ...imageCreationSchemaEntries(policies) })
}

export function pluginSettingsClaims(catalog: AppCatalog, policies: AppPolicies) {
  return [
    { owner: 'image-edit', document: 'workspace/creation', fields: Object.keys(imageCreationSchemaEntries(policies)) },
  ] as const
}

export function validatePluginSettingsDocument(id: string, value: unknown, catalog: AppCatalog, policies: AppPolicies): boolean {
  if (id !== 'workspace/creation') return false
  v.parse(createPluginCreationSchema(catalog, policies), value)
  return true
}
