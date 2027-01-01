import * as v from 'valibot'
import { pluginManifests } from '~/plugins/registry/manifests'

export type PluginSettings = { entries: Record<string, { enabled: boolean }> }
export const pluginSettingsSchema = v.strictObject({ entries: v.record(v.string(), v.strictObject({ enabled: v.boolean() })) })
export function parsePluginSettings(value: unknown): PluginSettings {
  const settings = v.parse(pluginSettingsSchema, value)
  for (const id of Object.keys(settings.entries)) if (!pluginManifests.some((plugin) => plugin.id === id)) throw new Error(`Plugin ${id} is not installed.`)
  for (const plugin of pluginManifests) if (!Object.hasOwn(settings.entries, plugin.id)) throw new Error(`Plugin settings are missing: ${plugin.id}.`)
  return settings
}
