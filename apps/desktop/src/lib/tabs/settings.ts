import * as v from 'valibot'
import type { AppPolicies } from '../policies/schema'

/**
 * How the center's tabs behave. App settings hold the defaults; a workspace may override any
 * of them in workspace/settings; the effective value is the workspace's, else the global app's.
 */
export type TabSettings = {
  /** opening something replaces the preview tab instead of adding a tab (double-click a tab to keep it); off: tabs stay until closed */
  preview: boolean
  /** at most this many tabs; the least recently used unpinned or pinned ones close first, never the active one */
  limit: number
}

export const createTabSettingsOverrideSchema = (policies: AppPolicies) => v.partial(v.strictObject({
  preview: v.boolean(),
  limit: v.pipe(v.number(), v.integer(), v.minValue(policies.validation.tabLimit.min), v.maxValue(policies.validation.tabLimit.max)),
}))

export type TabSettingsOverride = Partial<TabSettings>

/** App defaults (possibly from an older settings file) overlaid by a workspace's overrides. */
export function resolveTabSettings(app: TabSettings, workspace?: TabSettingsOverride): TabSettings {
  return { ...app, ...workspace }
}
