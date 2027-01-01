import { pluginModules } from '~/plugins/registry/client'
import { getPluginManifest } from '~/plugins/registry/manifests'
import type { Section } from './types'

export type { Section } from './types'

/** The installed features, each from its manifest (name, colors, home route) and client module (icon). */
export const sections: Section[] = pluginModules.map((module): Section => {
  const manifest = getPluginManifest(module.id)!
  return { id: manifest.sectionId, pluginId: module.id, label: manifest.navigationLabel ?? manifest.label, icon: module.icon, accent: manifest.colors, to: manifest.basePath, persistent: Boolean(module.Persistent) }
})

/** The tab group of locations outside every feature (settings, setup, documents). */
export const APP_TAB_GROUP = { id: 'app', label: 'Settings', accent: { light: '#6b7280', dark: '#9aa0aa' } } as const

/** The tab group a location belongs to: its feature, else the application group. */
export function tabGroupOf(path: string): string {
  return sectionForPath(path.split('?')[0]!)?.id ?? APP_TAB_GROUP.id
}

/** The feature whose routes contain `pathname`, if any. */
export function sectionForPath(pathname: string): Section | undefined {
  return sections.find((section) => pathname === section.to || pathname.startsWith(`${section.to}/`))
}
