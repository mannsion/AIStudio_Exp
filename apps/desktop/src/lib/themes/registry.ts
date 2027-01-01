import type { ThemeColors, ThemePreset } from './types'

/**
 * The color themes the app offers. Built-ins register in builtin.ts; anything else (a plugin, a user theme) calls `registerTheme`
 * with a preset of its own. A preset with colors is applied by setting the app's CSS variables on <html>; one without uses the
 * base theme of its mode from styles/app.css.
 */
const presets = new Map<string, ThemePreset>()
const listeners = new Set<() => void>()
let list: readonly ThemePreset[] = []

export function registerTheme(preset: ThemePreset): () => void {
  presets.set(preset.id, preset)
  list = [...presets.values()]
  for (const listener of listeners) listener()
  return () => { if (presets.get(preset.id) === preset) { presets.delete(preset.id); list = [...presets.values()]; for (const listener of listeners) listener() } }
}

export const themes = (): readonly ThemePreset[] => list
export const themeOf = (id: string | null | undefined): ThemePreset | undefined => id ? presets.get(id) : undefined
export const subscribeThemes = (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener) } }

/** The CSS variables a preset sets, from its few colors. */
function variables(colors: ThemeColors): Record<string, string> {
  const c = colors
  return {
    background: c.background, foreground: c.foreground, card: c.card, 'card-foreground': c.foreground, popover: c.popover, 'popover-foreground': c.foreground,
    primary: c.primary, 'primary-foreground': c.primaryForeground, secondary: c.secondary, 'secondary-foreground': c.foreground, muted: c.muted,
    'muted-foreground': c.mutedForeground, accent: c.accent, 'accent-foreground': c.foreground, destructive: c.destructive, border: c.border, input: c.input,
    ring: c.primary, sidebar: c.sidebar, 'sidebar-foreground': c.foreground, 'sidebar-primary': c.primary, 'sidebar-primary-foreground': c.primaryForeground,
    'sidebar-accent': c.sidebarAccent, 'sidebar-accent-foreground': c.sidebarAccentForeground, 'sidebar-border': c.border, 'sidebar-ring': c.primary,
  }
}
const ALL_VARIABLES = Object.keys(variables({} as ThemeColors))

/** Applies a preset's colors (or clears them back to the base theme of its mode). */
export function applyThemeColors(preset: ThemePreset | undefined): void {
  if (typeof document === 'undefined') return
  const style = document.documentElement.style
  for (const name of ALL_VARIABLES) style.removeProperty(`--${name}`)
  if (!preset?.colors) return
  for (const [name, value] of Object.entries(variables(preset.colors))) style.setProperty(`--${name}`, value)
}
