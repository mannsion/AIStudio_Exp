import './builtin'
export { applyThemeColors, registerTheme, subscribeThemes, themeOf, themes } from './registry'
export type { ThemeColors, ThemePreset } from './types'

/** Which preset each mode uses (one remembered value, `app.themes`). */
export type ThemeChoice = { light: string; dark: string }
export const THEME_CHOICE_KEY = 'app.themes'
export const DEFAULT_THEME_CHOICE: ThemeChoice = { light: 'slate-light', dark: 'slate-dark' }
export const parseThemeChoice = (raw: unknown): ThemeChoice => {
  const value = raw && typeof raw === 'object' ? raw as Partial<ThemeChoice> : {}
  return { light: typeof value.light === 'string' ? value.light : DEFAULT_THEME_CHOICE.light, dark: typeof value.dark === 'string' ? value.dark : DEFAULT_THEME_CHOICE.dark }
}
