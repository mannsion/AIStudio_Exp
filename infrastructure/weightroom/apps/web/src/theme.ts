import { readPersistentState, writePersistentState } from '@weightroom/ui'

export type ThemeMode = 'light' | 'dark'

const THEME_KEY = 'app.theme'
/** where the theme was kept before every UI setting moved to the shared persistent state */
const LEGACY_THEME_KEY = 'weightroom.theme'

function isTheme(value: unknown): value is ThemeMode {
  return value === 'light' || value === 'dark'
}

/** The theme chosen here before, else the system's. */
export function readTheme(): ThemeMode {
  const saved = readPersistentState<unknown>(THEME_KEY, undefined)
  if (isTheme(saved)) return saved
  try {
    const legacy = localStorage.getItem(LEGACY_THEME_KEY)
    if (isTheme(legacy)) return legacy
  } catch {
    // storage unavailable — fall through to the media query
  }
  return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
}

export function applyTheme(theme: ThemeMode): void {
  document.documentElement.classList.toggle('dark', theme === 'dark')
  document.documentElement.style.colorScheme = theme
}

/** A theme the person picked: applied and remembered. */
export function chooseTheme(theme: ThemeMode): void {
  applyTheme(theme)
  writePersistentState(THEME_KEY, theme)
}
