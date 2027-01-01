export type ThemeMode = 'light' | 'dark' | 'system'

/** The start screens follow the OS; the saved preference applies once the settings are read. */
export const themeBoot =
  `(function(){try{var d=matchMedia("(prefers-color-scheme: dark)").matches;document.documentElement.classList.toggle("dark",d);document.documentElement.style.colorScheme=d?"dark":"light";}catch(e){}})();`

export function prefersDark() {
  return globalThis.matchMedia('(prefers-color-scheme: dark)').matches
}

export function isDark(theme: ThemeMode) {
  if (theme === 'dark') return true
  if (theme === 'light') return false
  if (typeof globalThis.matchMedia !== 'function') return false
  return prefersDark()
}

export function applyTheme(theme: ThemeMode) {
  const dark = isDark(theme)
  document.documentElement.classList.toggle('dark', dark)
  document.documentElement.style.colorScheme = dark ? 'dark' : 'light'
}

export function readCanvasClear() {
  const raw = getComputedStyle(document.documentElement)
    .getPropertyValue('--background')
    .trim()
  const hex = raw.replace('#', '')
  const value = Number.parseInt(hex, 16)
  if (!Number.isFinite(value) || hex.length !== 6) {
    return { r: 0.067, g: 0.075, b: 0.082, a: 1 }
  }
  return {
    r: ((value >> 16) & 255) / 255,
    g: ((value >> 8) & 255) / 255,
    b: (value & 255) / 255,
    a: 1,
  }
}
