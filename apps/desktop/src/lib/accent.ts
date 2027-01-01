import type { CSSProperties } from 'react'

/** An identity color for each theme (#rrggbb). */
export type AccentColors = { light: string; dark: string }

/** Inline style that makes `var(--group)` this accent in the current theme (CSS `light-dark()` follows color-scheme). */
export function accentStyle(accent: AccentColors): CSSProperties {
  return { '--group': `light-dark(${accent.light}, ${accent.dark})` } as CSSProperties
}
