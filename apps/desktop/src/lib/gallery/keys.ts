/** The keys a gallery answers (components/gallery/virtual-grid.tsx `useGridKeys`): which keys move the cursor, which act. */

export const NAVIGATION_KEYS: ReadonlySet<string> = new Set(['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End'])

/** What a key asks of a gallery. */
export type GridKeyIntent = 'selectAll' | 'clear' | 'delete' | 'open' | 'toggle' | 'move'

/** The intent of a key (`ctrl`: Ctrl or ⌘ held), or null for a key the gallery leaves alone. */
export function gridKeyIntent(key: string, ctrl: boolean): GridKeyIntent | null {
  if (ctrl && key.toLowerCase() === 'a') return 'selectAll'
  if (key === 'Escape') return 'clear'
  if (key === 'Delete' || key === 'Backspace') return 'delete'
  if (key === 'Enter') return 'open'
  if (key === ' ') return 'toggle'
  return NAVIGATION_KEYS.has(key) ? 'move' : null
}
