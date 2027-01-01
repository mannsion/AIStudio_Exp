/** The pure rules of `NumberBox` (components/ui/number-input.tsx), kept apart so they test without React. */

export type NumberRules = { min?: number; max?: number; snap?: number; integer?: boolean }

/** A typed text as a number, or null when it is empty or not finite. */
export function parseNumber(text: string): number | null {
  if (!text.trim()) return null
  const number = Number(text)
  return Number.isFinite(number) ? number : null
}

const tidy = (value: number) => Number(value.toPrecision(12))

/** Snaps to the nearest multiple of `snap` (or a whole number), then clamps; a bound that is off the grid steps inward onto it. */
export function normalizeNumber(value: number, { min, max, snap, integer }: NumberRules): number {
  let next = value
  const grid = snap && snap > 0 ? snap : integer ? 1 : 0
  if (grid) next = Math.round(next / grid) * grid
  if (min !== undefined && next < min) next = grid ? Math.ceil(min / grid) * grid : min
  if (max !== undefined && next > max) next = grid ? Math.floor(max / grid) * grid : max
  return tidy(next)
}

/** The text to show for a stored value. */
export const numberText = (value: number | null | undefined) => value === null || value === undefined ? '' : String(value)

/** What a commit of `text` does: the new value to store, or null when nothing changes (empty, invalid or the same). */
export function commitNumber(text: string, stored: number | null | undefined, rules: NumberRules): number | null {
  const parsed = parseNumber(text)
  if (parsed === null) return null
  const next = normalizeNumber(parsed, rules)
  return next === stored ? null : next
}

/**
 * What a commit does when an empty field may be stored (`allowEmpty`): an empty text commits null (unless null is stored already);
 * otherwise the same as `commitNumber`. `commit: false` means nothing changes and the field goes back to the stored value.
 */
export function resolveCommit(text: string, stored: number | null | undefined, rules: NumberRules, allowEmpty = false): { commit: false } | { commit: true; value: number | null } {
  if (allowEmpty && !text.trim()) return stored === null || stored === undefined ? { commit: false } : { commit: true, value: null }
  const next = commitNumber(text, stored, rules)
  return next === null ? { commit: false } : { commit: true, value: next }
}
