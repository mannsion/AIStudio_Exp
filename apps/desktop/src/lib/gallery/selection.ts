/**
 * The pure parts of a gallery's selection (components/gallery/virtual-grid.tsx `useGridSelection`): what a click does to
 * the selection, the keys between two tiles, and a picker's limit. Items are read through `GridItems`, so a plain array and
 * a list loaded a page at a time (a missing item reads `undefined`) work alike.
 */

/** A list a grid draws: an array, or anything with a length and an `at` (an item not loaded yet reads `undefined`). */
export type GridItems<T> = { readonly length: number; at(index: number): T | undefined }

/** The picked keys, and the one a Shift-click counts its range from. */
export type Selection = { ids: ReadonlySet<string>; anchor: string | null }

/** What a click on a tile does: selects it alone, adds or removes it (Ctrl/⌘), selects up to it (Shift). */
export type SelectMode = 'single' | 'toggle' | 'range'

export const NO_SELECTION: Selection = { ids: new Set<string>(), anchor: null }

/** The mode a click's modifier keys ask for. */
export function clickMode(event: { ctrlKey?: boolean; metaKey?: boolean; shiftKey?: boolean }): SelectMode {
  return event.ctrlKey || event.metaKey ? 'toggle' : event.shiftKey ? 'range' : 'single'
}

/** Where the item with this key is in the list; -1 when it is not there (or not loaded). */
export function indexOfKey<T>(items: GridItems<T>, getKey: (item: T) => string, key: string): number {
  for (let index = 0; index < items.length; index++) {
    const item = items.at(index)
    if (item !== undefined && getKey(item) === key) return index
  }
  return -1
}

/** The keys of every loaded item, in order. */
export function allKeys<T>(items: GridItems<T>, getKey: (item: T) => string): string[] {
  const keys: string[] = []
  for (let index = 0; index < items.length; index++) {
    const item = items.at(index)
    if (item !== undefined) keys.push(getKey(item))
  }
  return keys
}

/** The keys from one item to another, both included, in the list's order. Null when either is missing or part of the way is not loaded. */
export function keysBetween<T>(items: GridItems<T>, getKey: (item: T) => string, from: string, to: string): string[] | null {
  const a = indexOfKey(items, getKey, from), b = indexOfKey(items, getKey, to)
  if (a < 0 || b < 0) return null
  const keys: string[] = []
  for (let index = Math.min(a, b); index <= Math.max(a, b); index++) {
    const item = items.at(index)
    if (item === undefined) return null
    keys.push(getKey(item))
  }
  return keys
}

/**
 * The selection after a click on `key`. `between` is `keysBetween` the anchor and the key (only asked for in range mode):
 * a range with no anchor, or an anchor no longer in the list (`between` null), selects the key alone and makes it the anchor.
 * The selection is replaced by a new object only when it changes.
 */
export function selectKey(current: Selection, key: string, mode: SelectMode, between: readonly string[] | null): Selection {
  if (mode === 'toggle') {
    const ids = new Set(current.ids)
    if (!ids.delete(key)) ids.add(key)
    return { ids, anchor: key }
  }
  if (mode === 'range' && current.anchor && current.anchor !== key && between) return { ids: new Set(between), anchor: current.anchor }
  if (current.ids.size === 1 && current.ids.has(key) && current.anchor === key) return current
  return { ids: new Set([key]), anchor: key }
}

/** A picker's picks after a click on `key`: removed when picked; else added up to `max` (one pick: it replaces the last). */
export function pickKey(picked: readonly string[], key: string, max: number): readonly string[] {
  if (picked.includes(key)) return picked.filter((one) => one !== key)
  if (max === 1) return [key]
  return picked.length < max ? [...picked, key] : picked
}
