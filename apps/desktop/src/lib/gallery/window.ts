/**
 * The arithmetic of a gallery window (image-grid.tsx): square tiles in rows across the width, cells numbered from the
 * top left (the first `lead` cells are not images: the image being made), images loaded a page at a time.
 */

/** The space between tiles, and around them. */
export const TILE_GAP = 8
/** The bar under each tile's square, with its title. */
export const TILE_BAR = 28

/**
 * A row across `width` px: as many tiles as come nearest to `edge` px each, and the side (whole pixels) that fills the
 * row with the same `gap` between the tiles and at both ends, so a tile is a little bigger or smaller than asked and no
 * gutter is left over. At least one tile.
 */
export function gridFit(width: number, edge: number, gap = TILE_GAP): { columns: number; edge: number } {
  const columns = Math.max(1, Math.round((width - gap) / (edge + gap)))
  return { columns, edge: Math.max(1, Math.floor((width - gap * (columns + 1)) / columns)) }
}

/** The pages (`pageSize` images each) that hold images `first` to `last` (inclusive, clamped to what exists). */
export function pagesFor(first: number, last: number, pageSize: number, total: number): number[] {
  const from = Math.max(0, first)
  const to = Math.min(total - 1, last)
  if (to < from) return []
  const pages: number[] = []
  for (let page = Math.floor(from / pageSize); page <= Math.floor(to / pageSize); page++) pages.push(page)
  return pages
}

/** The row an image's cell is on. */
export const rowOfImage = (index: number, lead: number, columns: number) => Math.floor((index + lead) / columns)

/** The first image index on a row (it may be past the last image). */
export const firstImageOfRow = (row: number, lead: number, columns: number) => Math.max(0, row * columns - lead)

/** The thumbnail size for a tile: the smallest edge that covers it at the screen's pixel ratio, else the largest. */
export function thumbnailEdge(edge: number, pixelRatio: number, edges: readonly number[]): number {
  const needed = edge * Math.max(1, pixelRatio)
  return edges.find((value) => value >= needed) ?? edges.at(-1)!
}

/**
 * Where the keyboard cursor goes on a key, from image `index` of `total` with `columns` tiles a row (after `lead` cells)
 * and `rows` rows in view: ←/→ one image, ↑/↓ one row (↓ onto a shorter last row takes its last image; at the edges it
 * stays put), Page Up/Down a view of rows, Home/End the first and last image. Null for any other key, or when there is
 * nowhere to go.
 */
export function cursorTarget(key: string, index: number, total: number, columns: number, rows: number, lead = 0): number | null {
  if (!total) return null
  const last = total - 1
  const step = (offset: number, clamp: boolean) => {
    const next = index + offset
    if (next >= 0 && next <= last) return next
    return clamp ? Math.min(last, Math.max(0, next)) : null
  }
  switch (key) {
    case 'ArrowLeft': return step(-1, false)
    case 'ArrowRight': return step(1, false)
    case 'ArrowUp': return step(-columns, false)
    case 'ArrowDown': return step(columns, false) ?? (rowOfImage(index, lead, columns) < rowOfImage(last, lead, columns) ? last : null)
    case 'PageUp': return step(-columns * Math.max(1, rows), true)
    case 'PageDown': return step(columns * Math.max(1, rows), true)
    case 'Home': return 0
    case 'End': return last
    default: return null
  }
}

/** How many whole rows of `stride` px fit a view `height` px tall (at least one): what Page Up and Page Down step. */
export const visibleRows = (height: number, stride: number) => Math.max(1, Math.floor(height / stride))
