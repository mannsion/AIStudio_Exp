import type { PlaceRole } from '../contracts/targets'
import type { MediaItem, ScratchParts, ScratchRow, ScratchRowMedia, ScratchSession } from '../contracts/types'
import { mediaUses, moveGuide, placeMedia, type PlaceOptions, unplace, withoutMedia } from './place'
import { opensScene, rowParts } from './rows'

/**
 * Putting bin items into a row of the string and taking them out: the page's drops and Bit's tools share these. A row is placed
 * into through all its own inputs (`rowParts`), so the draft's rules (`placeMedia`: kinds, H3's counts, times inside the clip)
 * apply as they are; start and end pictures sit beside references (the row pins them when it renders). Pure; a refusal is a sentence.
 */

/** Why a row does not take `role`, or null: a row continues the row above by itself, and only a row that opens a scene (row 1, a new scene) opens on a picture of its own. */
export function rowRoleProblem(role: PlaceRole, firstRow: boolean): string | null {
  if (role === 'continue') return 'A row continues the row above by itself (its chosen take): there is nothing to place for that.'
  if (role === 'first' && !firstRow) return 'Only row 1 and a new scene open on a picture of their own: this row starts on the end of the row above. Pin the picture later in the clip (guide) or at its end (last), or make the row a new scene first.'
  return null
}

/** The row's own inputs as the draft's parts (its start picture on a row that opens a scene). */
const viewOf = (row: ScratchRow, firstRow: boolean): ScratchParts => rowParts(row, firstRow)

/** The row after `parts` (its own inputs) changed. */
function withParts(row: ScratchRow, parts: ScratchParts, firstRow: boolean, test = false): ScratchRow {
  const media: ScratchRowMedia = { last: parts.last, guides: parts.guides, audioAt: parts.audioAt, pictures: parts.pictures, videos: parts.videos, audios: parts.audios, control: parts.control }
  const first = firstRow ? parts.first : row.first
  // a new opening picture makes the row's takes old: the next finished take is the one it uses (an H3Test video keeps the take the user made active)
  return { ...row, first, ...(first !== row.first && !test ? { chosenTakeId: null } : {}), media }
}

/** Puts `media` into row `rowId` in `role` (and `options`: a guide's time, a reference's name and use…). */
export function placeInRow(session: ScratchSession, rowId: string, media: MediaItem, role: PlaceRole, options: PlaceOptions = {}): { row: ScratchRow } | { problem: string } {
  const index = session.rows.findIndex((item) => item.id === rowId)
  if (index < 0) return { problem: 'There is no such row.' }
  const row = session.rows[index]!
  // row 1, a new scene and an H3Test shot open on a picture of their own
  const opens = opensScene(session, row)
  const refused = rowRoleProblem(role, opens)
  if (refused) return { problem: refused }
  const placed = placeMedia(viewOf(row, opens), media, role, { ...options, at: options.at ?? undefined })
  if ('problem' in placed) return placed
  return { row: withParts(row, placed.parts, opens, session.kind === 'test') }
}

/** Takes `role` (one item at `index` of a list, else all of it) out of row `rowId`. */
export function unplaceInRow(session: ScratchSession, rowId: string, role: PlaceRole, index?: number): ScratchRow {
  const at = session.rows.findIndex((item) => item.id === rowId)
  const row = session.rows[at]
  if (!row) throw new Error('There is no such row.')
  const opens = opensScene(session, row)
  return withParts(row, unplace(viewOf(row, opens), role, index), opens, session.kind === 'test')
}

/** Moves guide `index` of row `rowId` to `at` seconds. */
export function retimeRowGuide(session: ScratchSession, rowId: string, index: number, at: number): ScratchRow {
  const position = session.rows.findIndex((item) => item.id === rowId)
  const row = session.rows[position]
  if (!row) throw new Error('There is no such row.')
  const opens = opensScene(session, row)
  return withParts(row, moveGuide(viewOf(row, opens), index, Math.min(at, row.seconds)), opens, session.kind === 'test')
}

/** Where the rows use a media item (both modes' inputs): row number, role and position. */
export function rowMediaUses(session: ScratchSession, mediaId: string): { row: number; role: PlaceRole; index: number | null }[] {
  return session.rows.flatMap((row, at) => {
    const all: ScratchParts = { first: row.first, continueFrom: null, ...row.media }
    return mediaUses(all, mediaId).map((use) => ({ row: at + 1, ...use }))
  })
}

/** Every row without a media item (a deleted one), in both modes' inputs. */
export function rowsWithoutMedia(rows: ScratchRow[], mediaId: string): ScratchRow[] {
  return rows.map((row) => {
    if (row.first !== mediaId && !mediaUses({ first: null, continueFrom: null, ...row.media }, mediaId).length) return row
    const parts = withoutMedia({ first: row.first, continueFrom: null, ...row.media }, mediaId)
    return { ...row, first: parts.first, media: { last: parts.last, guides: parts.guides, audioAt: parts.audioAt, pictures: parts.pictures, videos: parts.videos, audios: parts.audios, control: parts.control } }
  })
}
