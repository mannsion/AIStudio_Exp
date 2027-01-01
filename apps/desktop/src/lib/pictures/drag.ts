import type { DraggedPicture, PictureMetadata } from './types'

/**
 * The one in-app drag of pictures: every source (gallery tiles, viewers, version strips, bins, the Import screen) puts a
 * list of `DraggedPicture` under this MIME type, and every target that takes pictures reads it. OS files are not pictures
 * of the app: only Image › Import takes them. React-free so sources, targets, the tree and tests share it.
 */
export const PICTURE_MIME = 'application/x-aistudio-picture'

const text = (value: unknown): value is string => typeof value === 'string' && value.length > 0
const record = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)

/** One item as it arrives from a drag (any JSON): the item when its shape holds, else null. The metadata and attachment are optional extras and are dropped alone when malformed. */
function readItem(value: unknown): DraggedPicture | null {
  if (!record(value) || !record(value.ref) || !text(value.ref.source) || !text(value.ref.ref)) return null
  if (typeof value.label !== 'string' || typeof value.thumbnailUrl !== 'string') return null
  const item: DraggedPicture = { ref: { source: value.ref.source, ref: value.ref.ref }, label: value.label, thumbnailUrl: value.thumbnailUrl }
  if (record(value.metadata) && value.metadata.schema === 'aistudio.picture/1') item.metadata = value.metadata as unknown as PictureMetadata
  if (record(value.attachment) && text(value.attachment.kind)) item.attachment = value.attachment as DraggedPicture['attachment']
  return item
}

/** Several pictures (a selection) drag as one JSON list. */
export function encodePictureDrag(items: readonly DraggedPicture[]): string {
  return JSON.stringify(items)
}

/** Reads back what `encodePictureDrag` wrote; never throws, and drops anything malformed. */
export function decodePictureDrag(raw: string): DraggedPicture[] {
  let parsed: unknown
  try { parsed = JSON.parse(raw) } catch { return [] }
  return (Array.isArray(parsed) ? parsed : [parsed]).flatMap((value) => {
    const item = readItem(value)
    return item ? [item] : []
  })
}

/** True when a drag carries pictures (safe in `dragover`, where `getData` is unavailable). */
export function isPictureDrag(event: { dataTransfer: DataTransfer | null }): boolean {
  return Boolean(event.dataTransfer?.types.includes(PICTURE_MIME))
}

/** True when a drag carries OS files (only Image › Import's drop zone takes those). */
export function isFileDrag(event: { dataTransfer: DataTransfer | null }): boolean {
  return Boolean(event.dataTransfer?.types.includes('Files'))
}

/** The pictures a place already holds: its picture sources and its own id (refs of those sources start with `<container>/`). */
export type OwnPictures = { sources: readonly string[]; container: string }

/** The dropped pictures that do not already live where they land (dropping a picture back onto its own place does nothing). */
export function fromElsewhere(items: readonly DraggedPicture[], own?: OwnPictures | null): DraggedPicture[] {
  if (!own) return [...items]
  return items.filter((item) => !(own.sources.includes(item.ref.source) && item.ref.ref.startsWith(`${own.container}/`)))
}
