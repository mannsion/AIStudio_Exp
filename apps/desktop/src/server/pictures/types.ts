import type { PictureMetadata, PictureRef, StoredPicture } from '~/lib/pictures/types'
import type { FileStore } from '~/server/storage/file-store'

/**
 * The server side of pictures (src/lib/pictures/types.ts): each plugin registers one adapter per kind of picture it keeps (a source), and
 * vision, the judge, copies, drags, the generic picture routes and the `picture` attachment all go through the registry
 * (./registry.ts) instead of reading other plugins' files. Registration happens when the plugin's server module loads
 * (a hot reload replaces the source's adapter; the registry is a process singleton).
 */
export type PictureAdapter = {
  /** the `PictureRef.source` it answers for */
  source: string
  /** the plugin that owns those pictures (its readiness and workspace rules apply) */
  plugin: string
  /** the workspace store path prefixes its picture files live under (`scratch/images/`), so a saved path finds its record */
  prefixes: string[]
  /** the picture whose PNG is at this store path, or null (a thumbnail, a mask, any other file) */
  refOf(path: string): PictureRef | null
  /** the store path of the picture's PNG, or null when the ref is not one of its pictures */
  pathOf(ref: PictureRef): string | null
  /** everything about the picture (its record read now, the stored block merged in), or null when it is gone or unfinished */
  metadata(store: FileStore, ref: PictureRef): Promise<PictureMetadata | null>
  /**
   * Merges `patch` into the record's stored `picture` block through the plugin's own write queue (never outside it: a
   * keep, a rename or an edit may be writing the same record). Resolves false when the picture is gone.
   */
  update(store: FileStore, ref: PictureRef, patch: Partial<StoredPicture>): Promise<boolean>
}
