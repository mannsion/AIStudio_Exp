import { processSingleton } from '../process-singleton'
import { copiedPicture } from '~/lib/pictures/carry'
import { pictureKey, type PictureMetadata, type PictureRef, type StoredPicture } from '~/lib/pictures/types'
import type { FileStore } from '../storage/file-store'
import type { PictureAdapter } from './types'

/** The largest PNG read back from a store through the registry. */
const PICTURE_MAX_BYTES = 256 * 1024 * 1024

/** One adapter per source for the whole process (a hot reload registers again and replaces; it never makes a second map). */
const adapters = processSingleton('pictures.adapters', () => new Map<string, PictureAdapter>())

export function registerPictureAdapter(adapter: PictureAdapter): void {
  adapters.set(adapter.source, adapter)
}

export function pictureAdapter(source: string): PictureAdapter | null {
  return adapters.get(source) ?? null
}

/** The adapter whose prefix the path is under and which names a picture at it (a thumbnail or a mask is none). */
export function pictureAt(path: string): { adapter: PictureAdapter; ref: PictureRef } | null {
  for (const adapter of adapters.values()) {
    if (!adapter.prefixes.some((prefix) => path.startsWith(prefix))) continue
    const ref = adapter.refOf(path)
    if (ref) return { adapter, ref }
  }
  return null
}

export async function readPicture(store: FileStore, ref: PictureRef): Promise<{ png: Uint8Array; metadata: PictureMetadata } | null> {
  const adapter = pictureAdapter(ref.source)
  const path = adapter?.pathOf(ref)
  if (!adapter || !path) return null
  const [png, metadata] = await Promise.all([store.read(path, PICTURE_MAX_BYTES), pictureMetadata(store, ref)])
  return png && metadata ? { png, metadata } : null
}

/**
 * A picture's metadata from any source. A picture analysed before vision lived in its record keeps its result in an old
 * `<path>.vision.json` sidecar: that is folded into the record here (vision's `readVision` moves it and deletes the file),
 * so every reader, a copy included, sees the vision it already has.
 */
export async function pictureMetadata(store: FileStore, ref: PictureRef): Promise<PictureMetadata | null> {
  const adapter = pictureAdapter(ref.source)
  const metadata = adapter ? await adapter.metadata(store, ref) : null
  const path = adapter?.pathOf(ref)
  if (!metadata || metadata.vision || !path) return metadata
  // imported lazily: vision writes through this registry
  const vision = await (await import('../vision')).readVision(store, path).catch(() => null)
  return vision ? { ...metadata, vision } : metadata
}

/** How a change is announced; the default publishes `picture.changed` on the workspace (tests replace it). */
export const pictureAnnouncer = processSingleton<{ announce(workspaceId: string, key: string): Promise<void> }>('pictures.announcer', () => ({
  async announce(workspaceId, key) { (await import('../events/bus')).publish(`workspace:${workspaceId}`, 'picture.changed', { key }) },
}))

/**
 * Merges into the picture's record through its plugin and announces `picture.changed` on the workspace (the given id, else
 * the requesting tab's open workspace); false when the picture is gone.
 */
export async function updatePicture(store: FileStore, ref: PictureRef, patch: Partial<StoredPicture>, workspaceId?: string | null): Promise<boolean> {
  const adapter = pictureAdapter(ref.source)
  if (!adapter || !await adapter.update(store, ref, patch)) return false
  try {
    const id = workspaceId ?? (await import('../workspaces/session')).activeWorkspace()?.storeId ?? null
    if (id) await pictureAnnouncer.announce(id, pictureKey(ref))
  } catch { /* no request or workspace to announce to: the record is written */ }
  return true
}

/** What a target needs to take a picture in as a copy: its PNG and the stored block to keep (everything it knew, one more lineage step; vision and judge are not run again). Null when the source is gone. */
export async function copyInto(store: FileStore, source: PictureRef, now: number = Date.now()): Promise<{ png: Uint8Array; stored: StoredPicture } | null> {
  const read = await readPicture(store, source)
  return read && { png: read.png, stored: copiedPicture(read.metadata, now) }
}
