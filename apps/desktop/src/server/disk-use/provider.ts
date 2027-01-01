import type { DiskUseEntry } from '../../lib/disk-use/types'
import type { FileStore } from '../storage/file-store'

/**
 * What a plugin gives Settings › Disk use for the things it keeps in a workspace: the entries it lists (one folder each, with a
 * status) and the one way it removes one. `prefix` is the plugin's declared storage root the entries live under (`characters/`)
 * and `area` the media area of that root; each entry's folder is `<prefix><id>`. `remove` is the plugin's own delete: it stops the
 * entry's work first. The page never deletes a plugin's folder itself.
 */
export type DiskUseProvider = {
  prefix: string
  area: 'images' | 'videos'
  /** What one entry is called ("character"). */
  noun: string
  list(store: FileStore): Promise<DiskUseEntry[]>
  remove(store: FileStore, id: string): Promise<void>
}
