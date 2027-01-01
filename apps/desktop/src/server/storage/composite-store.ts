import type { StorageArea, StorageRoot } from '../../lib/storage/types'
import { cleanStorePath } from './file-store'
import type { FileChange, FileStore, StoredFile } from './file-store'

export type WorkspaceStoreMembers = {
  id: string
  incarnation?: string
  /** The workspace folder: settings, agents, conversations and every path no mapped root claims. */
  folder: FileStore
  /** The area folders; null: that area lives inside the workspace folder (today's layout). */
  images: FileStore | null
  videos: FileStore | null
  /** The plugins' storage roots: paths under a root's prefix go to its area's folder when it is set. */
  roots: readonly StorageRoot[]
}

/**
 * A workspace's FileStore: the workspace folder plus an optional images and videos folder. A path
 * under a root prefix whose area folder is set is stored there, with the same relative path (`<images>/scratch/...`);
 * everything else, settings included, stays in the workspace folder. With both areas null the layout is exactly the
 * workspace folder's. `revision()` is the sum of the members' (monotonic). `apply()` is split per member: a batch is
 * atomic within one member, not across areas.
 */
export function createWorkspaceStore(members: WorkspaceStoreMembers): FileStore {
  const areas: Record<StorageArea, FileStore | null> = { images: members.images, videos: members.videos }
  const mapped = members.roots
    .filter((root) => areas[root.area])
    .map((root) => ({ prefix: root.prefix.replace(/\/*$/, ''), store: areas[root.area]! }))
  const all = [members.folder, ...new Set(mapped.map((item) => item.store))]

  const under = (path: string, prefix: string) => path === prefix || path.startsWith(`${prefix}/`)
  /** The member that owns a file path. */
  const route = (path: string): FileStore => mapped.find((item) => under(path, item.prefix))?.store ?? members.folder
  const claimed = (path: string) => mapped.some((item) => under(path, item.prefix))

  async function list(prefix: string): Promise<StoredFile[]> {
    const target = prefix ? cleanStorePath(prefix) : ''
    const owner = target ? mapped.find((item) => under(target, item.prefix)) : undefined
    if (owner) return owner.store.list(target)
    const out = (await members.folder.list(target)).filter((file) => !claimed(file.path))
    for (const item of mapped) if (!target || under(item.prefix, target)) out.push(...await item.store.list(item.prefix))
    return out.sort((a, b) => a.path.localeCompare(b.path))
  }

  return {
    key: `workspace:${members.id}`,
    incarnation: members.incarnation,
    read: (path, maxBytes) => route(cleanStorePath(path)).read(path, maxBytes),
    write: (path, bytes, type, maxBytes) => route(cleanStorePath(path)).write(path, bytes, type, maxBytes),
    list,
    async remove(path, recursive = false) {
      const target = cleanStorePath(path)
      const owner = mapped.find((item) => under(target, item.prefix))
      if (owner) return owner.store.remove(target, recursive)
      let removed = await members.folder.remove(target, recursive)
      if (recursive) for (const item of mapped) if (under(item.prefix, target)) removed += await item.store.remove(item.prefix, true)
      return removed
    },
    async revision() {
      let sum = 0
      for (const store of all) sum += await store.revision?.() ?? 0
      return sum
    },
    async apply(changes: readonly FileChange[]) {
      const groups = new Map<FileStore, FileChange[]>()
      for (const change of changes) {
        const store = route(cleanStorePath(change.path))
        groups.set(store, [...groups.get(store) ?? [], change])
      }
      for (const [store, group] of groups) {
        if (store.apply) await store.apply(group)
        else for (const change of group) {
          if (change.bytes) await store.write(change.path, change.bytes, change.type, change.maxBytes)
          else await store.remove(change.path)
        }
      }
    },
    stat: (path) => {
      const owner = route(cleanStorePath(path))
      return owner.stat ? owner.stat(path) : Promise.reject(new Error('This store cannot stat files.'))
    },
    openRead: (path, range) => {
      const owner = route(cleanStorePath(path))
      return owner.openRead ? owner.openRead(path, range) : Promise.reject(new Error('This store cannot stream files.'))
    },
    writeFrom: (path, source, type, maxBytes) => {
      const owner = route(cleanStorePath(path))
      return owner.writeFrom ? owner.writeFrom(path, source, type, maxBytes) : Promise.reject(new Error('This store cannot stream writes.'))
    },
  }
}
