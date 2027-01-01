/**
 * Measuring a folder tree the way `du` does: every inode counted once (a hard-linked file is counted where it is met first),
 * in allocated blocks (`blocks * 512`), never in file lengths. Symbolic links count themselves and are not followed. The walk
 * only reads directory entries and inode data; it never opens a file. The file system is a parameter so the walk runs the same
 * on a temporary folder in a test and on the real tree.
 */

/** What the walk needs to know about one inode. */
export type InodeInfo = {
  /** `dev:ino`, the identity of the inode */
  id: string
  /** allocated bytes (blocks * 512) */
  bytes: number
  directory: boolean
  /** a hard-link count above 1 */
  linked: boolean
}

export type MeasureFs = {
  /** `lstat`: the inode itself, links not followed. */
  stat(path: string): Promise<InodeInfo>
  /** The names in a folder. */
  list(path: string): Promise<string[]>
}

/** One folder or file with its measured size; `children` only for folders walked to the requested depth. */
export type DiskNode = {
  name: string
  path: string
  /** allocated bytes of it and everything in it, inodes seen before not counted again */
  bytes: number
  /** inodes counted in it */
  files: number
  /** entries that could not be read (permission, vanished while measuring) */
  unreadable: number
  directory: boolean
  children?: DiskNode[]
}

export type MeasureOptions = {
  /** Levels below the start whose nodes are kept (0: only the start's total). Deeper content is counted, not kept. */
  depth: number
  /** Inode ids already counted; shared by one measurement so a hard link is counted once. */
  seen: Set<string>
  /** Called as inodes are counted (progress). */
  onCount?: (counted: number, path: string) => void
  /** Folders listed at the same time. */
  concurrency?: number
  signal?: AbortSignal
}

const joinPath = (parent: string, name: string) => parent.endsWith('/') ? `${parent}${name}` : `${parent}/${name}`

export class MeasureCancelled extends Error {
  constructor() { super('The measurement was cancelled.'); this.name = 'MeasureCancelled' }
}

/** A counting semaphore for bounded parallel listing. */
function gate(limit: number) {
  let active = 0
  const waiting: (() => void)[] = []
  return async function run<T>(work: () => Promise<T>): Promise<T> {
    if (active >= limit) await new Promise<void>((resolve) => waiting.push(resolve))
    active++
    try { return await work() } finally {
      active--
      waiting.shift()?.()
    }
  }
}

export async function measureTree(fs: MeasureFs, start: string, options: MeasureOptions): Promise<DiskNode> {
  const limit = gate(Math.max(1, options.concurrency ?? 16))
  let counted = 0
  const bump = (path: string) => { counted++; if (counted % 500 === 0) options.onCount?.(counted, path) }

  /** One folder's entries: all statted together, then counted in name order, so a hard link always belongs to the same name. */
  async function walkEntries(path: string, depth: number): Promise<{ children: DiskNode[]; unreadable: number }> {
    let names: string[]
    try { names = (await limit(() => fs.list(path))).sort() } catch { return { children: [], unreadable: 1 } }
    const infos = await Promise.all(names.map((name) => limit(() => fs.stat(joinPath(path, name))).catch(() => null)))
    const children: DiskNode[] = []
    let unreadable = 0
    for (const [index, name] of names.entries()) {
      if (options.signal?.aborted) throw new MeasureCancelled()
      const child = joinPath(path, name)
      const info = infos[index]
      if (!info) { unreadable++; continue }
      // an inode met before (a hard link) costs nothing again; a folder is never a hard link
      if (!info.directory && options.seen.has(info.id)) { children.push({ name, path: child, bytes: 0, files: 0, unreadable: 0, directory: false }); continue }
      children.push(await claim(child, name, info, depth - 1))
    }
    return { children, unreadable }
  }

  async function claim(path: string, name: string, info: InodeInfo, depth: number): Promise<DiskNode> {
    options.seen.add(info.id)
    bump(path)
    const node: DiskNode = { name, path, bytes: info.bytes, files: 1, unreadable: 0, directory: info.directory }
    if (!info.directory) return node
    const { children, unreadable } = await walkEntries(path, depth)
    node.unreadable = unreadable
    for (const child of children) {
      node.bytes += child.bytes
      node.files += child.files
      node.unreadable += child.unreadable
    }
    if (depth > 0) node.children = children
    return node
  }

  async function walk(path: string, name: string, depth: number): Promise<DiskNode> {
    let info: InodeInfo
    try { info = await limit(() => fs.stat(path)) } catch { return { name, path, bytes: 0, files: 0, unreadable: 1, directory: false } }
    return claim(path, name, info, depth)
  }

  const name = start.split('/').filter(Boolean).at(-1) ?? start
  const node = await walk(start, name, options.depth)
  options.onCount?.(counted, start)
  return node
}

/** The node at `path` inside measured trees (or the tree itself), or null when no tree kept it. */
export function findNode(trees: readonly DiskNode[], path: string): DiskNode | null {
  const target = path.replace(/\/+$/, '')
  for (const tree of trees) {
    if (tree.path === target) return tree
    if (!target.startsWith(`${tree.path.replace(/\/+$/, '')}/`)) continue
    let node: DiskNode | undefined = tree
    for (const part of target.slice(tree.path.length).split('/').filter(Boolean)) {
      node = node.children?.find((child) => child.name === part)
      if (!node) break
    }
    if (node) return node
  }
  return null
}
