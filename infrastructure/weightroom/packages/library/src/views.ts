import type { Stats } from 'node:fs'
import { link, lstat, mkdir, readdir, realpath, stat, symlink } from 'node:fs/promises'
import { dirname, join, relative } from 'node:path'
import type { ModelRecord, ViewLink, ViewSyncResult, WeightroomConfig } from '../../core/mod.ts'
import { removeQuiet } from './atomic.ts'
import type { IndexDb } from './index-db.ts'
import { readRecord, writeRecord } from './records.ts'
import { resolvePath, storeDir, viewDir } from './paths.ts'

/** The one file or directory a link should point at: the record's primary artifact. */
function primaryFile(record: ModelRecord): { relPath: string; isDirectory: boolean } | null {
  const file = record.files.find((f) => f.role === 'model') ?? record.files[0]
  if (!file) return null
  return { relPath: file.path, isDirectory: file.format === 'diffusers' || file.format === 'folder' }
}

async function hardlinkTree(sourceDir: string, destDir: string): Promise<void> {
  await mkdir(destDir, { recursive: true })
  for (const entry of await readdir(sourceDir, { withFileTypes: true })) {
    const from = join(sourceDir, entry.name)
    const to = join(destDir, entry.name)
    if (entry.isDirectory()) {
      await hardlinkTree(from, to)
    } else if (entry.isFile()) {
      await link(from, to)
    }
  }
}

type Stat = { dev?: number; ino?: number }

/**
 * Is `full` already what `mode` would create for `source` — so sync can leave it alone?
 * (docs/design.md §5 "mode correctness"): symlink mode needs a symlink that *resolves* to the
 * source (not just any symlink); hardlink-file mode needs a non-symlink with the same device+inode
 * as the source (a real hard link, not a coincidental same-named file); hardlink-dir mode only
 * needs a real directory (not a symlink) — `hardlinkTree` is naive about refreshing individual
 * files inside it, so a directory that exists and isn't a symlink is accepted as correct.
 * Anything else (including a mode switch, e.g. an old symlink when the view is now hardlink) is
 * NOT correct and gets recreated.
 */
async function isCorrectEntry(full: string, absSource: string, isDirectory: boolean, mode: 'symlink' | 'hardlink'): Promise<boolean> {
  let lst: Stats
  try {
    lst = await lstat(full)
  } catch {
    return false
  }

  if (mode === 'symlink') {
    if (!lst.isSymbolicLink()) return false
    try {
      const [resolved, resolvedSource] = await Promise.all([realpath(full), realpath(absSource)])
      return resolved === resolvedSource
    } catch {
      return false
    }
  }

  // hardlink mode
  if (isDirectory) return lst.isDirectory() && !lst.isSymbolicLink()
  if (lst.isSymbolicLink() || !lst.isFile()) return false
  try {
    const srcStat = await stat(absSource)
    const a = lst as unknown as Stat
    const b = srcStat as unknown as Stat
    return a.dev != null && a.ino != null && a.dev === b.dev && a.ino === b.ino
  } catch {
    return false
  }
}

export async function syncViews(
  home: string,
  config: WeightroomConfig,
  indexDb: IndexDb,
  records: ModelRecord[],
): Promise<ViewSyncResult[]> {
  const views: ViewLink['view'][] = ['comfyui', 'llm']
  const results: ViewSyncResult[] = []

  for (const view of views) {
    const mode = config.views[view]?.mode ?? 'symlink'
    const desired = new Map<string, { recordId: string; absSource: string; isDirectory: boolean }>()

    for (const record of records) {
      const primary = primaryFile(record)
      if (!primary) continue
      for (const link of record.links) {
        if (link.view !== view) continue
        const entryPath = join(link.folder, link.name)
        desired.set(entryPath, {
          recordId: record.id,
          absSource: resolvePath(home, primary.relPath),
          isDirectory: primary.isDirectory,
        })

        // Every other file of a non-directory record (sharded weights, bundles) links next to the
        // primary: same folder, its own name (docs/design.md §5 "every file of a record is linked").
        if (!primary.isDirectory) {
          const siblingDir = dirname(link.name) // '.' when the primary sits at the folder's root
          for (const file of record.files) {
            if (file.path === primary.relPath) continue
            const siblingName = siblingDir === '.' ? file.name : `${siblingDir}/${file.name}`
            const siblingEntryPath = join(link.folder, siblingName)
            if (siblingEntryPath === entryPath) continue // collides with the primary itself
            if (desired.has(siblingEntryPath)) continue // first write wins (another record already claimed it)
            desired.set(siblingEntryPath, {
              recordId: record.id,
              absSource: resolvePath(home, file.path),
              isDirectory: false,
            })
          }
        }
      }
    }

    const previous = indexDb.listViewEntries(view)
    const previousMap = new Map(previous.map((e) => [e.entryPath, e.recordId]))

    let created = 0
    let removed = 0
    let unchanged = 0
    const errors: { path: string; error: string }[] = []
    const base = viewDir(home, view)

    // Remove stale entries (present last sync, no longer desired).
    for (const entry of previous) {
      if (desired.has(entry.entryPath)) continue
      const full = join(base, entry.entryPath)
      try {
        // Folders stay even when empty: ComfyUI caches every model folder it has listed and fails
        // validation ("No such file or directory") until restarted when one of them disappears.
        await removeQuiet(full, { recursive: true })
        removed++
      } catch (err) {
        errors.push({ path: entry.entryPath, error: String(err) })
      }
    }

    // Create or refresh desired entries.
    for (const [entryPath, want] of desired) {
      const full = join(base, entryPath)
      try {
        const sameRecordAsLastSync = previousMap.get(entryPath) === want.recordId
        const alreadyCorrect = sameRecordAsLastSync && (await isCorrectEntry(full, want.absSource, want.isDirectory, mode))
        if (alreadyCorrect) {
          unchanged++
          continue
        }
        await removeQuiet(full, { recursive: true })
        await mkdir(dirname(full), { recursive: true })
        if (mode === 'symlink') {
          const relTarget = relative(dirname(full), want.absSource)
          await symlink(relTarget, full, want.isDirectory ? 'dir' : 'file')
        } else if (want.isDirectory) {
          await hardlinkTree(want.absSource, full)
        } else {
          await link(want.absSource, full)
        }
        created++
      } catch (err) {
        errors.push({ path: entryPath, error: String(err) })
      }
    }

    indexDb.setViewEntries(
      view,
      [...desired].map(([entryPath, w]) => ({ entryPath, recordId: w.recordId })),
    )

    results.push({ view, created, removed, unchanged, errors })
  }

  return results
}

export function storeFileDir(home: string, id: string): string {
  return storeDir(home, id)
}

/** `addLink`'s validation (docs/design.md §5): relative, no `..`, no absolute, no backslashes, a known view. */
export function validateViewLink(link: ViewLink): void {
  if (link.view !== 'comfyui' && link.view !== 'llm') {
    throw new Error(`invalid view link: view must be 'comfyui' or 'llm' (got ${JSON.stringify((link as ViewLink).view)})`)
  }
  for (const [field, value] of [['folder', link.folder], ['name', link.name]] as const) {
    if (typeof value !== 'string' || value.length === 0) {
      throw new Error(`invalid view link: ${field} must be a non-empty string`)
    }
    if (value.includes('\\')) throw new Error(`invalid view link: ${field} must not contain backslashes (${value})`)
    if (value.startsWith('/')) throw new Error(`invalid view link: ${field} must be relative (${value})`)
    if (value.split('/').some((seg) => seg === '..')) throw new Error(`invalid view link: ${field} must not contain '..' (${value})`)
  }
}

/**
 * Adds a view link to a record if not already present (idempotent), persisting the record and
 * index — but does not resync views; callers that need the on-disk view updated immediately call
 * `syncViews` themselves afterwards (library.ts's `addLink`; import's dedupe-by-sha, which folds
 * several records' worth of links into one `syncViews` at the end of the run).
 */
export async function addLinkToRecord(home: string, indexDb: IndexDb, id: string, link: ViewLink): Promise<ModelRecord> {
  validateViewLink(link)
  const record = await readRecord(home, id)
  if (!record) throw new Error(`no such record: ${id}`)
  const exists = record.links.some((l) => l.view === link.view && l.folder === link.folder && l.name === link.name)
  if (exists) return record
  const updated: ModelRecord = { ...record, links: [...record.links, link], updatedAt: new Date().toISOString() }
  await writeRecord(home, updated)
  indexDb.upsertRecord(updated)
  return updated
}
