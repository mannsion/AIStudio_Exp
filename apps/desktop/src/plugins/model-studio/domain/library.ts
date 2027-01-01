import type { ForgeFolder, ForgeLibrary } from '../contracts/types'

/**
 * LoRA Forge's folder tree (pure; the session store persists it as studio/lora/library.json). Folders nest within an
 * engine line and never across lines; a session sits at its line's root or in one folder. Kept local to Model Studio:
 * Image Scratchpad's tree also carries setup and rules down its folders, which sessions here do not inherit.
 */

/** Model Studio runs one engine: Qwen-Image 2.1 (and the lines under it). */
export const FORGE_ENGINE = 'qwen-image'

export function emptyLibrary(): ForgeLibrary {
  return { schemaVersion: 1, kind: 'forge-library', folders: [], lines: {} }
}

/** A folder and the folders it is in, outermost first (empty for null); stops at a missing parent or a loop. */
export function folderPath(library: ForgeLibrary, folderId: string | null): ForgeFolder[] {
  const path: ForgeFolder[] = []
  let current = folderId ? library.folders.find((folder) => folder.id === folderId) : undefined
  while (current && !path.includes(current)) {
    path.unshift(current)
    const parent: string | null = current.parent
    current = parent ? library.folders.find((folder) => folder.id === parent) : undefined
  }
  return path
}

/** Every folder inside this one, at any depth (not itself). */
export function folderDescendants(library: ForgeLibrary, folderId: string): ForgeFolder[] {
  const found: ForgeFolder[] = []
  const queue = [folderId]
  while (queue.length) {
    const parent = queue.shift()!
    for (const folder of library.folders) {
      if (folder.parent === parent && folder.id !== folderId && !found.includes(folder)) { found.push(folder); queue.push(folder.id) }
    }
  }
  return found
}

/** A line's folders directly at `parent` (null: the line's root), by name. */
export function childFolders(library: ForgeLibrary, line: string, parent: string | null): ForgeFolder[] {
  return library.folders.filter((folder) => folder.line === line && folder.parent === parent).sort((a, b) => a.name.localeCompare(b.name))
}

/**
 * Whether a folder may move into `parent` (null: its line's root): the parent exists and is neither the folder itself nor
 * inside it. Null when it may, else why not. A folder may change line (everything inside it follows: `moveFolder`).
 */
export function folderMoveProblem(library: ForgeLibrary, folderId: string, parent: string | null): string | null {
  const folder = library.folders.find((item) => item.id === folderId)
  if (!folder) return 'That folder no longer exists.'
  if (parent === null) return null
  const target = library.folders.find((item) => item.id === parent)
  if (!target) return 'The folder to move it into no longer exists.'
  if (target.id === folder.id || folderDescendants(library, folder.id).some((item) => item.id === target.id)) return 'A folder cannot move into itself or into a folder inside it.'
  return null
}

/** The folder moved under `parent` of `line`; every folder inside it takes the line too. Returns the new library and the folder ids that changed line. */
export function moveFolder(library: ForgeLibrary, folderId: string, line: string, parent: string | null): { library: ForgeLibrary; relined: string[] } {
  const inside = new Set([folderId, ...folderDescendants(library, folderId).map((folder) => folder.id)])
  const relined = library.folders.filter((folder) => inside.has(folder.id) && folder.line !== line).map((folder) => folder.id)
  return {
    library: { ...library, folders: library.folders.map((folder) => folder.id === folderId ? { ...folder, line, parent } : inside.has(folder.id) ? { ...folder, line } : folder) },
    relined,
  }
}

/**
 * The folder removed; the folders inside it move up to its parent. Returns the new library and the folder it was in
 * (where its sessions go: null is the line's root).
 */
export function removeFolder(library: ForgeLibrary, folderId: string): { library: ForgeLibrary; parent: string | null; movedFolders: number } {
  const folder = library.folders.find((item) => item.id === folderId)
  if (!folder) return { library, parent: null, movedFolders: 0 }
  const moved = library.folders.filter((item) => item.parent === folderId)
  return {
    library: { ...library, folders: library.folders.filter((item) => item.id !== folderId).map((item) => item.parent === folderId ? { ...item, parent: folder.parent } : item) },
    parent: folder.parent,
    movedFolders: moved.length,
  }
}

/** Every folder of one line as a flat choice list with nested names ("Elves › Rangers"), for pickers. */
export function folderChoices(library: ForgeLibrary, line: string): { id: string; label: string }[] {
  const choices: { id: string; label: string }[] = []
  const walk = (parent: string | null, names: string[]) => {
    for (const folder of childFolders(library, line, parent)) {
      const path = [...names, folder.name]
      choices.push({ id: folder.id, label: path.join(' › ') })
      walk(folder.id, path)
    }
  }
  walk(null, [])
  return choices
}
