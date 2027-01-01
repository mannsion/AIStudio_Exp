import { FlaskConical, Hammer, Merge } from 'lucide-react'
import type { TreeNode } from '~/components/tree/types'
import type { EngineLine } from '~/lib/image-inference/lines'
import type { MergeArchitectureId, MergeLibrary } from '~/plugins/model-studio/contracts/merge'
import type { ForgeFolder, ForgeLibrary, ForgeSessionSummary } from '~/plugins/model-studio/contracts/types'
import { MERGE_ARCHITECTURES } from '~/plugins/model-studio/domain/merge/architectures'

/**
 * The workspace tree's items for Model Studio (pure): LoRA Forge holds the engine lines (Qwen-Image only), each with its
 * folders and sessions, then Merge Exp with an item per engine it merges for (each with its experiments; an experiment no
 * model has pinned yet sits under Merge Exp itself).
 * Ranks order each group (child lines, folders, sessions) and the explorer sorts alphabetically within a rank. Folders and
 * sessions drag onto lines and folders (`drag`/`drop`).
 */

/** Item ids within the plugin: a line and a folder are prefixed (their ids are not session ids). */
export const treeItemId = {
  forge: 'forge',
  merge: 'merge',
  mergeEngine: (architecture: string) => `merge-engine:${architecture}`,
  mergeExperiment: (experimentId: string) => `merge-exp:${experimentId}`,
  line: (lineId: string) => `line:${lineId}`,
  folder: (folderId: string) => `folder:${folderId}`,
  /** A session's item is its own id. */
  session: (sessionId: string) => sessionId,
}

export type TreeItem = { kind: 'line' | 'folder' | 'session' | 'merge-engine' | 'merge-experiment'; id: string } | { kind: 'forge' } | { kind: 'merge' }

export function parseTreeItem(itemId: string): TreeItem {
  if (itemId === treeItemId.forge) return { kind: 'forge' }
  if (itemId === treeItemId.merge) return { kind: 'merge' }
  if (itemId.startsWith('merge-engine:')) return { kind: 'merge-engine', id: itemId.slice('merge-engine:'.length) }
  if (itemId.startsWith('merge-exp:')) return { kind: 'merge-experiment', id: itemId.slice('merge-exp:'.length) }
  if (itemId.startsWith('line:')) return { kind: 'line', id: itemId.slice('line:'.length) }
  if (itemId.startsWith('folder:')) return { kind: 'folder', id: itemId.slice('folder:'.length) }
  return { kind: 'session', id: itemId }
}

export const sessionHref = (sessionId: string) => `/studio/lora/${encodeURIComponent(sessionId)}`
export const lineHref = (lineId: string) => `/studio/lora/lines/${encodeURIComponent(lineId)}`
export const folderHref = (folderId: string) => `/studio/lora/folders/${encodeURIComponent(folderId)}`
export const MERGE_HREF = '/studio/merge'
export const mergeHref = (experimentId: string) => `/studio/merge/${encodeURIComponent(experimentId)}`
/** Merge Exp's home narrowed to one engine's experiments. */
export const mergeEngineHref = (architecture: string) => `${MERGE_HREF}?engine=${encodeURIComponent(architecture)}`
/** The engines Merge Exp merges for (the architectures with an image engine), in the tree's order. */
export const MERGE_ENGINES = (['krea2', 'qwen-image-2.1', 'flux1', 'flux3-klein', 'sdxl'] as const satisfies readonly MergeArchitectureId[]).filter((id) => MERGE_ARCHITECTURES[id].engine)

/** Where a tree item opens: the home page for the plugin's node and LoRA Forge, else its page. */
export function itemHref(itemId: string | null): string {
  const item = itemId ? parseTreeItem(itemId) : null
  if (!item || item.kind === 'forge') return '/studio'
  if (item.kind === 'merge') return MERGE_HREF
  if (item.kind === 'merge-engine') return mergeEngineHref(item.id)
  if (item.kind === 'merge-experiment') return mergeHref(item.id)
  return item.kind === 'line' ? lineHref(item.id) : item.kind === 'folder' ? folderHref(item.id) : sessionHref(item.id)
}

/** The tree item of the line, folder or Merge Exp page a path shows, else null (a session's page is selected by its own id). */
export function pageItem(pathname: string): string | null {
  const line = /^\/studio\/lora\/lines\/([^/]+)\/?$/.exec(pathname)?.[1]
  if (line) return treeItemId.line(decodeURIComponent(line))
  const folder = /^\/studio\/lora\/folders\/([^/]+)\/?$/.exec(pathname)?.[1]
  if (folder) return treeItemId.folder(decodeURIComponent(folder))
  const experiment = /^\/studio\/merge\/([^/]+)\/?$/.exec(pathname)?.[1]
  if (experiment) return treeItemId.mergeExperiment(decodeURIComponent(experiment))
  return /^\/studio\/merge\/?$/.test(pathname) ? treeItemId.merge : null
}

const RANK = { line: 0, folder: 1, session: 2, forge: 0, merge: 1, engine: 0, experiment: 1 }

function add<T>(map: Map<string, T[]>, key: string, item: T) {
  const list = map.get(key)
  if (list) list.push(item)
  else map.set(key, [item])
}

/**
 * The tree for the lines, folders and sessions. A folder sits under its parent of the same line (else at its line's root),
 * a session in its folder (else at its line's root, also when its folder is gone). A session whose line is gone has no
 * node. Every line is listed, even when empty: its node is where its sessions are created.
 */
export function forgeTree({ lines, library, sessions, merge = null, engineShort = (id) => id }: {
  lines: readonly EngineLine[]; library: ForgeLibrary; sessions: readonly ForgeSessionSummary[]; merge?: MergeLibrary | null
  /** An engine's abbreviation (app/catalog `engines[].short`), which names its Merge Exp node like every engine node in the tree. */
  engineShort?: (engine: string) => string
}): TreeNode[] {
  const lineIds = new Set(lines.map((line) => line.id))
  const folders = new Map(library.folders.filter((folder) => lineIds.has(folder.line)).map((folder) => [folder.id, folder]))
  const roots = new Map<string, ForgeFolder[]>() // by line id
  const subfolders = new Map<string, ForgeFolder[]>() // by parent folder id
  for (const folder of folders.values()) {
    const parent = folder.parent ? folders.get(folder.parent) : undefined
    if (parent && parent.line === folder.line) add(subfolders, parent.id, folder)
    else add(roots, folder.line, folder)
  }

  // Only folders a chain leads down to from a line's root are shown; folders in a loop of parents are not (their sessions
  // then sit at the line's root).
  const shown = new Set<string>()
  const reach = (folder: ForgeFolder) => {
    shown.add(folder.id)
    for (const child of subfolders.get(folder.id) ?? []) reach(child)
  }
  for (const list of roots.values()) for (const folder of list) reach(folder)

  // Keys are folder ids, or line ids for a session at its line's root (the two never collide).
  const placed = new Map<string, ForgeSessionSummary[]>()
  for (const session of sessions) {
    if (!lineIds.has(session.line)) continue
    const folder = session.folder && shown.has(session.folder) && folders.get(session.folder)?.line === session.line ? session.folder : null
    add(placed, folder ?? session.line, session)
  }

  const sessionNodes = (list: ForgeSessionSummary[] = []): TreeNode[] => list.map((session) => ({
    id: treeItemId.session(session.id), label: session.name, icon: 'images', rank: RANK.session, drag: true, searchText: session.name,
  }))

  function folderNode(folder: ForgeFolder): TreeNode {
    return {
      id: treeItemId.folder(folder.id), label: folder.name, icon: 'folder', rank: RANK.folder, drag: true, drop: true,
      children: [...(subfolders.get(folder.id) ?? []).map(folderNode), ...sessionNodes(placed.get(folder.id))],
    }
  }

  function lineNode(line: EngineLine): TreeNode {
    return {
      id: treeItemId.line(line.id), label: line.short, icon: 'library', rank: RANK.line, searchText: `${line.label} ${line.description}`, drop: true,
      children: [
        ...lines.filter((child) => child.parent === line.id).map(lineNode),
        ...(roots.get(line.id) ?? []).map(folderNode),
        ...sessionNodes(placed.get(line.id)),
      ],
    }
  }

  return [
    { id: treeItemId.forge, label: 'LoRA Forge', glyph: Hammer, rank: RANK.forge, children: lines.filter((line) => !line.parent).map(lineNode) },
    { id: treeItemId.merge, label: 'Merge Exp', glyph: Merge, rank: RANK.merge, searchText: 'merge experiments models checkpoints LoRA', children: mergeNodes(merge, engineShort) },
  ]
}

/** Merge Exp's children: every engine it merges for, each holding its experiments; an experiment with no engine yet sits at the root. */
function mergeNodes(merge: MergeLibrary | null, engineShort: (engine: string) => string): TreeNode[] {
  const experiments = merge?.experiments ?? []
  const experimentNode = (item: MergeLibrary['experiments'][number]): TreeNode => ({
    id: treeItemId.mergeExperiment(item.id), label: item.name, glyph: FlaskConical, rank: RANK.experiment, searchText: `${item.name} merge experiment`,
  })
  return [
    ...MERGE_ENGINES.map((architecture): TreeNode => ({
      id: treeItemId.mergeEngine(architecture), label: engineShort(MERGE_ARCHITECTURES[architecture].engine!), icon: 'library', rank: RANK.engine,
      searchText: `${engineShort(MERGE_ARCHITECTURES[architecture].engine!)} ${MERGE_ARCHITECTURES[architecture].label} merges`,
      children: experiments.filter((item) => item.architecture === architecture).map(experimentNode),
    })),
    ...experiments.filter((item) => !item.architecture || !(MERGE_ENGINES as readonly string[]).includes(item.architecture)).map(experimentNode),
  ]
}
