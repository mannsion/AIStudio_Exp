import { findNode, type DiskNode } from './measure'
import { isInside, joinPath, norm } from './paths'
import { entryPath, entryRemoval, validEntryFolder } from './plan'
import type { DiskCharacter, DiskReport, DiskRow, DiskUseEntry, DiskWorkspace, FormerRoot } from './types'

/** A plugin's declared storage root with who declared it. */
export type LabelledRoot = { prefix: string; area: 'images' | 'videos'; plugin: string }

/** The folders a plugin lists entries in, with what each entry is called and the entries it found per workspace. */
export type EntryList = { prefix: string; area: 'images' | 'videos'; noun: string; byWorkspace: Record<string, DiskUseEntry[]> }

export type WorkspaceInput = { id: string; name: string; state: 'ready' | 'unavailable'; problem: string | null; paths: { folder: string; images: string | null; videos: string | null } }

/** What each declared storage prefix holds, in plain words. A prefix not listed shows as its folder name. */
const MEANING: Record<string, string> = {
  'scratch/': 'Make: scratch sessions',
  'edit/': 'Edit: Bulk and Detail sessions',
  'import/': 'Import: brought-in pictures',
  'studio/': 'LoRA Forge and merge sessions',
  'characters/': 'one folder per character',
  'video/': 'Scratch and Scripts sessions',
  'sound/': 'Make: sound sessions and voice bank',
}

/** Folders and files AIStudio keeps in every workspace itself. */
const WORKSPACE_OWN: Record<string, string> = {
  '.aistudio': 'AIStudio bookkeeping for the workspace (change journal and revision)',
  'ui': 'Interface state: open tabs and layout',
  'aistudio.workspace.json': 'The workspace record (its id and name)',
  'aistudio.password': 'The workspace password hash',
}

const GLOBAL_OWN: Record<string, [label: string, detail: string]> = {
  settings: ['Settings', 'settings/: global, agent and workspace-override settings'],
  'settings-meta': ['Settings bookkeeping', 'settings-meta/'],
  state: ['Remembered state', 'state/: plugins, setup, interface, workspaces'],
  registry: ['The workspace list', 'registry/'],
  private: ['Credentials', 'private/: shown as one size, never read'],
  '.aistudio': ['AIStudio bookkeeping', '.aistudio/'],
}

const row = (node: DiskNode, label: string, detail: string | null): DiskRow => ({ key: node.path, label, detail, path: node.path, bytes: node.bytes, files: node.files })

/** A top-level entry of a workspace, named by the plugin whose declared storage root it is. */
export function labelWorkspaceEntry(node: DiskNode, roots: readonly LabelledRoot[], area: 'folder' | 'images' | 'videos' = 'folder', placedAt: string | null = null): DiskRow {
  const prefix = `${node.name}/`
  const claimed = roots.filter((root) => root.prefix.split('/')[0] + '/' === prefix)
  const where = area === 'folder' ? null : `in the ${area} folder${placedAt ? `: ${placedAt}` : ''}`
  if (claimed.length) {
    const plugins = [...new Set(claimed.map((root) => root.plugin))].join(', ')
    const meaning = claimed.map((root) => MEANING[root.prefix]).find(Boolean)
    return row(node, `${plugins}: ${meaning ?? node.name}`, [`${node.name}/`, where].filter(Boolean).join(' · '))
  }
  const own = WORKSPACE_OWN[node.name]
  if (own) return row(node, own, [node.name, where].filter(Boolean).join(' · '))
  return row(node, node.name, [`No installed plugin claims this ${node.directory ? 'folder' : 'file'}.`, where].filter(Boolean).join(' · '))
}

/** The folders to measure: the root, the workspaces folder and each ready workspace's folders that the root does not already hold. */
export function foldersToMeasure(paths: { root: string; workspaces: string }, workspaces: readonly WorkspaceInput[]): string[] {
  const wanted = [paths.root, paths.workspaces, ...workspaces.filter((workspace) => workspace.state === 'ready').flatMap((workspace) => [workspace.paths.folder, workspace.paths.images, workspace.paths.videos])]
    .filter((path): path is string => Boolean(path)).map(norm)
  const out: string[] = []
  for (const path of [...new Set(wanted)].sort((a, b) => a.length - b.length)) if (!out.some((kept) => isInside(path, kept))) out.push(path)
  return out
}

export type ReportInput = {
  measuredAt: number
  durationMs: number
  disk: { total: number; free: number } | null
  paths: { root: string; workspaces: string }
  workspaces: readonly WorkspaceInput[]
  roots: readonly LabelledRoot[]
  entries: readonly EntryList[]
  /** The measured trees (`foldersToMeasure`), deep enough to hold every entry's folder. */
  trees: readonly DiskNode[]
  former: readonly { node: DiskNode; reason: string }[]
  problems?: readonly string[]
}

const childrenOf = (node: DiskNode | null) => node?.children ?? []

export function buildDiskReport(input: ReportInput): DiskReport {
  const root = norm(input.paths.root)
  const rootNode = findNode(input.trees, root)
  const workspacesPath = norm(input.paths.workspaces)
  const registered = new Set(input.workspaces.map((workspace) => norm(workspace.paths.folder)))

  const rootRows = childrenOf(rootNode).map((child) => {
    if (child.name === 'global') return row(child, 'Settings, state and credentials', 'global/')
    if (child.name === 'backups') return row(child, 'Backups', 'backups/: kept by hand; AIStudio does not delete them')
    if (norm(child.path) === workspacesPath) return row(child, 'Workspaces', 'workspaces/: every workspace folder made in AIStudio')
    return row(child, child.name, 'Not part of the AIStudio storage layout.')
  }).sort((a, b) => b.bytes - a.bytes)

  const globalRows = childrenOf(findNode(input.trees, joinPath(root, 'global'))).map((child) => row(child, GLOBAL_OWN[child.name]?.[0] ?? child.name, GLOBAL_OWN[child.name]?.[1] ?? `${child.name}/`)).sort((a, b) => b.bytes - a.bytes)

  const backupRows = childrenOf(findNode(input.trees, joinPath(root, 'backups'))).map((child) => row(child, child.name, 'A copy made by hand; nothing in AIStudio makes or deletes it.')).sort((a, b) => b.bytes - a.bytes)

  const outside = !isInside(workspacesPath, root)
  const workspacesNode = findNode(input.trees, workspacesPath)
  const workspacesFolder = outside && workspacesNode ? row(workspacesNode, 'Workspaces folder', `${workspacesPath}: outside the storage root`) : null

  const workspaces: DiskWorkspace[] = input.workspaces.map((workspace) => {
    const base = { id: workspace.id, name: workspace.name, state: workspace.state, problem: workspace.problem, folder: workspace.paths.folder, images: workspace.paths.images, videos: workspace.paths.videos }
    if (workspace.state !== 'ready') return { ...base, bytes: 0, rows: [], characters: [] }
    const folderNode = findNode(input.trees, workspace.paths.folder)
    const rows: DiskRow[] = []
    const covered: DiskNode[] = []
    if (folderNode) { covered.push(folderNode); for (const child of childrenOf(folderNode)) rows.push(labelWorkspaceEntry(child, input.roots)) }
    for (const area of ['images', 'videos'] as const) {
      const placed = workspace.paths[area]
      const node = placed ? findNode(input.trees, placed) : null
      if (!placed || !node || covered.some((other) => isInside(node.path, other.path))) continue
      covered.push(node)
      for (const child of childrenOf(node)) rows.push(labelWorkspaceEntry(child, input.roots, area, placed))
    }
    const characters: DiskCharacter[] = input.entries.flatMap((list) => (list.byWorkspace[workspace.id] ?? []).filter((entry) => validEntryFolder(list.prefix, entry.id, entry.folder)).map((entry) => {
      const path = entryPath(workspace.paths, list.area, entry.folder)
      const node = findNode(input.trees, path)
      const removal = entryRemoval(entry.status, list.noun)
      return { ...entry, path, bytes: node?.bytes ?? 0, blocked: removal.blocked, warning: removal.warning }
    })).sort((a, b) => b.bytes - a.bytes)
    return { ...base, bytes: covered.reduce((sum, node) => sum + node.bytes, 0), rows: rows.sort((a, b) => b.bytes - a.bytes), characters }
  })

  const unregistered = workspacesNode ? childrenOf(workspacesNode).filter((child) => child.directory && !registered.has(norm(child.path)))
    .map((child) => row(child, child.name, 'Not in the workspace list: no registered workspace uses this folder.')).sort((a, b) => b.bytes - a.bytes) : []

  const former: FormerRoot[] = input.former.map(({ node, reason }) => ({ path: node.path, bytes: node.bytes, files: node.files, reason }))
  const unreadable = input.trees.reduce((sum, tree) => sum + tree.unreadable, 0) + input.former.reduce((sum, item) => sum + item.node.unreadable, 0)
  return {
    measuredAt: input.measuredAt, durationMs: input.durationMs, root, rootBytes: rootNode?.bytes ?? 0, disk: input.disk,
    rootRows, globalRows, backupRows, workspacesFolder, workspaces, unregistered, formerRoots: former, unreadable, problems: [...(input.problems ?? [])],
  }
}
