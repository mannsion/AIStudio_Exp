import type { LucideIcon } from 'lucide-react'
import type { AccentColors } from '~/lib/accent'

export type IconName =
  | 'workspace'
  | 'folder'
  | 'item'
  | 'file'
  | 'library'
  | 'settings'
  | 'star'
  | 'character'
  | 'image'
  | 'images'
  | 'search'
  | 'download'
  | 'views'
  | 'target'

export type TreeSpacing = {
  /** indent per depth level, in px (the control size lines a child's chevron up under its parent's icon) */
  indent: number
  /** gap between the control and the label, in px */
  gap: number
  /** control button size, in px */
  control: number
}

export function resolveSpacing(defaults: TreeSpacing, spacing?: Partial<TreeSpacing>): TreeSpacing {
  return { ...defaults, ...spacing }
}

export type TreeNode = {
  id: string
  label: string
  icon?: IconName
  /** An icon component instead of a named one (a plugin's own icon). */
  glyph?: LucideIcon
  /** The node's identity color (a plugin's): its icon and everything under it are tinted with it. */
  accent?: AccentColors
  badge?: string | number
  /** Sort position among its siblings: lower ranks come first, equal ranks alphabetically (default 0). */
  rank?: number
  /** Shown dimmed (e.g. a setting that still uses its default). */
  muted?: boolean
  /** A small dot after the label, with this text as its tooltip (e.g. "Overridden in this workspace"). */
  marker?: string
  searchText?: string
  /** It can be dragged onto a node marked `drop` (the tree's `onDrop` moves it). */
  drag?: boolean
  /** Nodes marked `drag` can be dropped onto it (never one inside the dragged node). */
  drop?: boolean
  /** Every node is spring-loaded for picture drags (resting on it opens it, and a collapsed one expands), so this no longer does anything. */
  spring?: boolean
  /** Takes picture drops on its row itself: the tree's `onDropPictures(node, items)` gets them. */
  pictures?: boolean
  children?: TreeNode[]
}

/**
 * One thing a tree row can do. Every item is in the row's right-click menu; a `quick` one is also a button at the end of the row
 * while it is hovered (Delete is always one). The tree adds Open and Expand/Collapse itself, and puts destructive items last.
 */
export type TreeMenuItem = {
  label: string
  icon: LucideIcon
  onSelect: () => void
  destructive?: boolean
  disabled?: boolean
  quick?: boolean
}

export type TreeRow = {
  node: TreeNode
  depth: number
  parentId: string | null
  hasChildren: boolean
}

export function flattenTree(
  nodes: TreeNode[],
  expanded: Record<string, boolean>,
  depth = 0,
  parentId: string | null = null,
  out: TreeRow[] = [],
): TreeRow[] {
  for (const node of nodes) {
    const hasChildren = (node.children?.length ?? 0) > 0
    out.push({ node, depth, parentId, hasChildren })
    if (hasChildren && expanded[node.id]) {
      flattenTree(node.children ?? [], expanded, depth + 1, node.id, out)
    }
  }
  return out
}

export function collectIds(nodes: TreeNode[]): string[] {
  const ids: string[] = []
  const walk = (list: TreeNode[]) => {
    for (const node of list) {
      if (node.children?.length) {
        ids.push(node.id)
        walk(node.children)
      }
    }
  }
  walk(nodes)
  return ids
}

export function expandAll(nodes: TreeNode[]): Record<string, boolean> {
  const next: Record<string, boolean> = {}
  for (const id of collectIds(nodes)) next[id] = true
  return next
}

export function countNodes(nodes: TreeNode[]): number {
  let total = 0
  for (const node of nodes) {
    total += 1 + (node.children ? countNodes(node.children) : 0)
  }
  return total
}

export function filterTree(
  nodes: TreeNode[],
  query: string,
): { tree: TreeNode[]; autoExpand: Record<string, boolean> } {
  const needle = query.trim().toLowerCase()
  if (!needle) return { tree: nodes, autoExpand: {} }

  const autoExpand: Record<string, boolean> = {}

  const walk = (list: TreeNode[]): TreeNode[] => {
    const result: TreeNode[] = []
    for (const node of list) {
      const children = node.children ? walk(node.children) : []
      const selfMatch = `${node.label} ${node.searchText ?? ''}`.toLowerCase().includes(needle)
      if (selfMatch || children.length > 0) {
        if (children.length > 0) autoExpand[node.id] = true
        result.push({
          ...node,
          children: children.length > 0
            ? children
            : selfMatch
            ? node.children
            : undefined,
        })
      }
    }
    return result
  }

  return { tree: walk(nodes), autoExpand }
}

/** Merge feature trees: nodes with the same id (shared folders) combine their children. */
export function mergeTrees(lists: TreeNode[][]): TreeNode[] {
  const merged: TreeNode[] = []
  for (const node of lists.flat()) {
    const existing = merged.find((item) => item.id === node.id)
    if (!existing) { merged.push({ ...node, children: node.children ? mergeTrees([node.children]) : undefined }); continue }
    existing.children = mergeTrees([existing.children ?? [], node.children ?? []])
  }
  return merged
}

const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' })

/** The nodes and everything under them: by rank, then alphabetically (numbers in names compare by value). */
export function sortTree(nodes: TreeNode[]): TreeNode[] {
  return [...nodes].sort((a, b) => (a.rank ?? 0) - (b.rank ?? 0) || collator.compare(a.label, b.label)).map((node) => node.children ? { ...node, children: sortTree(node.children) } : node)
}
