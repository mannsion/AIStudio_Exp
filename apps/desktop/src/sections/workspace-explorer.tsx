import { useQuery } from '@tanstack/react-query'
import { useNavigate, useRouterState } from '@tanstack/react-router'
import { Minus, Plus, Search, Workflow, X } from 'lucide-react'
import type { DraggedPicture } from '~/lib/pictures/types'
import { useCallback, useMemo, useState } from 'react'
import { Tree } from '~/components/tree/tree'
import { expandAll, filterTree, sortTree, type TreeMenuItem, type TreeNode } from '~/components/tree/types'
import { Input } from '~/components/ui/input'
import { SectionAction, SectionHeader } from '~/components/ui/section-header'
import { buildWorkspaceTree, workspaceHasPlugin, workspaceQuery } from '~/lib/workspace'
import { useRemembered } from '~/store/app-store'
import { usePluginViews } from '~/components/plugins/runtime-context'
import { sectionForPath, sections } from './index'
import { errorMessage } from '~/lib/format'
import { ErrorLine } from '~/components/ui/alert'

/**
 * The workspace: one tree holding every plugin the workspace includes (each a node in its own color, holding the items
 * it contributes) and the workspace's own folders. Plugin item ids are scoped under their plugin
 * (`plugin:<id>/<item>`), so plugins never collide. Everything is in alphabetical order; plugin nodes start open.
 * Settings (preferences, workspace defaults and agent docs) live in Settings › Global settings / Workspace settings,
 * not in this tree.
 */
const PLUGIN = 'plugin:'
const pluginNodeId = (pluginId: string) => `${PLUGIN}${pluginId}`
const scoped = (pluginId: string, itemId: string) => `${PLUGIN}${pluginId}/${itemId}`

/** The plugin and item (null: the plugin's own node) a tree node id names, or null for a platform node. */
function ownerOf(nodeId: string): { pluginId: string; itemId: string | null } | null {
  if (!nodeId.startsWith(PLUGIN)) return null
  const rest = nodeId.slice(PLUGIN.length)
  const slash = rest.indexOf('/')
  return slash === -1 ? { pluginId: rest, itemId: null } : { pluginId: rest.slice(0, slash), itemId: rest.slice(slash + 1) }
}

function scopeItems(pluginId: string, items: TreeNode[]): TreeNode[] {
  return items.map((item) => ({ ...item, id: scoped(pluginId, item.id), ...(item.children ? { children: scopeItems(pluginId, item.children) } : {}) }))
}

export function WorkspaceExplorer() {
  const workspace = useQuery(workspaceQuery)
  const navigate = useNavigate()
  const pathname = useRouterState({ select: (state) => state.location.pathname })
  const contributions = usePluginViews().workspace
  const contributionOf = useCallback((pluginId: string) => contributions.find((entry) => entry.owner === pluginId)?.value, [contributions])
  // Remembered: the search (agent doc editors highlight it too) and which nodes are open (plugin nodes start open).
  const [query, setQuery] = useRemembered('workspace.search')
  const [expandedText, setExpandedText] = useRemembered('workspace.expanded', '{}')
  const stored = useMemo<Record<string, boolean>>(() => { try { return JSON.parse(expandedText) } catch { return {} } }, [expandedText])
  const setExpanded = useCallback((next: Record<string, boolean>) => setExpandedText(JSON.stringify(next)), [setExpandedText])
  const [selectedPlatform, setSelectedPlatform] = useState<string | null>(null)

  const included = sections.filter((section) => workspaceHasPlugin(workspace.data, section.pluginId))
  const tree = useMemo<TreeNode[]>(() => [
    ...sortTree([
      ...included.map((section): TreeNode => ({
        id: pluginNodeId(section.pluginId), label: section.label, glyph: section.icon, accent: section.accent,
        children: sortTree(scopeItems(section.pluginId, contributionOf(section.pluginId)?.items ?? [])),
      })),
      ...(workspace.data ? buildWorkspaceTree(workspace.data) : []),
    ]),
  ], [included.map((section) => section.pluginId).join(), contributionOf, workspace.data]) // eslint-disable-line react-hooks/exhaustive-deps
  const expanded = useMemo(() => ({ ...Object.fromEntries(included.map((section) => [pluginNodeId(section.pluginId), true])), ...stored }), [included.map((section) => section.pluginId).join(), stored]) // eslint-disable-line react-hooks/exhaustive-deps
  const filtered = useMemo(() => filterTree(tree, query), [tree, query])

  // The node of what is in front: the plugin's selected item, or the plugin itself on its home page.
  const inFront = sectionForPath(pathname)
  const frontItem = inFront ? contributionOf(inFront.pluginId)?.selected : null
  const selectedId = inFront ? frontItem ? scoped(inFront.pluginId, frontItem) : pathname === inFront.to ? pluginNodeId(inFront.pluginId) : null : selectedPlatform

  // what a plugin's node or item can do (its right-click menu and hover buttons); the workspace's own folders have only Open
  const menu = useCallback((node: TreeNode): TreeMenuItem[] => {
    const owner = ownerOf(node.id)
    return owner ? contributionOf(owner.pluginId)?.menu?.(owner.itemId) ?? [] : []
  }, [contributionOf])
  // a plugin's item dropped onto another of its items: the plugin moves it
  const drop = useCallback((dragged: TreeNode, target: TreeNode) => {
    const from = ownerOf(dragged.id)
    const to = ownerOf(target.id)
    if (!from?.itemId || !to?.itemId || from.pluginId !== to.pluginId) return
    contributionOf(from.pluginId)?.move?.(from.itemId, to.itemId)
  }, [contributionOf])
  // pictures dropped on one of a plugin's items (or its node): the plugin takes them; what it throws shows under the tree
  const [dropError, setDropError] = useState<string | null>(null)
  const dropPictures = useCallback(async (node: TreeNode, items: DraggedPicture[]) => {
    const owner = ownerOf(node.id)
    const take = owner ? contributionOf(owner.pluginId)?.dropPictures : undefined
    if (!owner || !take) return
    setDropError(null)
    try { await take(owner.itemId, items) } catch (cause) { setDropError(errorMessage(cause)) }
  }, [contributionOf])
  function select(node: TreeNode) {
    const owner = ownerOf(node.id)
    if (!owner) { setSelectedPlatform(node.id); return }
    const contribution = contributionOf(owner.pluginId)
    // A plugin that is not running yet (setup needed) opens its home, where the host asks for its setup.
    if (contribution) contribution.open(owner.itemId)
    else void navigate({ href: sections.find((section) => section.pluginId === owner.pluginId)!.to })
  }
  return <div className="flex h-full min-h-0 flex-col border-r border-sidebar-border bg-sidebar">
    <SectionHeader title="Workspace" icon={Workflow} className="border-b border-sidebar-border" actions={<><SectionAction label="Expand everything" onClick={() => setExpanded(expandAll(tree))}><Plus className="size-3.5" /></SectionAction><SectionAction label="Collapse everything" onClick={() => setExpanded(Object.fromEntries(included.map((section) => [pluginNodeId(section.pluginId), false])))}><Minus className="size-3.5" /></SectionAction></>} />
    <div className="relative m-2"><Search className="pointer-events-none absolute top-2 left-2 size-3.5 text-muted-foreground" /><Input aria-label="Search the workspace" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Find in workspace…" className="h-7 pl-7 pr-6 text-small" />{query ? <button type="button" onClick={() => setQuery('')} aria-label="Clear search" className="absolute top-2 right-2"><X className="size-3" /></button> : null}</div>
    <div className="min-h-0 flex-1 overflow-auto px-1.5 pb-4">
      <Tree nodes={filtered.tree} expanded={{ ...expanded, ...filtered.autoExpand }} onExpandedChange={setExpanded} selectedId={selectedId} onSelect={select} spacing={workspace.data?.settings.tree} label="Workspace explorer" menu={menu} onDrop={drop} onDropPictures={dropPictures} />
      {query && !filtered.tree.length ? <p className="p-3 text-small text-muted-foreground">Nothing matches.</p> : null}
    </div>
    <ErrorLine variant="banner" message={dropError} onClear={() => setDropError(null)} className="m-1.5 shrink-0" />
  </div>
}
