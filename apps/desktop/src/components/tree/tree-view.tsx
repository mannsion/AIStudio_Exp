import { Minus, Plus, type LucideIcon } from 'lucide-react'
import { useMemo, useState } from 'react'
import { ScrollArea } from '~/components/ui/scroll-area'
import { SectionAction, SectionHeader } from '~/components/ui/section-header'
import { cn } from '~/lib/utils'
import { remember, useApp } from '~/store/app-store'
import { Tree } from './tree'
import {
  expandAll as expandAllNodes,
  type TreeNode,
  type TreeSpacing,
} from './types'

function defaultExpanded(nodes: TreeNode[]): Record<string, boolean> {
  const first = nodes.find((node) => node.children?.length)
  return first ? { [first.id]: true } : {}
}

export type TreeViewProps = {
  nodes: TreeNode[]
  title?: string
  icon?: LucideIcon
  storageKey?: string
  spacing?: Partial<TreeSpacing>
  onSelect?: (node: TreeNode) => void
  className?: string
}

export function TreeView({
  nodes,
  title = 'Explorer',
  icon,
  storageKey,
  spacing,
  onSelect,
  className,
}: TreeViewProps) {
  const remembered = useApp((state) => storageKey ? state.remembered[storageKey] : undefined)
  const [localExpanded, setLocalExpanded] = useState(() => defaultExpanded(nodes))
  const expanded = useMemo(() => {
    if (remembered) {
      try { return JSON.parse(remembered) as Record<string, boolean> } catch { /* reset invalid runtime state */ }
    }
    return localExpanded
  }, [remembered, localExpanded])
  const setExpanded = (next: Record<string, boolean>) => {
    setLocalExpanded(next)
    if (storageKey) remember(storageKey, JSON.stringify(next))
  }
  const [selectedId, setSelectedId] = useState<string | null>(null)

  const allExpanded = useMemo(() => {
    const ids = Object.keys(expandAllNodes(nodes))
    return ids.length > 0 && ids.every((id) => expanded[id])
  }, [nodes, expanded])

  const hasChildren = useMemo(
    () => nodes.some((node) => (node.children?.length ?? 0) > 0),
    [nodes],
  )

  return (
    <div className={cn('flex min-h-0 flex-1 flex-col', className)}>
      <SectionHeader
        icon={icon}
        title={title}
        className="border-b border-sidebar-border bg-sidebar-accent/40"
        actions={
          hasChildren ? (
            <>
              <SectionAction
                label="Expand all"
                disabled={allExpanded}
                onClick={() => setExpanded(expandAllNodes(nodes))}
              >
                <Plus className="size-3.5" />
              </SectionAction>
              <SectionAction
                label="Collapse all"
                disabled={!allExpanded && Object.keys(expanded).length === 0}
                onClick={() => setExpanded({})}
              >
                <Minus className="size-3.5" />
              </SectionAction>
            </>
          ) : undefined
        }
      />

      <ScrollArea className="min-h-0 flex-1 px-1.5">
        <div className="py-1.5">
          {nodes.length === 0 ? (
            <p className="px-2 py-6 text-center font-mono text-tree text-muted-foreground">
              empty
            </p>
          ) : (
            <Tree
              nodes={nodes}
              expanded={expanded}
              onExpandedChange={setExpanded}
              selectedId={selectedId}
              onSelect={(node) => {
                setSelectedId(node.id)
                onSelect?.(node)
              }}
              spacing={spacing}
              label={title}
            />
          )}
        </div>
      </ScrollArea>
    </div>
  )
}
