import { useBootHold } from '~/components/startup/boot-cover'
import { ChevronRight, ChevronsDownUp, ChevronsUpDown, SquareArrowOutUpRight } from 'lucide-react'
import { type DragEvent, type KeyboardEvent, type PointerEvent, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { settingQuery } from '~/lib/settings-engine/api'
import { cn } from '~/lib/utils'
import { accentStyle } from '~/lib/accent'
import { treeIcons } from './icons'
import {
  flattenTree,
  resolveSpacing,
  type TreeMenuItem,
  type TreeSpacing,
  type TreeNode,
} from './types'
import { TreeAction } from './tree-action'
import { ContextMenu, type ContextMenuItem } from '~/components/ui/context-menu'
import { stableContext } from '~/lib/stable-context'
import { isAgentAttachmentDrag } from '~/components/agent-chat/drag-payload'
import { PICTURE_REST_MS, readDroppedPictures, usePictureDragActive } from '~/components/pictures/drag'
import { isPictureDrag } from '~/lib/pictures/drag'
import type { DraggedPicture } from '~/lib/pictures/types'
import { useDragAutoScroll } from './auto-scroll'
import { ErrorLine } from '~/components/ui/alert'
import { LoadingLine } from '~/components/ui/empty-state'
import { errorMessage } from '~/lib/format'
import { Badge } from '~/components/ui/badge'


type TreeContextValue = {
  expanded: Record<string, boolean>
  selectedId: string | null
  spacing: TreeSpacing
  toggle: (id: string) => void
  open: (id: string) => void
  close: (id: string) => void
  select: (node: TreeNode) => void
  menu?: (node: TreeNode) => TreeMenuItem[]
  onDrop?: (dragged: TreeNode, target: TreeNode) => void
  onDropPictures?: (node: TreeNode, items: DraggedPicture[]) => void | Promise<void>
  /** A picture drag is in progress somewhere in the app. */
  pictureDrag: boolean
}

const TreeContext = stableContext<TreeContextValue | null>('tree', null)

function useTree() {
  const context = useContext(TreeContext)
  if (!context) throw new Error('Tree components must be used within <Tree>')
  return context
}

export type TreeProps = {
  nodes: TreeNode[]
  /** omit both for a flat list */
  expanded?: Record<string, boolean>
  onExpandedChange?: (next: Record<string, boolean>) => void
  selectedId: string | null
  onSelect?: (node: TreeNode) => void
  spacing?: Partial<TreeSpacing>
  label?: string
  className?: string
  /**
   * What a row can do (`TreeMenuItem`): its right-click menu, which the tree opens with Open and Expand/Collapse, and its `quick`
   * items as buttons at the end of the row while it is hovered or one of them has focus.
   */
  menu?: (node: TreeNode) => TreeMenuItem[]
  /** A node marked `drag` was dropped onto one marked `drop`. */
  onDrop?: (dragged: TreeNode, target: TreeNode) => void
  /** Pictures were dropped on a node marked `pictures`. */
  onDropPictures?: (node: TreeNode, items: DraggedPicture[]) => void | Promise<void>
}

const NONE_EXPANDED: Record<string, boolean> = {}

export function Tree(props: TreeProps) {
  const supplied = props.spacing
  const complete = supplied && typeof supplied.indent === 'number' && typeof supplied.gap === 'number' && typeof supplied.control === 'number'
  const query = useQuery({ ...settingQuery('global', 'workspace/settings'), enabled: !complete })
  const defaults = complete ? supplied as TreeSpacing : query.data?.kind === 'json' ? (query.data.value as { tree: TreeSpacing }).tree : null
  useBootHold(!defaults && !query.isError)
  if (!defaults) return query.isError ? <ErrorLine variant="inline" message={errorMessage(query.error)} className="p-2" /> : <LoadingLine what="tree settings" className="p-2 text-small" />
  return <ConfiguredTree {...props} defaults={defaults} />
}

function ConfiguredTree({
  nodes,
  expanded = NONE_EXPANDED,
  onExpandedChange,
  selectedId,
  onSelect,
  spacing,
  label = 'Tree',
  className,
  menu,
  onDrop,
  onDropPictures,
  defaults,
}: TreeProps & { defaults: TreeSpacing }) {
  const rows = useMemo(() => flattenTree(nodes, expanded), [nodes, expanded])
  const resolved = useMemo(
    () => resolveSpacing(defaults, spacing),
    [defaults, spacing],
  )

  const root = useRef<HTMLDivElement>(null)
  const pictureDrag = usePictureDragActive()
  useDragAutoScroll(root, pictureDrag)

  const value = useMemo<TreeContextValue>(
    () => ({
      expanded,
      selectedId,
      spacing: resolved,
      toggle: (id) => onExpandedChange?.({ ...expanded, [id]: !expanded[id] }),
      open: (id) => onExpandedChange?.({ ...expanded, [id]: true }),
      close: (id) => onExpandedChange?.({ ...expanded, [id]: false }),
      select: (node) => onSelect?.(node),
      menu,
      onDrop,
      onDropPictures,
      pictureDrag,
    }),
    [expanded, selectedId, resolved, onExpandedChange, onSelect, menu, onDrop, onDropPictures, pictureDrag],
  )

  function handleKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    if (rows.length === 0) return
    const currentIndex = Math.max(
      0,
      rows.findIndex((row) => row.node.id === selectedId),
    )
    const current = rows[currentIndex]
    if (!current) return

    switch (event.key) {
      case 'ArrowDown': {
        event.preventDefault()
        const next = rows[Math.min(rows.length - 1, currentIndex + 1)]
        if (next) onSelect?.(next.node)
        break
      }
      case 'ArrowUp': {
        event.preventDefault()
        const next = rows[Math.max(0, currentIndex - 1)]
        if (next) onSelect?.(next.node)
        break
      }
      case 'ArrowRight': {
        event.preventDefault()
        if (current.hasChildren && !expanded[current.node.id]) {
          value.open(current.node.id)
        } else if (current.hasChildren) {
          const child = rows[currentIndex + 1]
          if (child) onSelect?.(child.node)
        }
        break
      }
      case 'ArrowLeft': {
        event.preventDefault()
        if (current.hasChildren && expanded[current.node.id]) {
          value.close(current.node.id)
        } else if (current.parentId) {
          const parent = rows.find((row) => row.node.id === current.parentId)
          if (parent) onSelect?.(parent.node)
        }
        break
      }
      case 'Home': {
        event.preventDefault()
        const first = rows[0]
        if (first) onSelect?.(first.node)
        break
      }
      case 'Enter':
      case ' ': {
        event.preventDefault()
        if (current.hasChildren) value.toggle(current.node.id)
        else value.select(current.node)
        break
      }
      case 'End': {
        event.preventDefault()
        const last = rows[rows.length - 1]
        if (last) onSelect?.(last.node)
        break
      }
      default:
        break
    }
  }

  return (
    <TreeContext.Provider value={value}>
      <div
        ref={root}
        role="tree"
        aria-label={label}
        tabIndex={0}
        onKeyDown={handleKeyDown}
        className={cn(
          'font-sans text-ui outline-none focus-visible:ring-2 focus-visible:ring-sidebar-ring/40',
          className,
        )}
      >
        {nodes.map((node) => (
          <TreeItem key={node.id} node={node} depth={0} />
        ))}
      </div>
    </TreeContext.Provider>
  )
}

type TreeItemProps = {
  node: TreeNode
  depth: number
}

/** Left padding of every row before its depth indent. */
const INSET = 4

/** What a tree row's drag carries (only rows of a tree read it). */
const TREE_DRAG = 'application/x-aistudio-tree-node'
/** How long a dragged node hovers over a closed one before it opens. */
const OPEN_ON_HOVER_MS = PICTURE_REST_MS

/** The node being dragged and every id inside it (a drag's data cannot be read while it moves over rows). */
let dragging: { node: TreeNode; inside: Set<string> } | null = null

function idsInside(node: TreeNode, into = new Set<string>()): Set<string> {
  into.add(node.id)
  for (const child of node.children ?? []) idsInside(child, into)
  return into
}

/** A name cut off by the row's width shows whole in the row's tooltip: set as the pointer comes in, on the DOM (no re-render). */
function titleIfCut(event: PointerEvent<HTMLElement>) {
  const row = event.currentTarget
  const label = row.querySelector<HTMLElement>('[data-tree-label]')
  if (label && label.scrollWidth > label.clientWidth) row.title = label.textContent ?? ''
  else row.removeAttribute('title')
}

/**
 * One row: a fixed-width chevron column (empty for leaves, so icons and labels line up), the icon,
 * the label. Each level indents by `indent` (default: the chevron's width), so a child's chevron
 * sits under its parent's icon; a thin guide runs under each ancestor's chevron.
 */
/**
 * A row's item in its right-click menu. The menu closes first and the item runs on the next frame, so a dialog it opens takes
 * the focus from a closed menu (Radix would otherwise return the focus to the row and leave the page inert).
 */
const menuEntry = (item: TreeMenuItem): ContextMenuItem => ({
  label: item.label, icon: item.icon, destructive: item.destructive, disabled: item.disabled,
  onSelect: () => { requestAnimationFrame(() => item.onSelect()) },
})

function TreeItem({ node, depth }: TreeItemProps) {
  const { expanded, selectedId, spacing, toggle, open, select, menu, onDrop, onDropPictures, pictureDrag } = useTree()
  const items = menu?.(node) ?? []
  const quick = items.filter((item) => item.quick || item.destructive)
  const { indent, gap, control } = spacing

  const hasChildren = (node.children?.length ?? 0) > 0
  const isOpen = !!expanded[node.id]
  const isSelected = selectedId === node.id
  const Icon = node.glyph ?? (node.icon ? treeIcons[node.icon] : null)
  // dragging: a node marked `drag` onto one marked `drop`, never into itself or a node inside it; a closed node opens
  // when a drag rests on it
  const [over, setOver] = useState(false)
  const opening = useRef<ReturnType<typeof setTimeout> | null>(null)
  const stopOpening = () => { if (opening.current) { clearTimeout(opening.current); opening.current = null } }
  useEffect(() => stopOpening, [])
  const draggable = Boolean(onDrop && node.drag)
  const accepts = (event: DragEvent) => Boolean(onDrop && node.drop && dragging && !dragging.inside.has(node.id) && event.dataTransfer.types.includes(TREE_DRAG))
  const leave = () => { setOver(false); stopOpening() }
  // spring-loaded: a picture drag (or an old attachment drag) resting on any node opens it like a click, and a collapsed
  // one expands, so the page follows the drag; child crossings are counted
  const takesPictures = Boolean(node.pictures && onDropPictures)
  const [springing, setSpringing] = useState(false)
  const springTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const crossings = useRef(0)
  const now = useRef({ node, hasChildren, isOpen, isSelected, open, select })
  now.current = { node, hasChildren, isOpen, isSelected, open, select }
  const stopSpring = () => {
    crossings.current = 0
    if (springTimer.current) { clearTimeout(springTimer.current); springTimer.current = null }
    setSpringing(false)
  }
  useEffect(() => () => { if (springTimer.current) clearTimeout(springTimer.current) }, [])
  // a drag that ended elsewhere (its source may be gone, so no dragend reached us) stops the spring
  useEffect(() => { if (!pictureDrag && springing) stopSpring() }, [pictureDrag, springing])
  useEffect(() => {
    if (!springing) return
    window.addEventListener('dragend', stopSpring)
    window.addEventListener('drop', stopSpring)
    return () => { window.removeEventListener('dragend', stopSpring); window.removeEventListener('drop', stopSpring) }
  }, [springing])
  const springDrag = (event: DragEvent) => isPictureDrag(event) || isAgentAttachmentDrag(event)

  // the right-click menu: Open and Expand/Collapse, then the row's own items, destructive ones last
  const own = items.filter((item) => !item.destructive), destructive = items.filter((item) => item.destructive)
  const contextItems: ContextMenuItem[] = [
    { label: 'Open', icon: SquareArrowOutUpRight, onSelect: () => select(node) },
    ...hasChildren ? [{ label: isOpen ? 'Collapse' : 'Expand', icon: isOpen ? ChevronsDownUp : ChevronsUpDown, onSelect: () => toggle(node.id) }] : [],
    ...own.length ? [null, ...own.map(menuEntry)] : [],
    ...destructive.length ? [null, ...destructive.map(menuEntry)] : [],
  ]

  return (
    <div role="none" style={node.accent ? accentStyle(node.accent) : undefined}>
      <ContextMenu items={contextItems}>
      <div
        role="treeitem"
        aria-level={depth + 1}
        aria-selected={isSelected}
        aria-expanded={hasChildren ? isOpen : undefined}
        data-depth={depth}
        data-node-id={node.id}
        data-opening={springing && !takesPictures && (!isSelected || (hasChildren && !isOpen)) ? '' : undefined}
        onPointerEnter={titleIfCut}
        onClick={() => select(node)}
        onDoubleClick={() => hasChildren && toggle(node.id)}
        draggable={draggable || undefined}
        onDragStart={draggable ? (event) => {
          event.stopPropagation()
          dragging = { node, inside: idsInside(node) }
          event.dataTransfer.setData(TREE_DRAG, node.id)
          event.dataTransfer.effectAllowed = 'move'
        } : undefined}
        onDragEnd={draggable ? () => { dragging = null } : undefined}
        onDragEnter={(event) => {
          if (!springDrag(event)) return
          crossings.current += 1
          if (crossings.current > 1) return
          setSpringing(true)
          springTimer.current = setTimeout(() => {
            springTimer.current = null
            const current = now.current
            if (current.hasChildren && !current.isOpen) current.open(current.node.id)
            if (!current.isSelected) current.select(current.node)
          }, PICTURE_REST_MS)
        }}
        onDragOver={(event) => {
          if (springDrag(event)) {
            // a node marked `pictures` takes picture drops; any other only reacts, and takes no drop itself
            if (takesPictures && isPictureDrag(event)) { event.preventDefault(); event.dataTransfer.dropEffect = 'copy' } else event.dataTransfer.dropEffect = 'none'
            return
          }
          if (!accepts(event)) return
          event.preventDefault()
          event.dataTransfer.dropEffect = 'move'
          if (!over) setOver(true)
          if (hasChildren && !isOpen && !opening.current) opening.current = setTimeout(() => { opening.current = null; open(node.id) }, OPEN_ON_HOVER_MS)
        }}
        onDragLeave={(event) => {
          leave()
          if (springDrag(event) && --crossings.current <= 0) stopSpring()
        }}
        onDrop={(event) => {
          leave()
          if (springDrag(event)) {
            stopSpring()
            if (takesPictures && isPictureDrag(event)) {
              const items = readDroppedPictures(event)
              if (items.length) { event.preventDefault(); event.stopPropagation(); void onDropPictures!(node, items) }
            }
            return
          }
          if (!accepts(event)) return
          event.preventDefault()
          const source = dragging!.node
          dragging = null
          onDrop!(source, node)
        }}
        style={{ paddingLeft: INSET + depth * indent }}
        className={cn(
          'group/row relative flex h-[22px] cursor-pointer select-none items-center rounded-sm pr-1 leading-none',
          over || (springing && takesPictures)
            ? 'bg-primary/15 text-foreground ring-1 ring-primary ring-inset'
            : springing && (!isSelected || (hasChildren && !isOpen))
            ? 'bg-primary/10 text-foreground ring-1 ring-primary/30 ring-inset'
            : pictureDrag && takesPictures
            ? 'text-sidebar-foreground ring-1 ring-primary/30 ring-inset'
            : isSelected
            ? 'bg-sidebar-accent text-sidebar-accent-foreground'
            : 'text-sidebar-foreground hover:bg-sidebar-accent/50',
        )}
      >
        {Array.from({ length: depth }, (_, level) => (
          <span
            key={level}
            aria-hidden="true"
            className="absolute top-0 bottom-0 w-px bg-border"
            style={{ left: INSET + level * indent + Math.floor(control / 2) }}
          />
        ))}
        <span className="grid shrink-0 place-items-center" style={{ width: control, height: control }}>
          {hasChildren ? (
            <button
              type="button"
              tabIndex={-1}
              aria-label={isOpen ? 'Collapse' : 'Expand'}
              onClick={(event) => {
                event.stopPropagation()
                toggle(node.id)
              }}
              className="grid size-full place-items-center rounded-sm text-muted-foreground hover:bg-sidebar-accent hover:text-foreground"
            >
              <ChevronRight className={cn('size-3.5 transition-transform duration-100', isOpen && 'rotate-90')} />
            </button>
          ) : null}
        </span>
        <span className="flex min-w-0 flex-1 items-center" style={{ gap }}>
          {/* inside a plugin's node, icons take its color */}
          {Icon ? <Icon aria-hidden="true" className="size-3.5 shrink-0 text-[var(--group,var(--muted-foreground))]" /> : null}
          <span data-tree-label="" className={cn('truncate', node.muted && 'opacity-60', node.accent && 'font-medium')}>{node.label}</span>
          {node.marker ? <span title={node.marker} aria-label={node.marker} className="size-1.5 shrink-0 rounded-full bg-primary" /> : null}
        </span>
        {node.badge !== undefined ? <Badge className="ml-1">{node.badge}</Badge> : null}
        {quick.length ? (
          <span
            onClick={(event) => event.stopPropagation()}
            onDoubleClick={(event) => event.stopPropagation()}
            onKeyDown={(event) => event.stopPropagation()}
            className="ml-1 flex shrink-0 items-center gap-0.5 opacity-0 transition-opacity group-hover/row:opacity-100 focus-within:opacity-100"
          >
            {quick.map((item) => <TreeAction key={item.label} label={item.label} destructive={item.destructive} disabled={item.disabled} onClick={item.onSelect}>
              <item.icon className={item.destructive ? 'size-3' : 'size-3.5'} />
            </TreeAction>)}
          </span>
        ) : null}
      </div>
      </ContextMenu>

      {hasChildren && isOpen ? (
        <div
          role="group"
          className={cn(
            'grid transition-[grid-template-rows] duration-150 ease-out',
            isOpen ? 'grid-rows-[1fr]' : 'grid-rows-[0fr]',
          )}
        >
          <div className="overflow-hidden">
            {node.children?.map((child) => (
              <TreeItem key={child.id} node={child} depth={depth + 1} />
            ))}
          </div>
        </div>
      ) : null}
    </div>
  )
}
