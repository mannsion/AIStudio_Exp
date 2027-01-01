import * as Menu from '@radix-ui/react-dropdown-menu'
import * as Popover from '@radix-ui/react-popover'
import { CircleAlert, Copy, Crosshair, Flag, LayoutGrid, Maximize, Minus, Pencil, Plus, Scissors, Trash2, TriangleAlert, Unlink } from 'lucide-react'
import {
  memo, useCallback, useEffect, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState,
  type KeyboardEvent as ReactKeyboardEvent, type PointerEvent as ReactPointerEvent, type ReactNode, type Ref,
} from 'react'
import { Button } from '~/components/ui/button'
import { Tip } from '~/components/ui/tooltip'
import { cn } from '~/lib/utils'
import type { ComponentRecipe, MergeMethodId, MergeOpNode, MergeSource } from '~/plugins/model-studio/contracts/merge'
import type { ArchitectureView } from '~/plugins/model-studio/domain/merge/architectures'
import { connect, disconnect, layoutGraph, nextNodeId, removeOperation, setOperation, setOutput } from '~/plugins/model-studio/domain/merge/graph'
import { bandAverages } from '~/plugins/model-studio/domain/merge/matrix'
import { MERGE_METHODS, MERGE_METHOD_GROUPS, methodSpec, type MergeMethodGroup, type MergeMethodSpec } from '~/plugins/model-studio/domain/merge/methods'
import { dependsOn } from './inputs-editor'
import { MethodPicker } from './method-picker'
import type { GraphProblem } from './node-inspector'
import { OpGlyph, SourceBadge, formatAlpha, heatColor, sourceColor } from './theme'

type Graph = Extract<ComponentRecipe, { mode: 'graph' }>
type Pt = { x: number; y: number }
type Viewport = { x: number; y: number; z: number }
type Slot = 'base' | number
type Edge = { key: string; from: string; to: string; slot: Slot; color: string; dashed: boolean }

const CARD_W = 232
const HEAD = 36
const ROW = 26
const PAD = 6
const FOOT = 44
const SRC_W = 196
const SRC_H = 44
const OUT_W = 148
const OUT_H = 64
const GAP_X = 84
const GAP_Y = 28
const MIN_Z = 0.4
const MAX_Z = 2
const GRID = 8
const OUTPUT = 'output'
const NEUTRAL = 'var(--muted-foreground)'
const GROUP_COLOR: Record<MergeMethodGroup, string> = {
  blend: 'oklch(0.62 0.16 270)', difference: 'oklch(0.72 0.15 70)', consensus: 'oklch(0.64 0.14 160)', average: 'oklch(0.62 0.12 220)', structure: 'oklch(0.64 0.17 335)',
}
const MENU_ITEM = 'flex cursor-default items-center gap-2 rounded px-2 py-1.5 text-ui outline-none select-none data-highlighted:bg-accent data-disabled:pointer-events-none data-disabled:opacity-45'
const MENU_BOX = 'z-50 min-w-52 rounded-md border border-border bg-popover p-1 text-popover-foreground shadow-lg'

const clampZoom = (z: number) => Math.min(MAX_Z, Math.max(MIN_Z, z))
const snap = (value: number) => Math.round(value / GRID) * GRID
const specOf = (node: MergeOpNode): MergeMethodSpec<string> | null => methodSpec(node.method)
const baseRow = (node: MergeOpNode) => Boolean(specOf(node)?.needsBase) || node.base !== null
const inputRows = (node: MergeOpNode) => Math.max(node.inputs.length, specOf(node)?.inputs.min ?? 0)
const hasAddRow = (node: MergeOpNode) => inputRows(node) < (specOf(node)?.inputs.max ?? 8)
const rowsOf = (node: MergeOpNode) => (baseRow(node) ? 1 : 0) + inputRows(node) + (hasAddRow(node) ? 1 : 0)
const heightOf = (node: MergeOpNode) => HEAD + PAD + rowsOf(node) * ROW + PAD + FOOT
const rowIndex = (node: MergeOpNode, slot: Slot) => slot === 'base' ? 0 : (baseRow(node) ? 1 : 0) + slot
const isPlaced = (position: Pt | undefined) => Boolean(position && (position.x !== 0 || position.y !== 0))

/** The method's group color as the stripe of a card. */
const stripeOf = (node: MergeOpNode) => GROUP_COLOR[specOf(node)?.group ?? 'blend']

/** What the layout function returned, as a map of ids to places (it may answer with a graph, a map, a record or a list). */
function readLayout(raw: unknown): Map<string, Pt> {
  const out = new Map<string, Pt>()
  const put = (id: unknown, at: unknown) => {
    const point = at as Pt | undefined
    if (typeof id === 'string' && point && Number.isFinite(point.x) && Number.isFinite(point.y)) out.set(id, { x: point.x, y: point.y })
  }
  if (raw instanceof Map) raw.forEach((at, id) => put(id, at))
  else if (Array.isArray(raw)) raw.forEach((item) => put((item as { id?: unknown })?.id, item))
  else if (raw && typeof raw === 'object') {
    const record = raw as { nodes?: MergeOpNode[]; positions?: Record<string, Pt> }
    if (Array.isArray(record.nodes)) {
      record.nodes.forEach((node) => put(node.id, node.position))
      Object.entries(record.positions ?? {}).forEach(([id, at]) => put(id, at))
    } else Object.entries(raw as Record<string, Pt>).forEach(([id, at]) => put(id, at))
  }
  return out
}

/** A plain columns-by-depth layout, used for whatever the domain layout leaves unplaced. */
function columns(graph: Graph, sources: readonly MergeSource[]): Map<string, Pt> {
  const depth = new Map<string, number>()
  const of = (ref: string, seen: Set<string>): number => {
    const node = graph.nodes.find((item) => item.id === ref)
    if (!node) return 0
    if (depth.has(ref)) return depth.get(ref)!
    if (seen.has(ref)) return 1
    seen.add(ref)
    const value = 1 + Math.max(0, ...node.inputs.map((input) => of(input.ref, seen)), node.base ? of(node.base, seen) : 0)
    depth.set(ref, value)
    return value
  }
  graph.nodes.forEach((node) => of(node.id, new Set()))
  const levels = Math.max(0, ...depth.values())
  const stacks: { id: string; height: number }[][] = Array.from({ length: levels + 2 }, () => [])
  sources.forEach((source) => stacks[0]!.push({ id: source.id, height: SRC_H }))
  graph.nodes.forEach((node) => stacks[depth.get(node.id) ?? 1]!.push({ id: node.id, height: heightOf(node) }))
  stacks[levels + 1]!.push({ id: OUTPUT, height: OUT_H })
  const totals = stacks.map((stack) => stack.reduce((sum, item) => sum + item.height, 0) + Math.max(0, stack.length - 1) * GAP_Y)
  const tallest = Math.max(...totals)
  const out = new Map<string, Pt>()
  stacks.forEach((stack, column) => {
    let y = (tallest - totals[column]!) / 2
    const x = column === 0 ? 0 : SRC_W + GAP_X + (column - 1) * (CARD_W + GAP_X)
    stack.forEach((item) => { out.set(item.id, { x, y }); y += item.height + GAP_Y })
  })
  return out
}

function arrange(graph: Graph, sources: readonly MergeSource[]): Map<string, Pt> {
  const fallback = columns(graph, sources)
  let domain = new Map<string, Pt>()
  try { domain = readLayout(layoutGraph(graph, sources as MergeSource[]) as unknown) } catch { /* the plain columns stand in */ }
  const out = new Map<string, Pt>()
  fallback.forEach((at, id) => out.set(id, domain.get(id) ?? at))
  return out
}

// ---- drawing pieces --------------------------------------------------------------------------

/** The band averages of an operation's α as a row of small bars. */
function Spark({ values, max }: { values: number[]; max: number }) {
  if (!values.length) return <span className="h-[22px] w-[84px]" />
  const width = 84
  const height = 22
  const gap = 1.5
  const bar = Math.max(2, (width - gap * (values.length - 1)) / values.length)
  return <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} className="shrink-0" aria-hidden>
    {values.map((value, at) => {
      const h = Math.max(1.5, Math.min(1, Math.max(0, value) / (max || 1)) * (height - 2))
      return <rect key={at} x={at * (bar + gap)} y={height - h} width={bar} height={h} rx={1.2} fill={heatColor(value, 'alpha')} />
    })}
  </svg>
}

/** The settings of an operation that differ from the method's defaults, in a few words. */
function settingsText(node: MergeOpNode, spec: MergeMethodSpec<string>): string {
  const parts = [`α ${formatAlpha(node.weights.default)}`]
  for (const param of spec.params) {
    const value = node.params[param.name] ?? param.default
    if (value === param.default) continue
    parts.push(typeof value === 'boolean' ? `${value ? '' : 'no '}${param.label.toLowerCase()}` : `${param.label.toLowerCase()} ${formatAlpha(value)}`)
  }
  return parts.join(' · ')
}

type Peer = { label: string; method: MergeMethodId | null; source: MergeSource | null }

const Port = memo(function Port({ y, color, dashed }: { y: number; color?: string; dashed?: boolean }) {
  return <span aria-hidden className={cn('pointer-events-none absolute size-3 rounded-full border-2 bg-card transition-transform duration-150', dashed ? 'border-dashed border-muted-foreground' : 'border-muted-foreground')}
    style={{ left: -6, top: y - 6, ...(color ? { borderColor: color, background: color } : {}) }} />
})

type CardProps = {
  node: MergeOpNode
  pos: Pt
  selected: boolean
  isOutput: boolean
  level: 'error' | 'warning' | null
  issues: string[]
  flash: boolean
  renaming: boolean
  readOnly: boolean
  view: ArchitectureView | null
  peers: Map<string, Peer>
  register: (id: string, element: HTMLElement | null) => void
  onRename: (id: string, label: string | null) => void
  onStartRename: (id: string) => void
}

/** One operation: header, an input row per input (and a dashed one for the base), then its α sparkline and settings. */
const OpCard = memo(function OpCard({ node, pos, selected, isOutput, level, issues, flash, renaming, readOnly, view, peers, register, onRename, onStartRename }: CardProps) {
  const spec = specOf(node)
  const bands = useMemo(() => view ? bandAverages(view, node.weights) : [], [view, node.weights])
  const [draft, setDraft] = useState(node.label)
  const settled = useRef(false)
  useEffect(() => { if (renaming) { setDraft(node.label); settled.current = false } }, [renaming, node.label])
  const finishRename = (label: string | null) => { if (settled.current) return; settled.current = true; onRename(node.id, label) }
  const withBase = baseRow(node)
  const rows = inputRows(node)
  const base = withBase ? (node.base ? peers.get(node.base) : null) : null
  const portY = (slot: Slot) => HEAD + PAD + rowIndex(node, slot) * ROW + ROW / 2
  const rowBox = 'relative mx-1.5 flex items-center gap-1.5 rounded-md px-1.5 text-small transition-colors duration-150 data-[hot=true]:bg-primary/15 data-[hot=bad]:bg-destructive/15'

  const ref = (id: string): ReactNode => {
    const peer = peers.get(id)
    if (peer?.source) return <><SourceBadge id={id} size="xs" /><span className="min-w-0 flex-1 truncate text-muted-foreground">{peer.source.name}</span></>
    return <>
      <span className="grid size-4 shrink-0 place-items-center rounded bg-muted text-muted-foreground">{peer?.method ? <OpGlyph method={peer.method} /> : null}</span>
      <span className="min-w-0 flex-1 truncate">{peer?.label ?? id}</span>
    </>
  }

  return <div ref={(element) => register(node.id, element)} data-merge={`op:${node.id}`} data-item={node.id} data-kind="op" data-drop-node={node.id} role="group" aria-label={`${node.label}, ${spec?.label ?? node.method}`}
    style={{ transform: `translate(${pos.x}px, ${pos.y}px)`, width: CARD_W, height: heightOf(node) }}
    className={cn('group/node absolute left-0 top-0 select-none rounded-xl border bg-card text-card-foreground shadow-sm transition-[box-shadow,border-color] duration-150',
      selected ? 'border-primary shadow-lg shadow-primary/20 ring-2 ring-primary/50' : 'border-border hover:border-foreground/30 hover:shadow-md',
      level === 'error' && 'border-destructive', level === 'warning' && !selected && 'border-amber-500/70', flash && 'ring-2 ring-destructive',
      'data-[hot=true]:ring-2 data-[hot=true]:ring-primary/50 data-[hot=bad]:ring-2 data-[hot=bad]:ring-destructive',
      readOnly ? 'cursor-default' : 'cursor-grab active:cursor-grabbing')}>
    <span aria-hidden className="absolute inset-y-2.5 left-0 w-1 rounded-r-full" style={{ background: stripeOf(node) }} />
    <div className="flex items-center gap-2 pl-3.5 pr-3" style={{ height: HEAD }} onDoubleClick={() => { if (!readOnly) onStartRename(node.id) }}>
      <span className="grid size-5 shrink-0 place-items-center rounded-md bg-muted text-muted-foreground"><OpGlyph method={node.method} /></span>
      {renaming
        ? <input autoFocus value={draft} aria-label="Operation name" spellCheck={false} data-interactive onChange={(event) => setDraft(event.target.value)} onFocus={(event) => event.target.select()}
          onBlur={() => finishRename(draft.trim() || null)}
          onKeyDown={(event) => { event.stopPropagation(); if (event.key === 'Enter') finishRename(draft.trim() || null); if (event.key === 'Escape') finishRename(null) }}
          className="h-6 min-w-0 flex-1 rounded bg-background px-1 text-small font-semibold outline-none ring-2 ring-ring/60" />
        : <span className="min-w-0 truncate text-small font-semibold">{node.label || node.id}</span>}
      {renaming || (node.label || node.id) === (spec?.label ?? node.method) ? null : <span className="min-w-0 shrink-[2] truncate text-[10px] text-muted-foreground">{spec?.label ?? node.method}</span>}
      <span className="ml-auto flex shrink-0 items-center gap-1">
        {issues.length
          ? <Tip label={<span className="block max-w-64 space-y-0.5">{issues.map((text, at) => <span key={at} className="block">{text}</span>)}</span>}>
            <span className={cn('grid size-4 place-items-center', level === 'error' ? 'text-destructive' : 'text-amber-500')} tabIndex={-1} data-interactive>
              {level === 'error' ? <CircleAlert className="size-3.5" /> : <TriangleAlert className="size-3.5" />}
            </span>
          </Tip>
          : null}
        {isOutput ? <span className="rounded-full bg-emerald-500/15 px-1.5 py-px text-[9px] font-medium text-emerald-700 dark:text-emerald-400">out</span> : null}
      </span>
    </div>

    <div className="relative" style={{ paddingTop: PAD }}>
      {withBase
        ? <div data-drop-node={node.id} data-slot="base" style={{ height: ROW }} className={cn(rowBox, 'border border-dashed', node.base || !spec?.needsBase ? 'border-border/80' : 'border-destructive/60')}>
          <span className="shrink-0 text-[10px] uppercase tracking-wide text-muted-foreground">base</span>
          {node.base ? ref(node.base) : <span className="italic text-muted-foreground">connect a base…</span>}
        </div>
        : null}
      {Array.from({ length: rows }, (_, at) => {
        const input = node.inputs[at]
        return <div key={at} data-drop-node={node.id} data-slot={at} style={{ height: ROW }}
          className={cn(rowBox, input ? 'hover:bg-accent/50' : 'border border-dashed border-border/80')}>
          {input
            ? <>
              {ref(input.ref)}
              <span className="shrink-0 tabular-nums text-muted-foreground">× {formatAlpha(input.weight)}</span>
              {input.weights ? <span className="shrink-0 rounded-full bg-primary/15 px-1.5 py-px text-[9px] font-medium text-primary">curve</span> : null}
            </>
            : <span className="italic text-muted-foreground">connect an input…</span>}
        </div>
      })}
      {hasAddRow(node)
        ? <div data-drop-node={node.id} data-slot="new" style={{ height: ROW }}
          className={cn(rowBox, 'justify-center text-[11px] text-muted-foreground opacity-0 transition-opacity group-hover/node:opacity-60 group-data-[connecting=true]/canvas:opacity-100')}>+ input</div>
        : null}
    </div>

    <div className="absolute inset-x-0 bottom-0 flex items-center gap-2 border-t border-border/70 px-3" style={{ height: FOOT }}>
      <span title={bands.map((band) => `${band.label} ${formatAlpha(band.value)}`).join(' · ')}><Spark values={bands.map((band) => band.value)} max={spec?.alphaRange.max ?? 1} /></span>
      <span className="min-w-0 flex-1 truncate text-right text-[10px] tabular-nums text-muted-foreground" title={spec ? settingsText(node, spec) : ''}>{spec ? settingsText(node, spec) : ''}</span>
    </div>

    {withBase ? <Port y={portY('base')} dashed /> : null}
    {Array.from({ length: rows }, (_, at) => <Port key={at} y={portY(at)} />)}
    <span data-port-out={node.id} aria-hidden title="Drag to an input to connect" className="group/port absolute grid size-5 cursor-crosshair place-items-center" style={{ right: -10, top: HEAD / 2 - 10 }}>
      <span className="size-3 rounded-full border-2 border-muted-foreground bg-card transition-transform duration-150 group-hover/port:scale-150 group-hover/port:border-primary" />
    </span>
  </div>
})

// ---- the canvas ------------------------------------------------------------------------------

export type GraphCanvasApi = { fit: () => void; arrange: () => void; zoomTo: (zoom: number) => void; reveal: (id: string) => void }

type MenuState = { x: number; y: number; kind: 'canvas' | 'node' | 'edge'; id: string | null; edge: Edge | null; at: Pt }
type Latest = {
  graph: Graph; sources: MergeSource[]; selected: string | null; readOnly: boolean
  onSelect: (id: string | null) => void; onChange: (graph: Graph) => void; onAddOperation: (method: MergeMethodId, at: { x: number; y: number }) => void
  positions: Map<string, Pt>; edges: Edge[]
}

/**
 * The recipe as a node graph. Models sit in the left column, each operation is a card with a row per input, and the result
 * leaves through Output. Drag from a round port to an input row to connect; click an edge and press Delete to cut it;
 * drag cards to arrange them; drag the background to pan and scroll to zoom. Right-click for menus. The canvas takes the
 * keyboard when focused: arrows move between operations (Alt+arrows nudge one), Delete removes, F2 renames, Ctrl+D
 * duplicates, F fits, + / − / 0 zoom, Shift+F10 opens the menu.
 */
export function GraphCanvas({
  graph, sources, view, selected, problems, onSelect, onChange, onAddOperation, readOnly = false, outputStatus, viewport, onViewport, apiRef,
}: {
  graph: Graph
  sources: MergeSource[]
  /** The model component's blocks, for each card's α sparkline. */
  view: ArchitectureView | null
  selected: string | null
  problems: GraphProblem[]
  onSelect: (id: string | null) => void
  onChange: (graph: Graph) => void
  /** A method was chosen to add; `at` is the canvas place for the new card. */
  onAddOperation: (method: MergeMethodId, at: { x: number; y: number }) => void
  readOnly?: boolean
  /** What the Output node says under its title (the selected candidate's status). */
  outputStatus?: ReactNode
  /** Where the canvas was left, to restore it; reported (debounced) as it changes. */
  viewport?: Viewport | null
  onViewport?: (viewport: Viewport) => void
  apiRef?: Ref<GraphCanvasApi>
}) {
  const host = useRef<HTMLDivElement>(null)
  const world = useRef<HTMLDivElement>(null)
  const temp = useRef<SVGPathElement>(null)
  const nodeEls = useRef(new Map<string, HTMLElement>())
  const edgeEls = useRef(new Map<string, (SVGPathElement | undefined)[]>())
  const live = useRef(new Map<string, Pt>())
  const vp = useRef<Viewport>(viewport ?? { x: 48, y: 48, z: 1 })
  const drag = useRef<{ kind: 'pan' | 'node' | 'connect'; id: string; pointer: number; sx: number; sy: number; ox: number; oy: number; moved: boolean } | null>(null)
  const pointers = useRef(new Map<string, Pt>())
  const pinch = useRef<{ d0: number; vp0: Viewport; mid0: Pt } | null>(null)
  const hot = useRef<HTMLElement | null>(null)
  const timers = useRef<{ notice?: number; flash?: number; commit?: number; settle?: number }>({})
  const fitted = useRef(false)

  const [zoom, setZoom] = useState(vp.current.z)
  const [edgeSel, setEdgeSel] = useState<Edge | null>(null)
  const [flash, setFlash] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [renaming, setRenaming] = useState<string | null>(null)
  const [connecting, setConnecting] = useState(false)
  const [menu, setMenu] = useState<MenuState | null>(null)
  const [picker, setPicker] = useState(false)

  // ---- what is drawn ----
  const shown = useMemo(() => {
    const used = new Set(graph.nodes.flatMap((node) => [...node.inputs.map((input) => input.ref), node.base ?? '']))
    return sources.filter((source) => source.feeds === 'model' || used.has(source.id))
  }, [graph.nodes, sources])
  const unplaced = graph.nodes.some((node) => !isPlaced(node.position)) || shown.some((source) => !graph.positions?.[source.id]) || !graph.positions?.[OUTPUT]
  const auto = useMemo(() => unplaced ? arrange(graph, shown) : new Map<string, Pt>(), [unplaced, graph, shown])
  const positions = useMemo(() => {
    const out = new Map<string, Pt>()
    shown.forEach((source) => out.set(source.id, graph.positions?.[source.id] ?? auto.get(source.id) ?? { x: 0, y: 0 }))
    graph.nodes.forEach((node) => out.set(node.id, isPlaced(node.position) ? node.position : auto.get(node.id) ?? { x: 0, y: 0 }))
    const end = graph.nodes.find((node) => node.id === graph.output)
    const right = Math.max(0, ...[...out.entries()].map(([id, at]) => at.x + (graph.nodes.some((node) => node.id === id) ? CARD_W : SRC_W)))
    const base = out.get(graph.output)
    out.set(OUTPUT, graph.positions?.[OUTPUT] ?? auto.get(OUTPUT) ?? { x: right + GAP_X, y: base && end ? base.y + heightOf(end) / 2 - OUT_H / 2 : 0 })
    return out
  }, [graph, shown, auto])

  const peers = useMemo(() => {
    const out = new Map<string, Peer>()
    shown.forEach((source) => out.set(source.id, { label: source.name, method: null, source }))
    graph.nodes.forEach((node) => out.set(node.id, { label: node.label || node.id, method: node.method, source: null }))
    return out
  }, [graph.nodes, shown])

  const edges = useMemo<Edge[]>(() => {
    const out: Edge[] = []
    const colorOf = (ref: string) => peers.get(ref)?.source ? sourceColor(ref) : NEUTRAL
    for (const node of graph.nodes) {
      if (node.base) out.push({ key: `${node.base}>${node.id}:base`, from: node.base, to: node.id, slot: 'base', color: colorOf(node.base), dashed: true })
      node.inputs.forEach((input, at) => out.push({ key: `${input.ref}>${node.id}:${at}`, from: input.ref, to: node.id, slot: at, color: colorOf(input.ref), dashed: false }))
    }
    if (graph.nodes.some((node) => node.id === graph.output)) out.push({ key: `${graph.output}>${OUTPUT}:0`, from: graph.output, to: OUTPUT, slot: 0, color: NEUTRAL, dashed: false })
    return out.filter((edge) => positions.has(edge.from) && positions.has(edge.to))
  }, [graph, peers, positions])

  const issuesByNode = useMemo(() => {
    const out = new Map<string, GraphProblem[]>()
    problems.forEach((item) => { if (item.node) out.set(item.node, [...(out.get(item.node) ?? []), item]) })
    return out
  }, [problems])

  // the newest state, for the stable handlers
  const latest = useRef<Latest>(null as unknown as Latest)
  latest.current = { graph, sources: shown, selected, readOnly, onSelect, onChange, onAddOperation, positions, edges }

  // ---- geometry ----
  const placeOf = useCallback((id: string): Pt => live.current.get(id) ?? latest.current.positions.get(id) ?? { x: 0, y: 0 }, [])
  const nodeOf = (id: string) => latest.current.graph.nodes.find((node) => node.id === id)
  const outPort = useCallback((id: string): Pt => {
    const at = placeOf(id)
    return nodeOf(id) ? { x: at.x + CARD_W, y: at.y + HEAD / 2 } : { x: at.x + SRC_W, y: at.y + SRC_H / 2 }
  }, [placeOf])
  const inPort = useCallback((to: string, slot: Slot): Pt => {
    const at = placeOf(to)
    const node = nodeOf(to)
    return !node ? { x: at.x, y: at.y + OUT_H / 2 } : { x: at.x, y: at.y + HEAD + PAD + rowIndex(node, slot) * ROW + ROW / 2 }
  }, [placeOf])
  const curve = (a: Pt, b: Pt) => {
    const reach = Math.max(48, Math.abs(b.x - a.x) / 2)
    return `M ${a.x} ${a.y} C ${a.x + reach} ${a.y}, ${b.x - reach} ${b.y}, ${b.x} ${b.y}`
  }
  const edgePath = (edge: Edge) => curve(outPort(edge.from), inPort(edge.to, edge.slot))
  const refreshEdges = (id: string) => {
    for (const edge of latest.current.edges) {
      if (edge.from !== id && edge.to !== id) continue
      const d = edgePath(edge)
      edgeEls.current.get(edge.key)?.forEach((path) => path?.setAttribute('d', d))
    }
  }
  const sizeOf = (id: string): { w: number; h: number } => {
    const node = nodeOf(id)
    return node ? { w: CARD_W, h: heightOf(node) } : id === OUTPUT ? { w: OUT_W, h: OUT_H } : { w: SRC_W, h: SRC_H }
  }

  // drop live positions once the props carry them
  useEffect(() => {
    live.current.forEach((at, id) => {
      const stored = positions.get(id)
      if (stored && stored.x === at.x && stored.y === at.y) live.current.delete(id)
    })
  })

  // ---- viewport ----
  const paint = useCallback(() => {
    const { x, y, z } = vp.current
    if (world.current) world.current.style.transform = `translate(${x}px, ${y}px) scale(${z})`
    if (host.current) { host.current.style.backgroundSize = `${GRID * 3 * z}px ${GRID * 3 * z}px`; host.current.style.backgroundPosition = `${x}px ${y}px` }
  }, [])
  const commit = useCallback((soon = false) => {
    window.clearTimeout(timers.current.commit)
    const run = () => { setZoom(vp.current.z); onViewportRef.current?.({ ...vp.current }) }
    if (soon) timers.current.commit = window.setTimeout(run, 140)
    else run()
  }, [])
  const onViewportRef = useRef(onViewport)
  onViewportRef.current = onViewport
  const glide = useCallback((next: Viewport) => {
    vp.current = next
    const elements = [world.current, host.current]
    elements.forEach((element) => { if (element) element.style.transition = 'transform 220ms cubic-bezier(.2,.7,.2,1), background-position 220ms cubic-bezier(.2,.7,.2,1), background-size 220ms cubic-bezier(.2,.7,.2,1)' })
    paint()
    window.clearTimeout(timers.current.settle)
    timers.current.settle = window.setTimeout(() => elements.forEach((element) => { if (element) element.style.transition = '' }), 240)
    commit()
  }, [paint, commit])
  const zoomAt = (cx: number, cy: number, z: number, animate = false) => {
    const next = clampZoom(z)
    const { x, y, z: old } = vp.current
    const target = { x: cx - ((cx - x) / old) * next, y: cy - ((cy - y) / old) * next, z: next }
    if (animate) glide(target)
    else { vp.current = target; paint(); commit(true) }
  }
  const center = (): Pt => { const box = host.current!.getBoundingClientRect(); return { x: box.width / 2, y: box.height / 2 } }
  const bounds = () => {
    const ids = [...latest.current.positions.keys()]
    if (!ids.length) return null
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity
    for (const id of ids) {
      const at = placeOf(id)
      const size = sizeOf(id)
      x0 = Math.min(x0, at.x); y0 = Math.min(y0, at.y); x1 = Math.max(x1, at.x + size.w); y1 = Math.max(y1, at.y + size.h)
    }
    return { x0, y0, x1, y1 }
  }
  const fit = (animate = true) => {
    const box = host.current?.getBoundingClientRect()
    const area = bounds()
    if (!box || !area || box.width < 10) return
    const margin = 56
    const z = clampZoom(Math.min(1, (box.width - margin * 2) / (area.x1 - area.x0), (box.height - margin * 2) / (area.y1 - area.y0)))
    const next = { z, x: (box.width - (area.x1 - area.x0) * z) / 2 - area.x0 * z, y: (box.height - (area.y1 - area.y0) * z) / 2 - area.y0 * z }
    if (animate) glide(next)
    else { vp.current = next; paint(); commit() }
  }
  /** Whether the whole graph shows in the view as it stands (a remembered view can leave it off to one side). */
  const showsAll = () => {
    const box = host.current?.getBoundingClientRect()
    const area = bounds()
    if (!box || !area) return true
    const { x, y, z } = vp.current
    return area.x0 * z + x >= 0 && area.y0 * z + y >= 0 && area.x1 * z + x <= box.width && area.y1 * z + y <= box.height
  }
  const reveal = (id: string) => {
    const box = host.current?.getBoundingClientRect()
    if (!box || !latest.current.positions.has(id)) return
    const at = placeOf(id)
    const size = sizeOf(id)
    const { x, y, z } = vp.current
    const left = at.x * z + x, top = at.y * z + y, right = left + size.w * z, bottom = top + size.h * z
    if (left >= 24 && top >= 24 && right <= box.width - 24 && bottom <= box.height - 24) return
    glide({ z, x: box.width / 2 - (at.x + size.w / 2) * z, y: box.height / 2 - (at.y + size.h / 2) * z })
  }
  const toWorld = (clientX: number, clientY: number): Pt => {
    const box = host.current!.getBoundingClientRect()
    return { x: (clientX - box.left - vp.current.x) / vp.current.z, y: (clientY - box.top - vp.current.y) / vp.current.z }
  }

  const notify = (text: string) => {
    setNotice(text)
    window.clearTimeout(timers.current.notice)
    timers.current.notice = window.setTimeout(() => setNotice(null), 3600)
  }
  const blink = (id: string) => {
    setFlash(id)
    window.clearTimeout(timers.current.flash)
    timers.current.flash = window.setTimeout(() => setFlash(null), 800)
  }

  // ---- edits ----
  const storePlace = (id: string, at: Pt) => {
    const { graph: current, onChange: change } = latest.current
    if (current.nodes.some((node) => node.id === id)) change(setOperation(current, id, { position: at }) as Graph)
    else change({ ...current, positions: { ...(current.positions ?? {}), [id]: at } })
  }
  const connectTo = (from: string, to: string, requested: Slot | 'new') => {
    const { graph: current, onChange: change } = latest.current
    if (to === OUTPUT) {
      if (!current.nodes.some((node) => node.id === from)) { notify('A model on its own is not a merge. Connect it to an operation first.'); blink(OUTPUT); return }
      change(setOutput(current, from) as Graph)
      return
    }
    const node = current.nodes.find((item) => item.id === to)
    if (!node) return
    if (from === to || dependsOn(current, from, to)) { notify(`That would make ${node.label || node.id} depend on itself.`); blink(to); return }
    const spec = specOf(node)
    let slot: Slot
    if (requested === 'base') slot = 'base'
    else if (requested === 'new') slot = node.inputs.length
    else slot = Math.min(requested, node.inputs.length)
    if (slot !== 'base' && slot >= node.inputs.length && node.inputs.length >= (spec?.inputs.max ?? 8)) { notify(`${spec?.label ?? node.method} takes at most ${spec?.inputs.max} inputs.`); blink(to); return }
    try { change(connect(current, { from, to, slot }) as Graph) } catch (error) { notify(error instanceof Error ? error.message : 'That connection is not possible.'); blink(to) }
  }
  const cut = (edge: Edge) => {
    const { graph: current, onChange: change } = latest.current
    if (edge.to === OUTPUT) { notify('The output always has a result. Make another operation the output instead.'); return }
    change(disconnect(current, { node: edge.to, slot: edge.slot }) as Graph)
    setEdgeSel(null)
  }
  const removeNode = (id: string) => {
    const { graph: current, onChange: change, onSelect: choose } = latest.current
    if (!current.nodes.some((node) => node.id === id)) return
    change(removeOperation(current, id) as Graph)
    choose(null)
  }
  const duplicate = (id: string) => {
    const { graph: current, onChange: change, onSelect: choose } = latest.current
    const source = current.nodes.find((node) => node.id === id)
    if (!source) return
    const copyId = nextNodeId(current)
    const at = placeOf(id)
    const copy: MergeOpNode = {
      ...source, id: copyId, label: `${source.label || source.id} copy`, params: { ...source.params }, weights: structuredClone(source.weights),
      inputs: source.inputs.map((input) => ({ ...input, weights: input.weights ? structuredClone(input.weights) : null })), position: { x: at.x + 32, y: at.y + 32 },
    }
    change({ ...current, nodes: [...current.nodes, copy] })
    choose(copyId)
  }
  const autoArrange = () => {
    const { graph: current, sources: list, onChange: change } = latest.current
    const placed = arrange(current, list)
    const nodes = current.nodes.map((node) => ({ ...node, position: placed.get(node.id) ?? node.position }))
    const spots: Record<string, Pt> = {}
    list.forEach((source) => { const at = placed.get(source.id); if (at) spots[source.id] = at })
    const end = placed.get(OUTPUT)
    if (end) spots[OUTPUT] = end
    live.current.clear()
    change({ ...current, nodes, positions: spots })
    window.setTimeout(() => fit(true), 60)
  }
  const nextTo = (): Pt => {
    const { selected: pick } = latest.current
    if (pick && latest.current.positions.has(pick)) { const at = placeOf(pick); return { x: snap(at.x + CARD_W + GAP_X), y: snap(at.y) } }
    const middle = center()
    const point = toWorld(host.current!.getBoundingClientRect().left + middle.x, host.current!.getBoundingClientRect().top + middle.y)
    return { x: snap(point.x - CARD_W / 2), y: snap(point.y - 60) }
  }
  const add = (method: MergeMethodId, at: Pt) => { setPicker(false); onAddOperation(method, at) }

  useImperativeHandle(apiRef, () => ({
    fit: () => fit(true), arrange: autoArrange, zoomTo: (z: number) => { const c = center(); zoomAt(c.x, c.y, z, true) }, reveal,
  }))

  // ---- first paint and following the selection ----
  useLayoutEffect(() => {
    paint()
    if (fitted.current || !host.current || host.current.clientWidth < 10) return
    fitted.current = true
    if (!viewport || !showsAll()) fit(false)
  })
  const restored = useRef(viewport)
  restored.current = viewport
  useEffect(() => {
    const element = host.current
    if (!element || typeof ResizeObserver === 'undefined') return
    const watcher = new ResizeObserver(() => {
      if (fitted.current || element.clientWidth < 10) return
      fitted.current = true
      if (!restored.current || !showsAll()) fit(false)
    })
    watcher.observe(element)
    return () => watcher.disconnect()
  }, [])
  useEffect(() => { if (selected) reveal(selected) }, [selected])
  useEffect(() => () => Object.values(timers.current).forEach((id) => window.clearTimeout(id)), [])

  // wheel: zoom around the cursor (a sideways scroll pans); not passive, so the page does not scroll
  useEffect(() => {
    const element = host.current
    if (!element) return
    const onWheel = (event: WheelEvent) => {
      event.preventDefault()
      const scale = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 400 : 1
      if (!event.ctrlKey && Math.abs(event.deltaX) > Math.abs(event.deltaY)) {
        vp.current = { ...vp.current, x: vp.current.x - event.deltaX * scale }
        paint(); commit(true)
        return
      }
      const box = element.getBoundingClientRect()
      zoomAt(event.clientX - box.left, event.clientY - box.top, vp.current.z * Math.exp(-event.deltaY * scale * (event.ctrlKey ? 0.01 : 0.0016)))
    }
    element.addEventListener('wheel', onWheel, { passive: false })
    return () => element.removeEventListener('wheel', onWheel)
  }, [])

  // ---- pointer ----
  const setHot = (target: HTMLElement | null, state: 'true' | 'bad' = 'true') => {
    if (hot.current && hot.current !== target) hot.current.removeAttribute('data-hot')
    hot.current = target
    target?.setAttribute('data-hot', state)
  }
  const dropTarget = (clientX: number, clientY: number): { element: HTMLElement; node: string; slot: Slot | 'new' | null } | null => {
    for (const element of document.elementsFromPoint(clientX, clientY)) {
      if (!(element instanceof HTMLElement)) continue
      if (element.dataset.dropOutput !== undefined) return { element, node: OUTPUT, slot: null }
      if (element.dataset.dropNode) {
        const raw = element.dataset.slot
        return { element, node: element.dataset.dropNode, slot: raw === undefined ? 'new' : raw === 'base' || raw === 'new' ? raw : Number(raw) }
      }
    }
    return null
  }
  const beginPinch = () => {
    const [a, b] = [...pointers.current.values()]
    if (!a || !b) return
    drag.current = null
    temp.current?.setAttribute('d', '')
    setConnecting(false)
    setHot(null)
    pinch.current = { d0: Math.hypot(a.x - b.x, a.y - b.y) || 1, vp0: { ...vp.current }, mid0: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 } }
  }

  // events of the popover and menus reach this handler through React's tree: only what is inside the canvas counts
  const inside = (event: { target: EventTarget | null }) => event.target instanceof Node && Boolean(host.current?.contains(event.target))
  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!inside(event)) return
    if (event.button === 2) return
    if (event.button !== 0 && event.button !== 1) return
    pointers.current.set(String(event.pointerId), { x: event.clientX, y: event.clientY })
    if (pointers.current.size === 2) { beginPinch(); return }
    if (pointers.current.size > 2) return
    const target = event.target as HTMLElement
    if (target.closest('input, textarea, select, button, [data-interactive]')) return
    setMenu(null)
    host.current?.focus({ preventScroll: true })
    const start = { pointer: event.pointerId, sx: event.clientX, sy: event.clientY, moved: false }
    const port = target.closest<HTMLElement>('[data-port-out]')
    if (port && event.button === 0) {
      if (latest.current.readOnly) return
      const id = port.dataset.portOut!
      drag.current = { kind: 'connect', id, ox: 0, oy: 0, ...start }
      host.current?.setPointerCapture(event.pointerId)
      setConnecting(true)
      setEdgeSel(null)
      event.preventDefault()
      return
    }
    const item = event.button === 0 ? target.closest<HTMLElement>('[data-item]') : null
    if (item) {
      const id = item.dataset.item!
      setEdgeSel(null)
      if (item.dataset.kind === 'op') latest.current.onSelect(id)
      if (latest.current.readOnly) return
      const at = placeOf(id)
      drag.current = { kind: 'node', id, ox: at.x, oy: at.y, ...start }
      return
    }
    drag.current = { kind: 'pan', id: '', ox: vp.current.x, oy: vp.current.y, ...start }
    if (event.button === 1) event.preventDefault()
  }

  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!inside(event) && !host.current?.hasPointerCapture(event.pointerId)) return
    const known = pointers.current.get(String(event.pointerId))
    if (known) { known.x = event.clientX; known.y = event.clientY }
    if (pinch.current && pointers.current.size >= 2) {
      const [a, b] = [...pointers.current.values()]
      if (!a || !b) return
      const box = host.current!.getBoundingClientRect()
      const { d0, vp0, mid0 } = pinch.current
      const z = clampZoom(vp0.z * (Math.hypot(a.x - b.x, a.y - b.y) / d0))
      const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }
      const wx = (mid0.x - box.left - vp0.x) / vp0.z
      const wy = (mid0.y - box.top - vp0.y) / vp0.z
      vp.current = { z, x: mid.x - box.left - wx * z, y: mid.y - box.top - wy * z }
      paint(); commit(true)
      return
    }
    const d = drag.current
    if (!d || d.pointer !== event.pointerId) return
    const dx = event.clientX - d.sx
    const dy = event.clientY - d.sy
    if (!d.moved) {
      if (d.kind !== 'connect' && Math.hypot(dx, dy) < 3) return
      d.moved = true
      if (d.kind !== 'connect') host.current?.setPointerCapture(event.pointerId)
      if (d.kind === 'pan') host.current?.setAttribute('data-panning', 'true')
    }
    if (d.kind === 'pan') {
      vp.current = { ...vp.current, x: d.ox + dx, y: d.oy + dy }
      paint()
    } else if (d.kind === 'node') {
      const raw = { x: d.ox + dx / vp.current.z, y: d.oy + dy / vp.current.z }
      const at = event.altKey ? raw : { x: snap(raw.x), y: snap(raw.y) }
      live.current.set(d.id, at)
      const element = nodeEls.current.get(d.id)
      if (element) element.style.transform = `translate(${at.x}px, ${at.y}px)`
      refreshEdges(d.id)
    } else {
      const point = toWorld(event.clientX, event.clientY)
      const a = outPort(d.id)
      temp.current?.setAttribute('d', curve(a, point))
      const found = dropTarget(event.clientX, event.clientY)
      const current = latest.current.graph
      const bad = found && found.node !== OUTPUT && (found.node === d.id || dependsOn(current, d.id, found.node))
      const valid = found && (found.node !== OUTPUT || current.nodes.some((node) => node.id === d.id))
      setHot(found && found.slot !== null ? found.element : found && valid ? found.element : null, bad || (found && !valid) ? 'bad' : 'true')
    }
  }

  const finish = (event: ReactPointerEvent<HTMLDivElement>, cancelled: boolean) => {
    if (!inside(event) && !pointers.current.has(String(event.pointerId))) return
    pointers.current.delete(String(event.pointerId))
    if (pinch.current) { if (pointers.current.size < 2) { pinch.current = null; commit() } return }
    const d = drag.current
    if (!d || d.pointer !== event.pointerId) return
    drag.current = null
    host.current?.removeAttribute('data-panning')
    if (host.current?.hasPointerCapture(event.pointerId)) host.current.releasePointerCapture(event.pointerId)
    if (d.kind === 'pan') {
      if (!d.moved) { setEdgeSel(null); latest.current.onSelect(null) } else commit()
    } else if (d.kind === 'node') {
      const at = live.current.get(d.id)
      if (d.moved && at && !cancelled) storePlace(d.id, at)
      else if (d.moved) { live.current.delete(d.id); const element = nodeEls.current.get(d.id); if (element) element.style.transform = `translate(${d.ox}px, ${d.oy}px)`; refreshEdges(d.id) }
    } else {
      temp.current?.setAttribute('d', '')
      setHot(null)
      setConnecting(false)
      if (!cancelled && d.moved) {
        const found = dropTarget(event.clientX, event.clientY)
        if (found) connectTo(d.id, found.node, found.slot ?? 0)
      }
    }
  }

  // ---- keyboard ----
  const neighbour = (direction: 'left' | 'right' | 'up' | 'down') => {
    const { graph: current, selected: pick } = latest.current
    if (!current.nodes.length) return
    const from = current.nodes.find((node) => node.id === (pick ?? current.output)) ?? current.nodes[0]!
    if (!pick) { latest.current.onSelect(from.id); return }
    const a = placeOf(from.id)
    const ca = { x: a.x + CARD_W / 2, y: a.y + heightOf(from) / 2 }
    let best: { id: string; cost: number } | null = null
    for (const node of current.nodes) {
      if (node.id === from.id) continue
      const b = placeOf(node.id)
      const dx = b.x + CARD_W / 2 - ca.x
      const dy = b.y + heightOf(node) / 2 - ca.y
      const along = direction === 'right' ? dx : direction === 'left' ? -dx : direction === 'down' ? dy : -dy
      const across = direction === 'left' || direction === 'right' ? Math.abs(dy) : Math.abs(dx)
      if (along <= 4) continue
      const cost = along + across * 2
      if (!best || cost < best.cost) best = { id: node.id, cost }
    }
    if (best) { setEdgeSel(null); latest.current.onSelect(best.id) }
  }
  const openMenuAt = (clientX: number, clientY: number, target: HTMLElement | null) => {
    const edgeKey = target?.closest<HTMLElement>('[data-edge]')?.dataset.edge
    const edge = edgeKey ? latest.current.edges.find((item) => item.key === edgeKey) ?? null : null
    const item = target?.closest<HTMLElement>('[data-item]')
    const at = toWorld(clientX, clientY)
    if (edge) { setEdgeSel(edge); setMenu({ x: clientX, y: clientY, kind: 'edge', id: null, edge, at }); return }
    if (item?.dataset.kind === 'op') { latest.current.onSelect(item.dataset.item!); setMenu({ x: clientX, y: clientY, kind: 'node', id: item.dataset.item!, edge: null, at }); return }
    if (item) return
    setMenu({ x: clientX, y: clientY, kind: 'canvas', id: null, edge: null, at })
  }
  const onKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (!inside(event)) return
    const target = event.target as HTMLElement
    if (target.closest('input, textarea, select')) return
    const { selected: pick, readOnly: locked } = latest.current
    const key = event.key
    const mod = event.ctrlKey || event.metaKey
    if (key === 'Escape') {
      if (drag.current?.kind === 'connect') { drag.current = null; temp.current?.setAttribute('d', ''); setHot(null); setConnecting(false) }
      else if (edgeSel) setEdgeSel(null)
      else latest.current.onSelect(null)
      return
    }
    if ((key === 'Delete' || key === 'Backspace') && !locked) {
      event.preventDefault()
      if (edgeSel) cut(edgeSel)
      else if (pick) removeNode(pick)
      return
    }
    if (key === 'F2' && pick && !locked) { event.preventDefault(); setRenaming(pick); return }
    if (mod && key.toLowerCase() === 'd' && pick && !locked) { event.preventDefault(); duplicate(pick); return }
    if ((key === 'F10' && event.shiftKey) || key === 'ContextMenu') {
      event.preventDefault()
      const box = host.current!.getBoundingClientRect()
      const element = pick ? nodeEls.current.get(pick) : null
      const rect = element?.getBoundingClientRect()
      openMenuAt(rect ? rect.left + 24 : box.left + 40, rect ? rect.top + 24 : box.top + 40, element ?? null)
      return
    }
    if (mod) return
    if (key.startsWith('Arrow')) {
      event.preventDefault()
      const direction = key === 'ArrowLeft' ? 'left' : key === 'ArrowRight' ? 'right' : key === 'ArrowUp' ? 'up' : 'down'
      if (event.altKey && pick && !locked) {
        const at = placeOf(pick)
        const step = event.shiftKey ? GRID * 5 : GRID
        storePlace(pick, { x: at.x + (direction === 'left' ? -step : direction === 'right' ? step : 0), y: at.y + (direction === 'up' ? -step : direction === 'down' ? step : 0) })
      } else neighbour(direction)
      return
    }
    if (key.toLowerCase() === 'f' && !event.altKey) { event.preventDefault(); fit(true); return }
    if (key === '+' || key === '=') { event.preventDefault(); const c = center(); zoomAt(c.x, c.y, vp.current.z * 1.2, true); return }
    if (key === '-' || key === '_') { event.preventDefault(); const c = center(); zoomAt(c.x, c.y, vp.current.z / 1.2, true); return }
    if (key === '0') { event.preventDefault(); const c = center(); zoomAt(c.x, c.y, 1, true) }
  }

  // ---- callbacks the memoized cards share ----
  const register = useCallback((id: string, element: HTMLElement | null) => { if (element) nodeEls.current.set(id, element); else nodeEls.current.delete(id) }, [])
  const renameDone = useCallback((id: string, label: string | null) => {
    setRenaming(null)
    const { graph: current, onChange: change } = latest.current
    const node = current.nodes.find((item) => item.id === id)
    if (label && node && label !== node.label) change(setOperation(current, id, { label }) as Graph)
    host.current?.focus({ preventScroll: true })
  }, [])
  const startRename = useCallback((id: string) => setRenaming(id), [])
  const edgeRef = (edge: Edge, at: number) => (element: SVGPathElement | null) => {
    const list = edgeEls.current.get(edge.key) ?? []
    list[at] = element ?? undefined
    edgeEls.current.set(edge.key, list)
  }

  const related = new Set<string>()
  if (selected) edges.forEach((edge) => { if (edge.from === selected || edge.to === selected) related.add(edge.key) })
  const outNode = graph.nodes.find((node) => node.id === graph.output)

  const menuNode = menu?.id ? graph.nodes.find((node) => node.id === menu.id) ?? null : null
  const groups = MERGE_METHOD_GROUPS.map((group) => ({ ...group, methods: Object.values(MERGE_METHODS).filter((method) => method.group === group.id) }))

  return <div ref={host} data-merge="canvas" data-connecting={connecting} tabIndex={0} role="application" aria-label="Recipe graph"
    onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={(event) => finish(event, false)} onPointerCancel={(event) => finish(event, true)}
    onContextMenu={(event) => { if (!inside(event)) return; event.preventDefault(); openMenuAt(event.clientX, event.clientY, event.target as HTMLElement) }} onKeyDown={onKeyDown}
    style={{ backgroundImage: 'radial-gradient(circle, color-mix(in oklab, var(--foreground) 20%, transparent) 1px, transparent 1.3px)' }}
    className="group/canvas relative h-full min-h-64 touch-none overflow-hidden rounded-xl border border-border bg-muted/20 outline-none focus-visible:ring-2 focus-visible:ring-ring/50 data-[panning=true]:cursor-grabbing">

    <div ref={world} className="absolute left-0 top-0 origin-top-left will-change-transform">
      <svg width={1} height={1} className="pointer-events-none absolute left-0 top-0 overflow-visible" aria-hidden>
        {edges.map((edge) => {
          const d = edgePath(edge)
          const chosen = edgeSel?.key === edge.key
          const lit = chosen || related.has(edge.key)
          return <g key={edge.key} data-merge={`edge:${edge.from}>${edge.to}:${edge.slot}`}>
            <path ref={edgeRef(edge, 0)} d={d} fill="none" stroke={edge.color} strokeWidth={chosen ? 3.5 : lit ? 2.5 : 2} strokeLinecap="round" strokeDasharray={edge.dashed ? '5 5' : undefined}
              opacity={selected && !lit ? 0.35 : chosen ? 1 : 0.8} style={{ transition: 'stroke-width 150ms, opacity 150ms', filter: chosen ? `drop-shadow(0 0 4px ${edge.color})` : undefined }} />
            <path ref={edgeRef(edge, 1)} d={d} data-edge={edge.key} fill="none" stroke="transparent" strokeWidth={16} className="pointer-events-auto cursor-pointer"
              onPointerDown={(event) => { event.stopPropagation(); setMenu(null); host.current?.focus({ preventScroll: true }); setEdgeSel(edge) }} />
          </g>
        })}
        <path ref={temp} d="" fill="none" stroke="var(--primary)" strokeWidth={2.5} strokeDasharray="6 5" strokeLinecap="round" />
      </svg>

      {shown.map((source) => {
        const at = positions.get(source.id) ?? { x: 0, y: 0 }
        const used = edges.some((edge) => edge.from === source.id)
        return <div key={source.id} ref={(element) => register(source.id, element)} data-merge={`source:${source.id}`} data-item={source.id} data-kind="src"
          style={{ transform: `translate(${at.x}px, ${at.y}px)`, width: SRC_W, height: SRC_H, borderColor: `color-mix(in oklab, ${sourceColor(source.id)} 45%, var(--border))` }}
          className={cn('absolute left-0 top-0 flex select-none items-center gap-2 rounded-full border bg-card pl-2 pr-5 shadow-sm transition-opacity duration-150', used ? 'opacity-100' : 'opacity-60', readOnly ? 'cursor-default' : 'cursor-grab active:cursor-grabbing')}>
          <SourceBadge id={source.id} size="sm" />
          <span className="min-w-0 flex-1" title={used ? source.name : `${source.name} is not used by any operation yet`}>
            <span className="block truncate text-small font-medium">{source.name}</span>
            <span className="block truncate text-[10px] text-muted-foreground">{[source.precision, source.quantized ? 'dequantized' : null].filter(Boolean).join(' · ') || source.family || 'model'}</span>
          </span>
          <span data-port-out={source.id} aria-hidden className="group/port absolute grid size-5 cursor-crosshair place-items-center" style={{ right: -10, top: SRC_H / 2 - 10 }}>
            <span className="size-3 rounded-full border-2 border-card transition-transform duration-150 group-hover/port:scale-150" style={{ background: sourceColor(source.id) }} />
          </span>
        </div>
      })}

      {graph.nodes.map((node) => {
        const own = issuesByNode.get(node.id) ?? []
        return <OpCard key={node.id} node={node} pos={positions.get(node.id) ?? { x: 0, y: 0 }} selected={selected === node.id} isOutput={graph.output === node.id}
          level={own.some((item) => item.level === 'error') ? 'error' : own.length ? 'warning' : null} issues={own.map((item) => item.problem)} flash={flash === node.id}
          renaming={renaming === node.id} readOnly={readOnly} view={view} peers={peers} register={register} onRename={renameDone} onStartRename={startRename} />
      })}

      {(() => {
        const at = positions.get(OUTPUT) ?? { x: 0, y: 0 }
        return <div ref={(element) => register(OUTPUT, element)} data-merge="output" data-item={OUTPUT} data-kind="out" data-drop-output
          style={{ transform: `translate(${at.x}px, ${at.y}px)`, width: OUT_W, height: OUT_H }}
          className={cn('absolute left-0 top-0 flex select-none flex-col justify-center rounded-xl border-2 border-primary/50 bg-primary/5 px-3.5 shadow-sm transition-[box-shadow,border-color] duration-150 data-[hot=true]:border-primary data-[hot=true]:bg-primary/15 data-[hot=bad]:border-destructive', flash === OUTPUT && 'ring-2 ring-destructive', readOnly ? 'cursor-default' : 'cursor-grab active:cursor-grabbing')}>
          <span className="flex items-center gap-1.5 font-serif text-ui font-semibold"><Flag className="size-3.5 text-primary" />Output</span>
          <span className="truncate text-[10px] text-muted-foreground">{outputStatus ?? (outNode ? outNode.label || outNode.id : 'choose an operation')}</span>
          <Port y={OUT_H / 2} color="var(--primary)" />
        </div>
      })()}
    </div>

    {!graph.nodes.length
      ? <div className="pointer-events-none absolute inset-0 grid place-items-center">
        <div className="pointer-events-auto max-w-xs space-y-3 rounded-xl border border-dashed border-border bg-card/80 p-5 text-center backdrop-blur-sm">
          <p className="font-serif text-ui font-semibold">An empty recipe</p>
          <p className="text-small text-muted-foreground">Add an operation, then drag a model’s round port onto one of its inputs.</p>
          <Button size="sm" disabled={readOnly} onClick={() => setPicker(true)}><Plus className="size-3.5" />Add an operation</Button>
        </div>
      </div>
      : null}

    <div className="absolute left-3 top-3 flex items-center gap-2">
      <Popover.Root open={picker} onOpenChange={setPicker}>
        <Tip label="Add a merge step: it blends the models you wire into it" keys="O">
          <Popover.Trigger asChild><Button size="sm" disabled={readOnly} data-merge="add-operation" className="shadow-sm"><Plus className="size-3.5" />Merge step</Button></Popover.Trigger>
        </Tip>
        <Popover.Portal>
          <Popover.Content align="start" sideOffset={6} onCloseAutoFocus={(event) => { event.preventDefault(); host.current?.focus({ preventScroll: true }) }}
            className="z-50 w-[min(26rem,calc(100vw-2rem))] rounded-lg border border-border bg-popover p-2.5 text-popover-foreground shadow-xl">
            <MethodPicker value={null} autoFocus onSelect={(method) => add(method, nextTo())} />
          </Popover.Content>
        </Popover.Portal>
      </Popover.Root>
    </div>

    <div className="absolute bottom-3 left-3 flex items-center gap-0.5 rounded-lg border border-border bg-card/90 p-0.5 shadow-sm backdrop-blur-sm">
      <Tip label="Zoom out" keys="−"><Button variant="ghost" size="icon-sm" className="size-7" aria-label="Zoom out" onClick={() => { const c = center(); zoomAt(c.x, c.y, vp.current.z / 1.2, true) }}><Minus className="size-3.5" /></Button></Tip>
      <Tip label="Back to 100%" keys="0"><button type="button" onClick={() => { const c = center(); zoomAt(c.x, c.y, 1, true) }} className="w-11 rounded text-center text-[11px] tabular-nums text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50">{Math.round(zoom * 100)}%</button></Tip>
      <Tip label="Zoom in" keys="+"><Button variant="ghost" size="icon-sm" className="size-7" aria-label="Zoom in" onClick={() => { const c = center(); zoomAt(c.x, c.y, vp.current.z * 1.2, true) }}><Plus className="size-3.5" /></Button></Tip>
      <span aria-hidden className="mx-0.5 h-4 w-px bg-border" />
      <Tip label="Fit everything in view" keys="F"><Button variant="ghost" size="icon-sm" className="size-7" aria-label="Fit" onClick={() => fit(true)}><Maximize className="size-3.5" /></Button></Tip>
      <Tip label="Auto-arrange the graph"><Button variant="ghost" size="icon-sm" className="size-7" aria-label="Auto-arrange" disabled={readOnly} onClick={autoArrange}><LayoutGrid className="size-3.5" /></Button></Tip>
    </div>

    <p className="pointer-events-none absolute bottom-3 right-3 hidden text-[10px] text-muted-foreground/80 md:block">Drag a port to connect · scroll to zoom · right-click for more</p>

    <div role="status" aria-live="polite" className={cn('pointer-events-none absolute inset-x-0 top-3 flex justify-center transition-all duration-200', notice ? 'translate-y-0 opacity-100' : '-translate-y-2 opacity-0')}>
      {notice ? <span className="max-w-[min(28rem,90%)] rounded-full border border-destructive/40 bg-popover px-3.5 py-1.5 text-small text-destructive shadow-lg">{notice}</span> : null}
    </div>

    <Menu.Root open={menu !== null} onOpenChange={(open) => { if (!open) setMenu(null) }} modal={false}>
      <Menu.Trigger asChild><span aria-hidden className="pointer-events-none fixed size-px" style={{ left: menu?.x ?? 0, top: menu?.y ?? 0 }} /></Menu.Trigger>
      <Menu.Portal>
        <Menu.Content align="start" sideOffset={2} className={MENU_BOX} onCloseAutoFocus={(event) => { event.preventDefault(); host.current?.focus({ preventScroll: true }) }}>
          {menu?.kind === 'canvas'
            ? <>
              <Menu.Sub>
                <Menu.SubTrigger disabled={readOnly} className={cn(MENU_ITEM, 'data-[state=open]:bg-accent')}><Plus className="size-3.5 shrink-0" /><span className="flex-1">Add merge step</span><span className="text-muted-foreground">›</span></Menu.SubTrigger>
                <Menu.Portal>
                  <Menu.SubContent sideOffset={4} className={cn(MENU_BOX, 'max-h-[min(30rem,80vh)] w-64 overflow-y-auto')}>
                    {groups.map((group, at) => <div key={group.id}>
                      {at ? <Menu.Separator className="my-1 h-px bg-border" /> : null}
                      <Menu.Label className="px-2 pb-0.5 pt-1 text-[10px] font-medium uppercase tracking-wide text-muted-foreground">{group.label}</Menu.Label>
                      {group.methods.map((method) => <Menu.Item key={method.id} onSelect={() => onAddOperation(method.id, { x: snap(menu.at.x), y: snap(menu.at.y) })} className={MENU_ITEM}>
                        <span className="grid size-4 shrink-0 place-items-center text-muted-foreground"><OpGlyph method={method.id} /></span><span className="flex-1 truncate">{method.label}</span>
                      </Menu.Item>)}
                    </div>)}
                  </Menu.SubContent>
                </Menu.Portal>
              </Menu.Sub>
              <Menu.Separator className="my-1 h-px bg-border" />
              <Menu.Item className={MENU_ITEM} onSelect={() => fit(true)}><Maximize className="size-3.5 shrink-0" /><span className="flex-1">Fit everything</span><span className="text-[10px] text-muted-foreground">F</span></Menu.Item>
              <Menu.Item className={MENU_ITEM} disabled={readOnly} onSelect={autoArrange}><LayoutGrid className="size-3.5 shrink-0" /><span className="flex-1">Auto-arrange</span></Menu.Item>
            </>
            : null}
          {menu?.kind === 'node' && menuNode
            ? <>
              <Menu.Item className={MENU_ITEM} disabled={readOnly} onSelect={() => setRenaming(menuNode.id)}><Pencil className="size-3.5 shrink-0" /><span className="flex-1">Rename</span><span className="text-[10px] text-muted-foreground">F2</span></Menu.Item>
              <Menu.Item className={MENU_ITEM} disabled={readOnly} onSelect={() => duplicate(menuNode.id)}><Copy className="size-3.5 shrink-0" /><span className="flex-1">Duplicate</span><span className="text-[10px] text-muted-foreground">Ctrl+D</span></Menu.Item>
              <Menu.Item className={MENU_ITEM} disabled={readOnly || graph.output === menuNode.id} onSelect={() => onChange(setOutput(graph, menuNode.id) as Graph)}><Flag className="size-3.5 shrink-0" /><span className="flex-1">Set as output</span></Menu.Item>
              <Menu.Item className={MENU_ITEM} onSelect={() => { onSelect(menuNode.id); reveal(menuNode.id) }}><Crosshair className="size-3.5 shrink-0" /><span className="flex-1">Center on it</span></Menu.Item>
              <Menu.Separator className="my-1 h-px bg-border" />
              <Menu.Item className={cn(MENU_ITEM, 'text-destructive data-highlighted:bg-destructive/10')} disabled={readOnly} onSelect={() => removeNode(menuNode.id)}><Trash2 className="size-3.5 shrink-0" /><span className="flex-1">Delete</span><span className="text-[10px] text-muted-foreground">Del</span></Menu.Item>
            </>
            : null}
          {menu?.kind === 'edge' && menu.edge
            ? <>
              <Menu.Item className={MENU_ITEM} disabled={readOnly || menu.edge.to === OUTPUT} onSelect={() => cut(menu.edge!)}><Scissors className="size-3.5 shrink-0" /><span className="flex-1">Cut this connection</span><span className="text-[10px] text-muted-foreground">Del</span></Menu.Item>
              {menu.edge.to === OUTPUT
                ? <Menu.Item className={MENU_ITEM} disabled><Unlink className="size-3.5 shrink-0" /><span className="flex-1">Pick another output to change it</span></Menu.Item>
                : null}
            </>
            : null}
        </Menu.Content>
      </Menu.Portal>
    </Menu.Root>
  </div>
}
