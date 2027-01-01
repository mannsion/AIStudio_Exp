import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import { ArrowUpDown, ChartSpline, ChevronDown, ClipboardPaste, Copy, Maximize2, Redo2, RotateCcw, Sparkles, Undo2, Waves } from 'lucide-react'
import { Fragment, memo, useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type FocusEvent as ReactFocusEvent, type KeyboardEvent as ReactKeyboardEvent, type MouseEvent as ReactMouseEvent, type PointerEvent as ReactPointerEvent } from 'react'
import { Button } from '~/components/ui/button'
import { ToggleChip } from '~/components/ui/badge'
import { NumberBox } from '~/components/ui/number-input'
import { usePointerDrag } from '~/lib/hooks/use-pointer-drag'
import { cn } from '~/lib/utils'
import type { MergeWeights } from '../../contracts/merge'
import type { ArchitectureView } from '../../domain/merge/architectures'
import { applyPreset, curve, emptyWeights, scaleWeights } from '../../domain/merge/matrix'
import { formatAlpha, heatColor } from './theme'

/** The element id of a block that has no named elements (the plan's "all": one cell for the whole block). */
const WHOLE = 'all'
const STEP = 0.05
const HISTORY = 50
/** The A → B ramp: cool for "keep A", warm for "take B". Mid-tones, so both themes read them. */
const RAMP: CSSProperties = { ['--mx-a' as string]: 'oklch(0.56 0.11 245)', ['--mx-b' as string]: 'oklch(0.76 0.16 60)' }
const HATCH = 'bg-[repeating-linear-gradient(135deg,transparent_0_3px,var(--border)_3px_4px)] opacity-70'
const CURVES = ['linear', 'smooth', 'bell', 'step'] as const
/** The per-input multiplier maps run 0 to 2 around a neutral 1. */
const MULTIPLIER = { min: 0, max: 2 }
const DISPLAYS = [['alpha', 'α'], ['overlay', 'Overlay'], ['split', 'Split']] as const

/** What the matrix can lay over α: per block and element numbers from an analysis or a trace (`format` writes one, default 3 decimals). */
export type MatrixOverlay = { values: Record<string, Record<string, number>>; scale: 'magnitude' | 'diverging' | 'unit'; label: string; format?: (value: number) => string }
const overlayText = (overlay: MatrixOverlay, value: number) => (overlay.format ? overlay.format(value) : value.toFixed(3))
export type MatrixDisplay = 'alpha' | 'overlay' | 'split'

type Edit = [block: string, element: string, value: number]
type Row = { id: string; label: string; hint: string }
type Block = ArchitectureView['blocks'][number]
type Layout = {
  blocks: Block[]
  rows: Row[]
  /** The element ids that apply to each block (the whole-block cell when none do). */
  applies: Map<string, string[]>
  /** The block ids each element row has a cell in. */
  across: Map<string, string[]>
  blockById: Map<string, Block>
  rowById: Map<string, Row>
  /** Runs of neighbouring blocks in one band, for the headers. */
  groups: { band: string; label: string; start: number; count: number }[]
  shorts: Map<string, string>
}

function buildLayout(view: ArchitectureView): Layout {
  const rows: Row[] = view.elements.map((element) => ({ id: element.id, label: element.label, hint: element.hint }))
  const applies = new Map<string, string[]>()
  let whole = false
  for (const block of view.blocks) {
    let ids = view.elements.filter((element) => !element.kinds.length || element.kinds.includes(block.kind)).map((element) => element.id)
    if (!ids.length) { ids = [WHOLE]; whole = true }
    applies.set(block.id, ids)
  }
  if (whole) rows.push({ id: WHOLE, label: 'Whole block', hint: 'Blocks without named elements: one weight for everything in them' })
  const across = new Map<string, string[]>(rows.map((row) => [row.id, view.blocks.filter((block) => applies.get(block.id)!.includes(row.id)).map((block) => block.id)]))
  const bandLabel = new Map(view.bands.map((band) => [band.id, band.label]))
  const groups: Layout['groups'] = []
  view.blocks.forEach((block, index) => {
    const last = groups[groups.length - 1]
    if (last && last.band === block.band) last.count++
    else groups.push({ band: block.band, label: bandLabel.get(block.band) ?? block.band, start: index, count: 1 })
  })
  const shorts = new Map(view.blocks.map((block) => [block.id, /(\d+)$/.exec(block.id)?.[1] ?? block.label.slice(0, 3)]))
  return { blocks: view.blocks, rows, applies, across, blockById: new Map(view.blocks.map((block) => [block.id, block])), rowById: new Map(rows.map((row) => [row.id, row])), groups, shorts }
}

const valueOf = (weights: MergeWeights, block: string, element: string) => weights.matrix[block]?.[element] ?? weights.default

function put(weights: MergeWeights, edits: Edit[]): MergeWeights {
  const matrix = { ...weights.matrix }
  const copied = new Set<string>()
  for (const [block, element, value] of edits) {
    if (!copied.has(block)) { matrix[block] = { ...(matrix[block] ?? {}) }; copied.add(block) }
    matrix[block][element] = value
  }
  return { ...weights, matrix }
}

const cloneWeights = (weights: MergeWeights): MergeWeights => ({ default: weights.default, matrix: Object.fromEntries(Object.entries(weights.matrix).map(([block, cells]) => [block, { ...cells }])) })
const sameWeights = (a: MergeWeights, b: MergeWeights) => JSON.stringify(a) === JSON.stringify(b)
/** The edited weights with the custom rules of the weights they replace (the grid never changes them). */
function keepRules(next: MergeWeights, from: MergeWeights): MergeWeights {
  if (from.rules?.length) return { ...next, rules: from.rules }
  const { rules: _dropped, ...rest } = next
  return rest
}

/**
 * The weights of one component as a block × element grid: columns are blocks under their band headers, rows are elements, and
 * every cell is the α there, drawn on a ramp from "keep A" (cool) to "take B" (warm). Cells that do not exist are hatched.
 *
 * Painting: drag over cells to set them to the brush; Alt-click picks a cell's value as the brush; a click on a band, block
 * number or element name fills it. The bars above the columns show each column's average: drag across them to set whole columns
 * (high = more). The slider at each row sets that element everywhere. Keyboard: arrows move, + and − nudge (Shift for bigger
 * steps), Enter paints the brush, Ctrl+Z undoes. A drag keeps its draft in the DOM and reports once on release.
 *
 * An overlay lays an analysis or a trace over the grid (per block × element numbers): `display` shows α, the overlay, or both
 * (the overlay as a stripe along the bottom of each cell). In `multiplier` mode the grid edits a per-input curve: 0 to 2 around
 * a neutral 1. The grid edits `matrix` and `default` only: the custom `rules` ride along unchanged and win over the matrix.
 */
export function MatrixEditor({ view, weights, onChange, alphaLabel: givenLabel, alphaRange: givenRange, compact = false, overlay = null, display = 'alpha', onDisplayChange, mode = 'alpha', customRules = 0, onOpenRules, focusCell = null }: {
  view: ArchitectureView
  weights: MergeWeights
  onChange: (weights: MergeWeights) => void
  /** What α means for the method ("share of B", "strength λ"). */
  alphaLabel: string
  alphaRange: { min: number; max: number }
  compact?: boolean
  overlay?: MatrixOverlay | null
  display?: MatrixDisplay
  /** Shows the α / Overlay / Split switch when given and an overlay is set. */
  onDisplayChange?: (display: MatrixDisplay) => void
  /** `multiplier`: range 0 to 2, neutral at 1, labelled "× weight" (the per-input curve of a recipe). */
  mode?: 'alpha' | 'multiplier'
  /** How many custom rules (`weights.rules`) sit before the matrix. */
  customRules?: number
  onOpenRules?: () => void
  /** A cell to bring into view and focus (a new object each time, e.g. from the tensor inspector). */
  focusCell?: { block: string; element: string } | null
}) {
  const multiplier = mode === 'multiplier'
  const alphaLabel = multiplier ? '× weight' : givenLabel
  const { min, max } = multiplier ? MULTIPLIER : givenRange
  const shown = overlay ? display : 'alpha'
  const overlayMax = useMemo(() => {
    if (!overlay) return 1
    if (overlay.scale === 'unit') return 1
    let top = 0
    for (const cells of Object.values(overlay.values)) for (const value of Object.values(cells)) top = Math.max(top, Math.abs(value))
    return top > 0 ? top : 1
  }, [overlay])
  const ids = useId()
  const layout = useMemo(() => buildLayout(view), [view])
  const [brush, setBrush] = useState(() => Math.min(max, Math.max(min, 1)))
  const [tools, setTools] = useState(false)
  const [notice, setNotice] = useState<{ text: string; bad: boolean } | null>(null)
  const [depth, setDepth] = useState({ undo: 0, redo: 0 })
  const [curveBand, setCurveBand] = useState('')
  const [curveFrom, setCurveFrom] = useState(() => Math.min(max, Math.max(min, 0)))
  const [curveTo, setCurveTo] = useState(() => Math.min(max, Math.max(min, 1)))
  const [curveShape, setCurveShape] = useState<(typeof CURVES)[number]>('smooth')
  const [factor, setFactor] = useState(0.8)

  const clampValue = useCallback((value: number) => Math.min(max, Math.max(min, Math.round(value * 100) / 100)), [min, max])
  const clampWeights = useCallback((next: MergeWeights): MergeWeights => ({
    default: clampValue(next.default),
    matrix: Object.fromEntries(Object.entries(next.matrix).map(([block, cells]) => [block, Object.fromEntries(Object.entries(cells).map(([element, value]) => [element, clampValue(value)]))])),
  }), [clampValue])

  // the newest props, read by the stable handlers below
  const latest = useRef({ weights, onChange, layout, brush, min, max, clampValue, alphaLabel, multiplier, overlay, overlayMax, shown })
  latest.current = { weights, onChange, layout, brush, min, max, clampValue, alphaLabel, multiplier, overlay, overlayMax, shown }

  const root = useRef<HTMLDivElement>(null)
  const status = useRef<HTMLParagraphElement>(null)
  const registry = useMemo(() => ({
    cells: new Map<string, HTMLElement>(), bars: new Map<string, HTMLElement>(), rows: new Map<string, HTMLElement>(),
    sliders: new Map<string, HTMLInputElement>(), averages: new Map<string, HTMLElement>(), bands: new Map<string, HTMLElement>(),
  }), [])
  const draft = useRef<MergeWeights | null>(null)
  const undoStack = useRef<MergeWeights[]>([])
  const redoStack = useRef<MergeWeights[]>([])
  const hovered = useRef<string>('')

  // painting goes straight to the DOM: a drag changes no React state
  const painter = useMemo(() => {
    const color = (value: number) => {
      const { min: low, max: high } = latest.current
      if (latest.current.multiplier) {
        // a neutral 1 in the middle: cool below (damps the input), warm above (boosts it)
        const side = value < 1 ? 'a' : 'b'
        const share = Math.round(Math.min(1, Math.abs(value - 1)) * 100)
        return `color-mix(in oklab, var(--mx-${side}) ${share}%, var(--muted))`
      }
      const t = Math.min(1, Math.max(0, (value - low) / ((high - low) || 1)))
      return `color-mix(in oklab, var(--mx-a) ${Math.round((1 - t) * 100)}%, var(--mx-b))`
    }
    const overlayOf = (block: string, element: string): number | undefined => latest.current.overlay?.values[block]?.[element]
    const heat = (value: number) => {
      const found = latest.current.overlay
      return found ? heatColor(found.scale === 'unit' ? value : value / latest.current.overlayMax, found.scale) : 'transparent'
    }
    const describe = (block: string, element: string, value: number) => {
      const found = latest.current.layout
      const lay = overlayOf(block, element)
      const extra = lay !== undefined && latest.current.overlay ? ` · ${latest.current.overlay.label} ${overlayText(latest.current.overlay, lay)}` : ''
      return `${found.blockById.get(block)?.label ?? block} · ${found.rowById.get(element)?.label ?? element}: ${latest.current.multiplier ? '×' : ''}${value.toFixed(2)}${extra}`
    }
    const cell = (block: string, element: string, w: MergeWeights) => {
      const el = registry.cells.get(`${block}|${element}`)
      if (!el) return
      const value = valueOf(w, block, element)
      const lay = overlayOf(block, element)
      const fill = color(value)
      const { shown: showing } = latest.current
      if (showing === 'overlay') el.style.background = lay === undefined ? 'var(--muted)' : heat(lay)
      else if (showing === 'split' && lay !== undefined) el.style.background = `linear-gradient(to top, ${heat(lay)} 0 34%, ${fill} 34% 100%)`
      else el.style.background = fill
      const text = describe(block, element, value)
      el.setAttribute('aria-label', text)
      el.title = text
    }
    // each band header says the mean α (and overlay) of its blocks
    const bands = (w: MergeWeights) => {
      const found = latest.current.layout
      for (const group of found.groups) {
        const el = registry.bands.get(`${group.band}-${group.start}`)
        if (!el) continue
        let sum = 0, count = 0, lay = 0, layCount = 0
        for (const block of found.blocks.slice(group.start, group.start + group.count)) {
          for (const element of found.applies.get(block.id) ?? []) {
            sum += valueOf(w, block.id, element); count++
            const found2 = overlayOf(block.id, element)
            if (found2 !== undefined) { lay += found2; layCount++ }
          }
        }
        const laid = layCount && latest.current.overlay ? `, ${latest.current.overlay.label} ${overlayText(latest.current.overlay, lay / layCount)}` : ''
        el.title = `${group.label}: mean ${count ? (sum / count).toFixed(2) : '-'}${laid}. Click to fill with the brush`
      }
    }
    const column = (block: string, w: MergeWeights) => {
      const el = registry.bars.get(block)
      const elements = latest.current.layout.applies.get(block)
      if (!el || !elements) return
      const average = elements.reduce((sum, element) => sum + valueOf(w, block, element), 0) / elements.length
      const fill = el.firstElementChild as HTMLElement | null
      const { min: low, max: high } = latest.current
      if (fill) { fill.style.height = `${Math.round(Math.min(1, Math.max(0, (average - low) / ((high - low) || 1))) * 100)}%`; fill.style.background = color(average) }
      el.dataset.average = average.toFixed(2)
    }
    const row = (element: string, w: MergeWeights) => {
      const blocks = latest.current.layout.across.get(element) ?? []
      if (!blocks.length) return
      const average = blocks.reduce((sum, block) => sum + valueOf(w, block, element), 0) / blocks.length
      const slider = registry.sliders.get(element)
      if (slider && document.activeElement !== slider) slider.value = String(average)
      const text = registry.averages.get(element)
      if (text) text.textContent = average.toFixed(2)
    }
    const all = (w: MergeWeights) => {
      const found = latest.current.layout
      for (const block of found.blocks) {
        for (const element of found.applies.get(block.id)!) cell(block.id, element, w)
        column(block.id, w)
      }
      for (const element of found.rows) row(element.id, w)
      bands(w)
    }
    return { cell, column, row, all, describe }
  }, [registry])

  useLayoutEffect(() => { if (!draft.current) painter.all(weights) }, [weights, layout, min, max, painter, overlay, overlayMax, shown, multiplier])

  const say = useCallback((text: string | null) => {
    const el = status.current
    if (el) el.textContent = text ?? `Drag to paint ${latest.current.brush.toFixed(2)}. Alt-click picks a value. Click a band, number or name to fill it. ${latest.current.alphaLabel}.`
  }, [])
  useEffect(() => { say(null) }, [say, brush, alphaLabel])
  useEffect(() => {
    if (!notice) return
    const id = window.setTimeout(() => setNotice(null), 3500)
    return () => window.clearTimeout(id)
  }, [notice])

  useEffect(() => {
    if (!focusCell) return
    const el = registry.cells.get(`${focusCell.block}|${focusCell.element}`) ?? registry.cells.get(`${focusCell.block}|${WHOLE}`)
    if (!el) return
    el.focus()
    el.scrollIntoView({ block: 'nearest', inline: 'center' })
    el.animate?.([{ boxShadow: '0 0 0 4px var(--ring)' }, { boxShadow: '0 0 0 0 transparent' }], { duration: 900, easing: 'ease-out' })
  }, [focusCell, registry])

  const commit = useCallback((next: MergeWeights) => {
    const current = latest.current.weights
    const kept = keepRules(next, current)
    if (sameWeights(kept, current)) return
    undoStack.current = [...undoStack.current.slice(-(HISTORY - 1)), current]
    redoStack.current = []
    setDepth({ undo: undoStack.current.length, redo: 0 })
    latest.current.onChange(kept)
  }, [])
  const undo = useCallback(() => {
    const previous = undoStack.current.pop()
    if (!previous) return
    redoStack.current.push(latest.current.weights)
    setDepth({ undo: undoStack.current.length, redo: redoStack.current.length })
    latest.current.onChange(keepRules(previous, latest.current.weights))
  }, [])
  const redo = useCallback(() => {
    const next = redoStack.current.pop()
    if (!next) return
    undoStack.current.push(latest.current.weights)
    setDepth({ undo: undoStack.current.length, redo: redoStack.current.length })
    latest.current.onChange(keepRules(next, latest.current.weights))
  }, [])

  const cellsOfBlock = (block: string): Edit[] => (layout.applies.get(block) ?? []).map((element) => [block, element, 0])
  const fillEdits = (edits: Edit[], value: number): Edit[] => edits.map(([block, element]) => [block, element, value])
  const everyCell = (): Edit[] => layout.blocks.flatMap((block) => cellsOfBlock(block.id))
  const fill = (edits: Edit[]) => commit(put(weights, fillEdits(edits, brush)))

  // a drag of the pointer over cells or bars: geometry measured once at the press
  const geometry = useRef<{ cols: { block: string; left: number; right: number; top: number; height: number }[]; rows: { element: string; top: number; bottom: number }[] } | null>(null)
  const dragMode = useRef<'cell' | 'bar' | null>(null)
  const lastPoint = useRef<{ x: number; y: number } | null>(null)
  const lastKey = useRef('')
  const dirty = useRef(false)

  const ensureDraft = () => { if (!draft.current) draft.current = cloneWeights(latest.current.weights); return draft.current }
  const setDraftCell = (block: string, element: string, value: number) => {
    const d = ensureDraft()
    ;(d.matrix[block] ??= {})[element] = value
    dirty.current = true
    painter.cell(block, element, d)
    painter.column(block, d)
    painter.row(element, d)
  }
  const hitColumn = (x: number) => {
    const cols = geometry.current!.cols
    if (!cols.length) return null
    if (x <= cols[0].left) return cols[0]
    return cols.find((col) => x < col.right) ?? cols[cols.length - 1]
  }
  const hitRow = (y: number) => {
    const rows = geometry.current!.rows
    if (!rows.length) return null
    if (y <= rows[0].top) return rows[0]
    return rows.find((row) => y < row.bottom) ?? rows[rows.length - 1]
  }
  const paintAt = (x: number, y: number) => {
    const col = hitColumn(x)
    if (!col) return
    if (dragMode.current === 'bar') {
      const value = latest.current.clampValue(latest.current.max - ((y - col.top) / Math.max(1, col.height)) * (latest.current.max - latest.current.min))
      for (const element of latest.current.layout.applies.get(col.block) ?? []) setDraftCell(col.block, element, value)
      const key = col.block
      if (key !== lastKey.current) { lastKey.current = key; say(`${latest.current.layout.blockById.get(col.block)?.label ?? col.block} · whole column: ${value.toFixed(2)}`) }
      return
    }
    const row = hitRow(y)
    if (!row || !latest.current.layout.applies.get(col.block)?.includes(row.element)) return
    const key = `${col.block}|${row.element}`
    if (key === lastKey.current) return
    lastKey.current = key
    setDraftCell(col.block, row.element, latest.current.brush)
    say(painter.describe(col.block, row.element, latest.current.brush))
  }

  const drag = usePointerDrag({
    onStart: (event: ReactPointerEvent<HTMLElement>) => {
      const target = event.target as HTMLElement
      const cellEl = target.closest<HTMLElement>('[data-cell]')
      const barEl = target.closest<HTMLElement>('[data-bar]')
      if (!cellEl && !barEl) return false
      if (cellEl && event.altKey) {
        const picked = valueOf(latest.current.weights, cellEl.dataset.b!, cellEl.dataset.e!)
        setBrush(picked)
        return false
      }
      const found = latest.current.layout
      geometry.current = {
        cols: found.blocks.flatMap((block) => {
          const rect = registry.bars.get(block.id)?.getBoundingClientRect()
          return rect ? [{ block: block.id, left: rect.left, right: rect.right, top: rect.top, height: rect.height }] : []
        }),
        rows: found.rows.flatMap((row) => {
          const rect = registry.rows.get(row.id)?.getBoundingClientRect()
          return rect ? [{ element: row.id, top: rect.top, bottom: rect.bottom }] : []
        }),
      }
      dragMode.current = barEl ? 'bar' : 'cell'
      lastKey.current = ''
      lastPoint.current = { x: event.clientX, y: event.clientY }
      dirty.current = false
      draft.current = cloneWeights(latest.current.weights)
      paintAt(event.clientX, event.clientY)
    },
    onMove: ({ x, y }) => {
      const from = lastPoint.current
      lastPoint.current = { x, y }
      if (!from || dragMode.current === 'bar') { paintAt(x, y); return }
      // walk the line so a fast stroke leaves no gaps
      const steps = Math.max(1, Math.ceil(Math.hypot(x - from.x, y - from.y) / 5))
      for (let i = 1; i <= steps; i++) paintAt(from.x + ((x - from.x) * i) / steps, from.y + ((y - from.y) * i) / steps)
    },
    onEnd: (_delta, { cancelled }) => {
      const result = draft.current
      draft.current = null
      dragMode.current = null
      geometry.current = null
      if (result && dirty.current && !cancelled) commit(result)
      else painter.all(latest.current.weights)
      dirty.current = false
      say(null)
    },
  })

  // row sliders: the same draft, committed when the thumb is released
  const rowApi = useRef({ live: (_element: string, _value: number) => {}, end: () => {} })
  rowApi.current.live = (element, value) => {
    for (const block of latest.current.layout.across.get(element) ?? []) setDraftCell(block, element, latest.current.clampValue(value))
    const text = registry.averages.get(element)
    if (text) text.textContent = latest.current.clampValue(value).toFixed(2)
  }
  rowApi.current.end = () => {
    const result = draft.current
    draft.current = null
    if (result && dirty.current) commit(result)
    dirty.current = false
  }

  const onClick = (event: ReactMouseEvent<HTMLDivElement>) => {
    const target = event.target as HTMLElement
    const band = target.closest<HTMLElement>('[data-band]')
    const column = target.closest<HTMLElement>('[data-col]')
    const row = target.closest<HTMLElement>('[data-row]')
    if (band) fill(layout.blocks.filter((block) => block.band === band.dataset.band).flatMap((block) => cellsOfBlock(block.id)))
    else if (column) fill(cellsOfBlock(column.dataset.col!))
    else if (row) fill((layout.across.get(row.dataset.row!) ?? []).map((block) => [block, row.dataset.row!, 0]))
  }

  const onKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'z') {
      event.preventDefault()
      if (event.shiftKey) redo(); else undo()
      return
    }
    const cellEl = (event.target as HTMLElement).closest<HTMLElement>('[data-cell]')
    if (!cellEl) return
    const block = cellEl.dataset.b!, element = cellEl.dataset.e!
    const move = (columns: number, rowsBy: number) => {
      let c = layout.blocks.findIndex((item) => item.id === block)
      let r = layout.rows.findIndex((item) => item.id === element)
      for (;;) {
        c += columns; r += rowsBy
        if (c < 0 || r < 0 || c >= layout.blocks.length || r >= layout.rows.length) return
        const next = registry.cells.get(`${layout.blocks[c].id}|${layout.rows[r].id}`)
        if (next) { event.preventDefault(); next.focus(); return }
      }
    }
    const current = valueOf(weights, block, element)
    const step = event.shiftKey ? STEP * 5 : STEP
    switch (event.key) {
      case 'ArrowLeft': return move(-1, 0)
      case 'ArrowRight': return move(1, 0)
      case 'ArrowUp': return move(0, -1)
      case 'ArrowDown': return move(0, 1)
      case 'Home': case 'End': {
        const row = layout.across.get(element) ?? []
        const target = registry.cells.get(`${event.key === 'Home' ? row[0] : row[row.length - 1]}|${element}`)
        if (target) { event.preventDefault(); target.focus() }
        return
      }
      case '+': case '=': event.preventDefault(); commit(put(weights, [[block, element, clampValue(current + step)]])); return
      case '-': case '_': event.preventDefault(); commit(put(weights, [[block, element, clampValue(current - step)]])); return
      case 'Enter': case ' ': event.preventDefault(); commit(put(weights, [[block, element, brush]])); return
    }
  }

  const onFocus = (event: ReactFocusEvent<HTMLDivElement>) => {
    const target = event.target as HTMLElement
    if (!target.dataset.cell) return
    for (const el of registry.cells.values()) el.tabIndex = el === target ? 0 : -1
  }

  const onHover = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (draft.current) return
    const target = event.target as HTMLElement
    const cellEl = target.closest<HTMLElement>('[data-cell]')
    const barEl = target.closest<HTMLElement>('[data-bar]')
    const key = cellEl ? `${cellEl.dataset.b}|${cellEl.dataset.e}` : barEl ? `bar|${barEl.dataset.b}` : ''
    if (key === hovered.current) return
    hovered.current = key
    if (cellEl) say(painter.describe(cellEl.dataset.b!, cellEl.dataset.e!, valueOf(latest.current.weights, cellEl.dataset.b!, cellEl.dataset.e!)))
    else if (barEl) say(`${layout.blockById.get(barEl.dataset.b!)?.label ?? ''} · column average ${barEl.dataset.average ?? ''}. Drag to set the whole column.`)
    else say(null)
  }

  const invert = () => commit(put(weights, everyCell().map(([block, element]) => [block, element, clampValue(min + max - valueOf(weights, block, element))])))
  const smooth = () => {
    const edits: Edit[] = []
    for (const row of layout.rows) {
      const sequence = layout.across.get(row.id) ?? []
      const values = sequence.map((block) => valueOf(weights, block, row.id))
      sequence.forEach((block, i) => edits.push([block, row.id, clampValue(0.25 * (values[i - 1] ?? values[i]) + 0.5 * values[i] + 0.25 * (values[i + 1] ?? values[i]))]))
    }
    commit(put(weights, edits))
  }
  const reset = () => commit(emptyWeights(view, weights.default))
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(JSON.stringify({ default: weights.default, matrix: weights.matrix }))
      setNotice({ text: 'Copied the weights.', bad: false })
    } catch { setNotice({ text: 'The browser did not allow copying.', bad: true }) }
  }
  const paste = async () => {
    try {
      const parsed = JSON.parse(await navigator.clipboard.readText()) as { default?: unknown; matrix?: Record<string, Record<string, unknown>> }
      const edits: Edit[] = []
      for (const block of layout.blocks) {
        for (const element of layout.applies.get(block.id)!) {
          const value = parsed.matrix?.[block.id]?.[element]
          if (typeof value === 'number' && Number.isFinite(value)) edits.push([block.id, element, clampValue(value)])
        }
      }
      const base = typeof parsed.default === 'number' && Number.isFinite(parsed.default) ? { ...weights, default: clampValue(parsed.default) } : weights
      if (!edits.length && base === weights) { setNotice({ text: 'The clipboard holds no merge weights for these blocks.', bad: true }); return }
      commit(put(base, edits))
      setNotice({ text: `Pasted ${edits.length} cells.`, bad: false })
    } catch { setNotice({ text: 'The clipboard holds no merge weights.', bad: true }) }
  }

  const presetMenu = view.presets.length ? <DropdownMenu.Root>
    <DropdownMenu.Trigger asChild>
      <Button type="button" variant="outline" size="xs" title="Fill the grid with a ready-made shape (early blocks, late blocks, a ramp…)"><Sparkles className="size-3" />Shapes<ChevronDown className="size-3" /></Button>
    </DropdownMenu.Trigger>
    <DropdownMenu.Portal>
      <DropdownMenu.Content align="start" className="z-50 max-h-80 w-72 overflow-y-auto rounded-md border border-border bg-popover p-1 text-popover-foreground shadow-lg">
        {view.presets.map((preset) => <DropdownMenu.Item key={preset.id} onSelect={() => commit(clampWeights(applyPreset(view, weights, preset.id, brush)))}
          className="flex cursor-default flex-col rounded px-2 py-1.5 outline-none select-none data-highlighted:bg-accent">
          <span className="text-ui font-medium">{preset.label}</span>
          {preset.hint ? <span className="text-[11px] leading-snug text-muted-foreground">{preset.hint}</span> : null}
        </DropdownMenu.Item>)}
      </DropdownMenu.Content>
    </DropdownMenu.Portal>
  </DropdownMenu.Root> : null

  const overlayControl = overlay && onDisplayChange && !compact ? <span role="radiogroup" aria-label="Show" className="flex items-center gap-1">
    {DISPLAYS.map(([id, text]) => <ToggleChip key={id} active={shown === id} onClick={() => onDisplayChange(id)}
      title={id === 'alpha' ? 'Show the weights' : id === 'overlay' ? `Show ${overlay.label}` : `Weights with ${overlay.label} as a stripe`}>{id === 'alpha' ? text : id === 'overlay' ? overlay.label : `${text}`}</ToggleChip>)}
  </span> : null

  const rulesBadge = customRules > 0 ? <button type="button" onClick={onOpenRules} disabled={!onOpenRules} data-merge="rules"
    title="Custom rules are matched before this matrix, so they win for the keys they match. Click to open the Rules tab."
    className="inline-flex items-center gap-1 rounded-full border border-amber-500/50 bg-amber-500/10 px-2 py-0.5 text-[10px] text-amber-700 outline-none hover:bg-amber-500/20 focus-visible:ring-2 focus-visible:ring-ring/50 disabled:cursor-default dark:text-amber-300">
    {customRules} custom {customRules === 1 ? 'rule comes' : 'rules come'} first
  </button> : null

  const brushControl = <div className="flex items-center gap-1.5">
    <label htmlFor={`${ids}-brush`} className="text-small font-medium">Brush</label>
    <input id={`${ids}-brush`} type="range" min={min} max={max} step={0.01} value={brush} onChange={(event) => setBrush(Number(event.target.value))} className="h-1 w-24 accent-primary" aria-label="Brush value" />
    <NumberBox value={brush} min={min} max={max} step={0.05} ariaLabel="Brush value" onCommit={(value) => setBrush(clampValue(value))} className="w-14" />
  </div>

  return <div ref={root} style={RAMP} data-merge="matrix" className="flex min-w-0 flex-col gap-2" onKeyDown={onKeyDown} onFocus={onFocus} onClick={onClick}>
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
      {brushControl}
      {overlayControl}
      {rulesBadge}
      {presetMenu}
      {compact ? <Button type="button" variant="outline" size="xs" onClick={reset} title="Set every cell to the default"><RotateCcw className="size-3" />Reset</Button> : <>
        <div className="flex items-center gap-0.5">
          <Button type="button" variant="ghost" size="xs" disabled={!depth.undo} onClick={undo} aria-label="Undo" title="Undo (Ctrl+Z)"><Undo2 className="size-3.5" /></Button>
          <Button type="button" variant="ghost" size="xs" disabled={!depth.redo} onClick={redo} aria-label="Redo" title="Redo (Ctrl+Shift+Z)"><Redo2 className="size-3.5" /></Button>
        </div>
        <Button type="button" variant="outline" size="xs" onClick={invert} title="Flip every cell around the middle of the range"><ArrowUpDown className="size-3" />Invert</Button>
        <Button type="button" variant="outline" size="xs" onClick={smooth} title="Blend each cell with its neighbours along its row"><Waves className="size-3" />Smooth</Button>
        <Button type="button" variant={tools ? 'secondary' : 'outline'} size="xs" aria-expanded={tools} onClick={() => setTools(!tools)}><ChartSpline className="size-3" />Curve and scale</Button>
        <Button type="button" variant="outline" size="xs" onClick={reset} title="Set every cell to the default"><RotateCcw className="size-3" />Reset</Button>
        <div className="flex items-center gap-0.5">
          <Button type="button" variant="ghost" size="xs" onClick={copy} title="Copy the weights as text"><Copy className="size-3" />Copy</Button>
          <Button type="button" variant="ghost" size="xs" onClick={paste} title="Paste weights copied from here"><ClipboardPaste className="size-3" />Paste</Button>
        </div>
      </>}
      <div className="ml-auto flex items-center gap-1.5">
        <label htmlFor={`${ids}-default`} className="text-small font-medium" title={multiplier ? 'The multiplier of keys that belong to no block (and any cell left blank)' : 'The α of keys that belong to no block (and any cell left blank)'}>{multiplier ? 'Default ×' : 'Default α'}</label>
        <DefaultSlider id={`${ids}-default`} value={weights.default} min={min} max={max} onCommit={(value) => commit({ ...weights, default: clampValue(value) })} />
        <NumberBox value={weights.default} min={min} max={max} step={0.05} ariaLabel="Default α" onCommit={(value) => commit({ ...weights, default: clampValue(value) })} className="w-14" />
      </div>
    </div>

    {tools && !compact ? <div className="flex flex-wrap items-end gap-x-6 gap-y-2 rounded-md border border-border bg-muted/30 px-3 py-2">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-small font-medium">Curve</span>
        <select aria-label="Curve over" value={curveBand} onChange={(event) => setCurveBand(event.target.value)} className="h-6 rounded border border-input bg-background px-1.5 text-small">
          <option value="">All blocks</option>
          {view.bands.map((band) => <option key={band.id} value={band.id}>{band.label}</option>)}
        </select>
        <NumberBox value={curveFrom} min={min} max={max} step={0.05} ariaLabel="Curve start" onCommit={(value) => setCurveFrom(value)} className="w-14" />
        <span className="text-small text-muted-foreground">to</span>
        <NumberBox value={curveTo} min={min} max={max} step={0.05} ariaLabel="Curve end" onCommit={(value) => setCurveTo(value)} className="w-14" />
        <span role="radiogroup" aria-label="Curve shape" className="flex gap-1">
          {CURVES.map((shape) => <ToggleChip key={shape} active={curveShape === shape} onClick={() => setCurveShape(shape)}>{shape}</ToggleChip>)}
        </span>
        <Button type="button" size="xs" onClick={() => commit(clampWeights(curve(view, weights, { ...(curveBand ? { band: curveBand } : {}), from: curveFrom, to: curveTo, shape: curveShape })))}>Apply curve</Button>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-small font-medium">Scale every α</span>
        <NumberBox value={factor} min={0} max={10} step={0.05} ariaLabel="Scale factor" onCommit={setFactor} className="w-14" unit="×" />
        <Button type="button" size="xs" onClick={() => commit(clampWeights(scaleWeights(weights, factor)))}><Maximize2 className="size-3" />Scale</Button>
      </div>
    </div> : null}

    <div className="overflow-x-auto rounded-md border border-border bg-card p-2" onPointerDown={drag.onPointerDown} onPointerMove={onHover}
      onPointerLeave={() => { hovered.current = ''; if (!draft.current) say(null) }}>
      <MatrixGrid layout={layout} compact={compact} min={min} max={max} registry={registry} rowApi={rowApi} />
    </div>

    <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
      <p ref={status} role="status" className="h-4 min-w-0 flex-1 truncate text-[11px] text-muted-foreground" />
      {notice ? <span role="status" className={cn('text-[11px]', notice.bad ? 'text-destructive' : 'text-emerald-600 dark:text-emerald-400')}>{notice.text}</span> : null}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[10px] text-muted-foreground" aria-hidden>
        {shown !== 'overlay' ? <div className="flex items-center gap-1.5">
          <span className="tabular-nums">{min}</span>
          <span className="h-2 w-28 rounded-full" style={{ background: multiplier ? 'linear-gradient(90deg, var(--mx-a), var(--muted) 50%, var(--mx-b))' : 'linear-gradient(90deg, var(--mx-a), var(--mx-b))' }} />
          <span className="tabular-nums">{max}</span>
          <span>{alphaLabel}</span>
        </div> : null}
        {overlay && shown !== 'alpha' ? <div className="flex items-center gap-1.5">
          <span className="tabular-nums">{overlay.scale === 'diverging' ? overlay.format ? overlay.format(-overlayMax) : formatAlpha(-overlayMax) : overlay.format ? overlay.format(0) : 0}</span>
          <span className="h-2 w-28 rounded-full border border-border/50" style={{ background: `linear-gradient(90deg, ${overlay.scale === 'diverging' ? `${heatColor(-1, overlay.scale)}, ${heatColor(0, overlay.scale)}, ${heatColor(1, overlay.scale)}` : `${heatColor(0, overlay.scale)}, ${heatColor(1, overlay.scale)}`})` }} />
          <span className="tabular-nums">{overlay.format ? overlay.format(overlay.scale === 'unit' ? 1 : overlayMax) : formatAlpha(overlayMax)}</span>
          <span>{overlay.label}{shown === 'split' ? ' (stripe)' : ''}</span>
        </div> : null}
      </div>
    </div>
  </div>
}

/** A slider that shows its own position while it moves and reports once, on release. */
function DefaultSlider({ id, value, min, max, onCommit }: { id: string; value: number; min: number; max: number; onCommit: (value: number) => void }) {
  const [live, setLive] = useState<number | null>(null)
  const pending = useRef<number | null>(null)
  const end = () => {
    const result = pending.current
    pending.current = null
    setLive(null)
    if (result !== null) onCommit(result)
  }
  return <input id={id} type="range" min={min} max={max} step={0.01} value={live ?? value} className="h-1 w-24 accent-primary"
    onChange={(event) => { const next = Number(event.target.value); pending.current = next; setLive(next) }}
    onPointerUp={end} onKeyUp={end} onBlur={end} />
}

type Registry = { cells: Map<string, HTMLElement>; bars: Map<string, HTMLElement>; rows: Map<string, HTMLElement>; sliders: Map<string, HTMLInputElement>; averages: Map<string, HTMLElement>; bands: Map<string, HTMLElement> }

/** The grid itself: rendered once per architecture and size; its colors are painted into the DOM. */
const MatrixGrid = memo(function MatrixGrid({ layout, compact, min, max, registry, rowApi }: {
  layout: Layout; compact: boolean; min: number; max: number; registry: Registry
  rowApi: { current: { live: (element: string, value: number) => void; end: () => void } }
}) {
  const rowHeight = compact ? 16 : 24
  const label = compact ? 104 : 190
  const columnMin = compact ? 10 : 15
  const first = layout.blocks.length ? `${layout.blocks[0].id}|${layout.applies.get(layout.blocks[0].id)![0]}` : ''
  return <div role="grid" aria-label="Merge weights by block and element" className="grid gap-px select-none"
    style={{ gridTemplateColumns: `${label}px repeat(${layout.blocks.length}, minmax(${columnMin}px, 1fr))`, minWidth: label + layout.blocks.length * (columnMin + 1) }}>
    <div className="sticky left-0 z-10 bg-card" />
    {layout.groups.map((group) => <button key={`${group.band}-${group.start}`} type="button" data-band={group.band} data-merge={`band:${group.band}`} style={{ gridColumn: `span ${group.count}` }}
      ref={(el) => { const key = `${group.band}-${group.start}`; if (el) registry.bands.set(key, el); else registry.bands.delete(key) }}
      title={`${group.label}: click to fill with the brush`}
      className="truncate rounded-sm bg-muted/70 px-1 text-center text-[10px] font-medium text-muted-foreground outline-none hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring">
      {group.label}
    </button>)}

    <div className="sticky left-0 z-10 flex items-end bg-card pb-0.5 text-[10px] text-muted-foreground">Column average</div>
    {layout.blocks.map((block) => <div key={block.id} data-bar data-b={block.id} ref={(el) => { if (el) registry.bars.set(block.id, el); else registry.bars.delete(block.id) }}
      aria-hidden className={cn('relative cursor-ns-resize touch-none overflow-hidden rounded-sm bg-muted/50', compact ? 'h-7' : 'h-12')}>
      <div className="absolute inset-x-0 bottom-0" />
    </div>)}

    <div className="sticky left-0 z-10 bg-card" />
    {layout.blocks.map((block) => <button key={block.id} type="button" data-col={block.id} data-merge={`matrix:${block.id}`} title={`${block.label}: click to fill with the brush`} tabIndex={-1}
      className="overflow-hidden rounded-sm text-center text-[9px] leading-4 text-muted-foreground tabular-nums outline-none hover:bg-accent hover:text-foreground">
      {layout.shorts.get(block.id)}
    </button>)}

    {layout.rows.map((row) => <Fragment key={row.id}>
      <div ref={(el) => { if (el) registry.rows.set(row.id, el); else registry.rows.delete(row.id) }} className="sticky left-0 z-10 flex min-w-0 items-center gap-1.5 bg-card pr-1.5" style={{ height: rowHeight }}>
        <button type="button" data-row={row.id} title={`${row.hint} (click to fill with the brush)`} tabIndex={-1}
          className="min-w-0 flex-1 truncate text-left text-[11px] text-foreground outline-none hover:text-primary">{row.label}</button>
        {compact ? null : <input type="range" min={min} max={max} step={0.01} defaultValue={min} ref={(el) => { if (el) registry.sliders.set(row.id, el); else registry.sliders.delete(row.id) }}
          aria-label={`${row.label} everywhere`} title="Set this element in every block"
          onChange={(event) => rowApi.current.live(row.id, Number(event.target.value))}
          onPointerUp={() => rowApi.current.end()} onKeyUp={() => rowApi.current.end()} onBlur={() => rowApi.current.end()}
          className="h-1 w-14 shrink-0 accent-primary" />}
        <span ref={(el) => { if (el) registry.averages.set(row.id, el); else registry.averages.delete(row.id) }} className="w-8 shrink-0 text-right text-[10px] text-muted-foreground tabular-nums" />
      </div>
      {layout.blocks.map((block) => {
        if (!layout.applies.get(block.id)!.includes(row.id)) return <div key={block.id} aria-hidden className={cn('rounded-[2px]', HATCH)} style={{ height: rowHeight }} />
        const key = `${block.id}|${row.id}`
        return <div key={block.id} role="gridcell" data-cell data-merge={`matrix:${block.id}:${row.id}`} data-b={block.id} data-e={row.id} tabIndex={key === first ? 0 : -1}
          ref={(el) => { if (el) registry.cells.set(key, el); else registry.cells.delete(key) }}
          className="cursor-crosshair touch-none rounded-[2px] outline-none focus-visible:z-10 focus-visible:ring-2 focus-visible:ring-foreground" style={{ height: rowHeight }} />
      })}
    </Fragment>)}
  </div>
})
