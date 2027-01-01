import { useVirtualizer } from '@tanstack/react-virtual'
import { Box, Shirt, User } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { cn } from '~/lib/utils'
import type { Entity, ScriptsItem, ScriptsSession } from '../../contracts/types'
import type { DerivedShot } from '../../domain/derive'
import { ItemThumb } from '../kit/item-thumb'
import { CellEditor, type EditTarget } from './cell-editor'
import { cellView, COLUMN_WIDTH, StateCell, type Zoom } from './state-cell'

const LABEL_WIDTH = 168
const SCENE_HEIGHT = 24
const SHOT_HEIGHT = 40
const ROW_HEIGHT = 76
const OVERSCAN = 3

/** The drawing that stands for an entity: its face, else its front, else any. */
function avatarItem(entity: Entity, items: ReadonlyMap<string, ScriptsItem>): ScriptsItem | null {
  const drawings = entity.appearances.flatMap((appearance) => appearance.drawings).filter((drawing) => drawing.item)
  const drawing = drawings.find((candidate) => candidate.view === 'face') ?? drawings.find((candidate) => candidate.view === 'front') ?? drawings[0]
  return drawing?.item ? items.get(drawing.item) ?? null : null
}

type Column = { shot: string; derived: DerivedShot }
type Group = { scene: string; title: string; start: number; count: number }

/**
 * The grid: a row per character and object, a column per shot under its scene. Columns are windowed sideways, so a long script
 * stays light. Arrow keys move between cells, Enter (or a click) opens the editor, Escape closes it.
 */
export function StateGrid({ session, items, derived, zoom, selected, onSelect, onOpenShot }: {
  session: ScriptsSession
  /** the pool's items by id */
  items: ReadonlyMap<string, ScriptsItem>
  derived: Map<string, DerivedShot>
  zoom: Zoom
  selected: string | null
  onSelect: (shot: string) => void
  onOpenShot: (shot: string) => void
}) {
  const width = COLUMN_WIDTH[zoom]
  const rows = useMemo(() => [...session.entities.filter((entity) => entity.kind === 'character'), ...session.entities.filter((entity) => entity.kind === 'object'), ...session.entities.filter((entity) => entity.kind === 'outfit')], [session.entities])
  const columns = useMemo<Column[]>(() => {
    const out: Column[] = []
    for (const scene of session.scenes) for (const shot of session.shots) {
      const info = derived.get(shot.id)
      if (shot.scene === scene.id && info) out.push({ shot: shot.id, derived: info })
    }
    return out
  }, [session.scenes, session.shots, derived])
  const groups = useMemo<Group[]>(() => {
    const out: Group[] = []
    columns.forEach((column, index) => {
      const last = out[out.length - 1]
      if (last && last.scene === column.derived.scene.id) last.count++
      else out.push({ scene: column.derived.scene.id, title: column.derived.scene.title, start: index, count: 1 })
    })
    return out
  }, [columns])

  const scroller = useRef<HTMLDivElement>(null)
  const virtualizer = useVirtualizer({
    horizontal: true,
    count: columns.length,
    getScrollElement: () => scroller.current,
    estimateSize: () => width,
    paddingStart: LABEL_WIDTH,
    overscan: OVERSCAN,
  })
  useEffect(() => { virtualizer.measure() }, [virtualizer, width])
  const visible = virtualizer.getVirtualItems()
  const first = visible[0]?.index ?? 0
  const last = visible[visible.length - 1]?.index ?? -1

  const [active, setActive] = useState({ row: 0, col: 0 })
  const [editing, setEditing] = useState<EditTarget | null>(null)
  const pendingFocus = useRef(false)
  const rowAt = Math.min(active.row, Math.max(rows.length - 1, 0))
  const colAt = Math.min(active.col, Math.max(columns.length - 1, 0))

  useEffect(() => {
    if (!pendingFocus.current) return
    const cell = scroller.current?.querySelector<HTMLElement>(`[data-cell="${rowAt}:${colAt}"]`)
    if (cell) { pendingFocus.current = false; cell.focus() }
  })

  const open = useCallback((row: number, col: number, element: HTMLElement) => {
    const entity = rows[row]
    const column = columns[col]
    if (!entity || !column) return
    setActive({ row, col })
    // an outfit is worn through its wearer's cell: nothing to edit here
    if (entity.kind === 'outfit') return
    setActive({ row, col })
    setEditing({ entity: entity.id, shot: column.shot, anchor: element })
  }, [rows, columns])
  const focusCell = useCallback((row: number, col: number) => setActive((now) => (now.row === row && now.col === col ? now : { row, col })), [])
  const close = useCallback(() => setEditing(null), [])

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!(event.target instanceof HTMLElement) || !event.target.dataset.cell) return
    const step = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[event.key]
    if (!step) return
    event.preventDefault()
    const row = Math.min(Math.max(rowAt + step[0]!, 0), rows.length - 1)
    const col = Math.min(Math.max(colAt + step[1]!, 0), columns.length - 1)
    pendingFocus.current = true
    setActive({ row, col })
    virtualizer.scrollToIndex(col)
  }

  const total = virtualizer.getTotalSize()
  return <div ref={scroller} className="relative h-full min-h-0 overflow-auto" onKeyDown={onKeyDown} role="grid" aria-label="Where everyone is at the end of each shot" aria-rowcount={rows.length} aria-colcount={columns.length}>
    <div className="relative" style={{ width: total, minWidth: '100%' }}>
      <div className="sticky top-0 z-20 border-b border-border/60 bg-background" style={{ height: SCENE_HEIGHT + SHOT_HEIGHT }}>
        <div className="sticky left-0 z-30 flex items-end border-r border-border/60 bg-background px-2 pb-1 text-small text-muted-foreground" style={{ width: LABEL_WIDTH, height: '100%' }}>Who</div>
        {groups.filter((group) => group.start + group.count > first && group.start <= last).map((group) => <div
          key={group.scene}
          className="absolute top-0 overflow-clip border-r border-l border-border/60 bg-muted/40"
          style={{ left: LABEL_WIDTH + group.start * width, width: group.count * width, height: SCENE_HEIGHT }}
        >
          <span className="sticky block max-w-full truncate px-2 text-small leading-6 font-medium" style={{ left: LABEL_WIDTH }}>{group.title}</span>
        </div>)}
        {visible.map((item) => {
          const column = columns[item.index]
          if (!column) return null
          const { shot } = column.derived
          return <button
            key={shot.id}
            type="button"
            aria-label={`Shot ${column.derived.number}${shot.name ? `, ${shot.name}` : ''}. Click to select, double-click to open.`}
            aria-pressed={selected === shot.id}
            onClick={() => onSelect(shot.id)}
            onDoubleClick={() => onOpenShot(shot.id)}
            className={cn('absolute flex flex-col justify-center border-r border-border/60 px-2 text-left outline-none hover:bg-accent/60 focus-visible:ring-2 focus-visible:ring-ring/50', selected === shot.id && 'bg-accent')}
            style={{ left: item.start, width, top: SCENE_HEIGHT, height: SHOT_HEIGHT }}
          >
            <span className="text-small font-medium">Shot {column.derived.number}</span>
            <span className="truncate text-[11px] text-muted-foreground">{shot.name || `${shot.seconds} s`}</span>
          </button>
        })}
      </div>
      {rows.map((entity, row) => <div key={entity.id} role="row" className="relative border-b border-border/40" style={{ height: ROW_HEIGHT }}>
        <div role="rowheader" className="sticky left-0 z-10 flex items-center gap-2 border-r border-border/60 bg-background px-2" style={{ width: LABEL_WIDTH, height: '100%' }}>
          <ItemThumb item={avatarItem(entity, items)} thumb className="size-9 shrink-0 rounded" />
          {entity.kind === 'character' ? <User className="size-3.5 shrink-0 text-muted-foreground" aria-hidden /> : entity.kind === 'outfit' ? <Shirt className="size-3.5 shrink-0 text-muted-foreground" aria-hidden /> : <Box className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />}
          <span className="min-w-0 truncate text-ui" title={entity.name}>{entity.name}</span>
        </div>
        {visible.map((item) => {
          const column = columns[item.index]
          if (!column) return null
          return <div key={column.shot} role="gridcell" className="absolute top-0 p-1" style={{ left: item.start, width, height: ROW_HEIGHT }}>
            <StateCell
              view={cellView(session, entity, column.derived)}
              zoom={zoom}
              active={row === rowAt && item.index === colAt}
              row={row}
              col={item.index}
              name={entity.name}
              onOpen={open}
              onFocusCell={focusCell}
            />
          </div>
        })}
      </div>)}
    </div>
    <CellEditor target={editing} onClose={close} />
  </div>
}
