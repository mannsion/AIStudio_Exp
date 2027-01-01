import { Armchair, BedSingle, ChevronDown, ChevronsDown, Footprints, User, Zap, type LucideIcon } from 'lucide-react'
import { forwardRef, memo } from 'react'
import { Tip } from '~/components/ui/tooltip'
import { cn } from '~/lib/utils'
import type { Entity, EntityState, HandState, Posture, ScriptsSession } from '../../contracts/types'
import type { DerivedShot } from '../../domain/derive'
import { nameOf } from '../../domain/state'

export type Zoom = 's' | 'm' | 'l'
/** The width of one shot column at each zoom. */
export const COLUMN_WIDTH: Record<Zoom, number> = { s: 112, m: 150, l: 200 }

const POSTURES: Record<Posture, { icon: LucideIcon; label: string }> = {
  standing: { icon: User, label: 'standing' },
  sitting: { icon: Armchair, label: 'sitting' },
  lying: { icon: BedSingle, label: 'lying' },
  kneeling: { icon: ChevronsDown, label: 'kneeling' },
  crouching: { icon: ChevronDown, label: 'crouching' },
  walking: { icon: Footprints, label: 'walking' },
  running: { icon: Zap, label: 'running' },
}

/** What one cell shows, worked out once per render of the grid so the cell itself stays a plain, memoized picture. */
export type CellView = {
  /** everything the cell draws, as one string: the cell redraws only when it changes */
  key: string
  present: boolean
  place: string
  posture: Posture | null
  hands: { side: 'L' | 'R'; text: string }[]
  appearance: string
  /** the outfits a character wears, by name (empty: bare, or not a character) */
  wearing: string[]
  changed: boolean
  problem: string
  /** the worst of the cell's problems: an error rings it red, a warning amber */
  level: 'error' | 'warning' | null
}

function handText(session: ScriptsSession, hand: HandState | undefined): string {
  if (!hand || hand.action === 'free') return '—'
  const target = hand.target ? nameOf(session, hand.target) : ''
  if (hand.action === 'holding') return target || 'holds'
  return `${hand.action === 'touching' ? 'touch' : 'rest'} ${target}`.trim()
}

/** An outfit's cell: who wears it at the end of the shot ("on June"), or "not worn". Tinted when the shot put it on or took it off. */
function outfitView(session: ScriptsSession, entity: Entity, derived: DerivedShot): CellView {
  const wearerIn = (snapshot: DerivedShot['states']['end']) => Object.entries(snapshot).find(([, person]) => person.present && person.wearing?.includes(entity.id))?.[0] ?? null
  const wearer = wearerIn(derived.states.end)
  const changed = wearerIn(derived.states.start) !== wearer
  const place = wearer ? `on ${nameOf(session, wearer)}` : 'not worn'
  return { key: `outfit|${place}|${changed}`, present: true, place, posture: null, hands: [], appearance: '', wearing: [], changed, problem: '', level: null }
}

/** The words of an entity's end state at a shot, as a cell shows them. */
export function cellView(session: ScriptsSession, entity: Entity, derived: DerivedShot): CellView {
  if (entity.kind === 'outfit') return outfitView(session, entity, derived)
  const state: EntityState | undefined = derived.states.end[entity.id]
  // the rules' problems only: a drawing to make or a voice to add is the World's, not where someone is
  const found = (derived.states.problems ?? []).filter((problem) => problem.entity === entity.id)
  const problem = found.map((problem) => problem.message).join('\n')
  const level = found.some((one) => one.level === 'error') ? 'error' : found.length ? 'warning' : null
  if (!state?.present) return { key: `-|${problem}|${level}`, present: false, place: '', posture: null, hands: [], appearance: '', wearing: [], changed: false, problem, level }
  const start = derived.states.start[entity.id]
  const changed = JSON.stringify(start) !== JSON.stringify(state)
  const first = entity.appearances[0]?.id ?? null
  const label = state.appearance && state.appearance !== first ? entity.appearances.find((appearance) => appearance.id === state.appearance)?.label ?? '' : ''
  const spot = state.where?.on ? `on ${nameOf(session, state.where.on)}` : nameOf(session, state.where?.zone ?? null)
  // someone heard but not seen: off screen, and where the voice comes from
  const place = state.offscreen ? `off screen${state.where?.zone ? ` (${nameOf(session, state.where.zone)})` : ''}` : spot
  if (entity.kind === 'character') {
    const wearing = (state.wearing ?? []).map((id) => nameOf(session, id))
    const hands = [{ side: 'L' as const, text: handText(session, state.hands?.left) }, { side: 'R' as const, text: handText(session, state.hands?.right) }]
    return { key: [place, state.posture, hands.map((hand) => hand.text).join('/'), label, wearing.join(','), changed, problem, level].join('|'), present: true, place, posture: state.posture, hands, appearance: label, wearing, changed, problem, level }
  }
  const held = state.heldBy ? `held by ${nameOf(session, state.heldBy.entity)} (${state.heldBy.hand === 'left' ? 'L' : 'R'})` : ''
  const where = held || place
  return { key: [where, label, changed, problem, level].join('|'), present: true, place: where, posture: null, hands: [], appearance: label, wearing: [], changed, problem, level }
}

type CellProps = { view: CellView; zoom: Zoom; active: boolean; row: number; col: number; name: string; onOpen: (row: number, col: number, element: HTMLElement) => void; onFocusCell: (row: number, col: number) => void }

/** One entity at the end of one shot: where, posture, hands and look. Tinted when the shot changed it, ringed red when a rule is broken (amber for a warning). */
const StateCellBase = forwardRef<HTMLButtonElement, CellProps>(function StateCellBase({ view, zoom, active, row, col, name, onOpen, onFocusCell }, ref) {
  const posture = view.posture ? POSTURES[view.posture] : null
  const Icon = posture?.icon
  const button = <button
    ref={ref}
    type="button"
    data-cell={`${row}:${col}`}
    tabIndex={active ? 0 : -1}
    aria-label={view.present ? `${name}: ${[view.place, posture?.label, view.appearance].filter(Boolean).join(', ') || 'present'}${view.problem ? `. Problem: ${view.problem}` : ''}` : `${name}: not in this scene`}
    onClick={(event) => onOpen(row, col, event.currentTarget)}
    onFocus={() => onFocusCell(row, col)}
    className={cn(
      'flex h-full w-full flex-col gap-0.5 overflow-hidden rounded-md border border-border/60 px-1.5 py-1 text-left outline-none transition-colors hover:bg-accent/60 focus-visible:ring-2 focus-visible:ring-ring/50',
      view.present ? 'bg-card' : 'border-dashed bg-transparent',
      view.changed && 'bg-primary/10',
      view.level === 'error' && 'ring-2 ring-destructive',
      view.level === 'warning' && 'ring-2 ring-amber-500/70',
    )}
  >
    {view.present
      ? <>
        <span className="flex min-w-0 items-center gap-1 text-small">
          {Icon ? <Icon className="size-3.5 shrink-0 text-muted-foreground" aria-hidden /> : null}
          <span className="min-w-0 truncate">{view.place || '—'}</span>
        </span>
        {view.hands.length
          ? <span className="flex min-w-0 gap-1">
            {view.hands.map((hand) => <span key={hand.side} className="min-w-0 truncate rounded bg-muted px-1 text-[10px] text-muted-foreground">{hand.side} {hand.text}</span>)}
          </span>
          : null}
        {view.wearing.length
          ? <span className="flex min-w-0 gap-1 overflow-hidden">
            {view.wearing.map((outfit, index) => <span key={`${outfit}:${index}`} className="min-w-0 truncate rounded bg-rose-500/15 px-1 text-[10px] text-rose-700 dark:text-rose-300">{outfit}</span>)}
          </span>
          : null}
        {view.appearance && zoom !== 's' ? <span className="truncate text-[10px] text-muted-foreground">{view.appearance}</span> : null}
      </>
      : <span className="m-auto text-muted-foreground/50" aria-hidden>–</span>}
  </button>
  return view.problem ? <Tip label={<span className="whitespace-pre-line">{view.problem}</span>}>{button}</Tip> : button
})

export const StateCell = memo(StateCellBase, (a, b) => a.view.key === b.view.key && a.zoom === b.zoom && a.active === b.active && a.row === b.row && a.col === b.col && a.name === b.name && a.onOpen === b.onOpen && a.onFocusCell === b.onFocusCell)
