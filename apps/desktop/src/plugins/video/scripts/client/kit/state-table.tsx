import { ArrowRight } from 'lucide-react'
import { memo, useMemo } from 'react'
import { cn } from '~/lib/utils'
import type { EntityKind, EntityState, HandState, ScriptsSession, StateSnapshot } from '../../contracts/types'
import { changedEntities, nameOf } from '../../domain/state'

const FREE: HandState = { action: 'free', target: null }

type Column = { key: string; label: string; read: (session: ScriptsSession, state: EntityState) => string }

/** One hand in a few words: what it holds ("the mug"), touches or rests on, or a dash when free. */
const handShort = (session: ScriptsSession, hand: HandState): string => {
  if (hand.action === 'free') return '—'
  const target = hand.target ? nameOf(session, hand.target) : ''
  return hand.action === 'holding' ? target || 'something' : `${hand.action === 'resting' ? 'on' : 'touching'} ${target}`.trim()
}

/** Both hands in one cell: "free", "White coffee mug (both)", or "L White coffee mug · R —". */
function handsText(session: ScriptsSession, state: EntityState): string {
  const left = state.hands?.left ?? FREE
  const right = state.hands?.right ?? FREE
  if (left.action === 'free' && right.action === 'free') return 'free'
  if (left.action === right.action && left.target === right.target) return `${handShort(session, left)} (both)`
  return `L ${handShort(session, left)} · R ${handShort(session, right)}`
}

/** Where someone or something is: the zone, what it is on, or who holds it. */
function whereText(session: ScriptsSession, state: EntityState): string {
  if (state.heldBy) return `held by ${nameOf(session, state.heldBy.entity)}`
  const parts = [state.where?.zone ? nameOf(session, state.where.zone) : '', state.where?.on ? `on ${nameOf(session, state.where.on)}` : ''].filter(Boolean)
  return parts.join(', ') || 'not placed'
}

/** The label of the appearance in force (the entity's first when none is named). */
function appearanceText(session: ScriptsSession, state: EntityState): string {
  const entity = session.entities.find((candidate) => candidate.id === state.entity)
  const appearance = entity?.appearances.find((candidate) => candidate.id === state.appearance) ?? entity?.appearances[0]
  return appearance?.label ?? ''
}

/** The outfits worn, by name ("bare" when none). */
function wearingText(session: ScriptsSession, state: EntityState): string {
  const worn = state.wearing ?? []
  return worn.length ? worn.map((id) => nameOf(session, id)).join(', ') : 'bare'
}

const COLUMNS: Column[] = [
  { key: 'where', label: 'Where', read: whereText },
  { key: 'posture', label: 'Posture', read: (_, state) => state.posture },
  { key: 'hands', label: 'Hands', read: handsText },
  { key: 'gaze', label: 'Looking at', read: (session, state) => (state.gaze ? nameOf(session, state.gaze) : '') },
  { key: 'wearing', label: 'Wearing', read: wearingText },
  { key: 'appearance', label: 'Appearance', read: appearanceText },
]

/** Only people move their hands, look and change posture; objects and places show where they are and how they look. */
const COLUMNS_OF: Record<EntityKind, Column[]> = {
  character: COLUMNS,
  outfit: COLUMNS.filter((column) => column.key === 'where' || column.key === 'appearance'),
  object: COLUMNS.filter((column) => column.key === 'where' || column.key === 'appearance'),
  place: COLUMNS.filter((column) => column.key === 'appearance'),
}

function Cell({ session, column, start, end }: { session: ScriptsSession; column: Column | undefined; start: EntityState | undefined; end: EntityState | undefined }) {
  if (!column) return <td className="px-2 py-1 text-muted-foreground/40">-</td>
  const from = start?.present ? column.read(session, start) : 'not there'
  const to = end?.present ? column.read(session, end) : 'not there'
  const changed = from !== to
  return <td className={cn('px-2 py-1 align-top', changed && 'bg-amber-500/10')}>
    {changed
      ? <span className="inline-flex flex-wrap items-center gap-x-1">
        <span className="text-muted-foreground">{from || '-'}</span><ArrowRight className="size-3 text-amber-600 dark:text-amber-400" aria-hidden />
        <span className="font-medium text-amber-700 dark:text-amber-400">{to || '-'}</span>
      </span>
      : <span>{to || <span className="text-muted-foreground/50">-</span>}</span>}
  </td>
}

/** The start and the end of a shot side by side, one row per entity; a cell that changes shows "before, arrow, after" and is tinted. */
export const StateTable = memo(function StateTable({ session, start, end }: { session: ScriptsSession; start: StateSnapshot; end: StateSnapshot }) {
  const changed = useMemo(() => new Set(changedEntities(start, end)), [start, end])
  const rows = useMemo(() => {
    const ids = [...new Set([...Object.keys(start), ...Object.keys(end)])].filter((id) => start[id]?.present || end[id]?.present)
    const kindOf = (id: string) => session.entities.find((entity) => entity.id === id)?.kind ?? 'object'
    const order = { character: 0, outfit: 1, object: 2, place: 3 } as const
    return ids.sort((a, b) => order[kindOf(a)] - order[kindOf(b)]).map((id) => ({ id, kind: kindOf(id) }))
  }, [session, start, end])

  if (!rows.length) return <p className="rounded-md border border-dashed border-border px-3 py-2 text-small text-muted-foreground">No one is in this shot yet.</p>
  return <div className="overflow-x-auto rounded-md border border-border/60">
    <table className="w-full min-w-[28rem] border-collapse text-small">
      <thead>
        <tr className="border-b border-border/60 bg-muted/40 text-left text-[11px] text-muted-foreground">
          <th className="px-2 py-1 font-medium">Who</th>
          {COLUMNS.map((column) => <th key={column.key} className="px-2 py-1 font-medium">{column.label}</th>)}
        </tr>
      </thead>
      <tbody>
        {rows.map(({ id, kind }) => {
          const own = COLUMNS_OF[kind]
          return <tr key={id} className="border-b border-border/40 last:border-0">
            <th scope="row" className={cn('px-2 py-1 text-left align-top font-medium', changed.has(id) && 'text-amber-700 dark:text-amber-400')}>{nameOf(session, id)}</th>
            {COLUMNS.map((column) => <Cell key={column.key} session={session} column={own.find((candidate) => candidate.key === column.key)} start={start[id]} end={end[id]} />)}
          </tr>
        })}
      </tbody>
    </table>
  </div>
})
