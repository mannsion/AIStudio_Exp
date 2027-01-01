import { Check, Clapperboard } from 'lucide-react'
import { memo, useMemo, useState, type MouseEvent } from 'react'
import { MakingFill } from '~/components/studio-kit/making-fill'
import { ContextMenu, type ContextMenuItem } from '~/components/ui/context-menu'
import { cn } from '~/lib/utils'
import type { DerivedShot, shotStatus } from '../../domain/derive'
import { eventSentence } from '../../domain/state'
import type { Drawing, Entity, ScriptsItem, ScriptsSession } from '../../contracts/types'
import { ItemThumb } from '../kit/item-thumb'
import { useOpenItem } from '../kit/item-viewer'
import { StatusPill } from '../kit/status'
import { itemFileUrl, itemSrc, makingTake } from '../kit/media'
import { useJob } from '../state/hooks'

export type ShotStatus = ReturnType<typeof shotStatus>

/** What a click on a card carries, so the view can tell a plain click from a range (shift) or a toggle (ctrl or cmd). */
export type PickMods = { range: boolean; toggle: boolean }

const AVATAR = 'size-[18px] shrink-0 rounded-full ring-1 ring-background'

/** A character's face for a small avatar: the face drawing, else the front one, in the look the scene gives it. */
function faceItem(entity: Entity, appearanceId: string | undefined, byId: ReadonlyMap<string, ScriptsItem>): ScriptsItem | null {
  const appearance = entity.appearances.find((candidate) => candidate.id === appearanceId) ?? entity.appearances[0]
  if (!appearance) return null
  const pick = (view: Drawing['view']) => appearance.drawings.find((drawing) => drawing.view === view && drawing.item)
  const drawing = pick('face') ?? pick('front')
  return drawing?.item ? byId.get(drawing.item) ?? null : null
}

/** The first action's sentence, or the first line's words: what an empty slate says the shot is about. */
function firstSentence(session: ScriptsSession, derived: DerivedShot): string {
  const event = (derived.shot.events ?? []).find((candidate) => candidate.kind === 'action') ?? derived.shot.events[0]
  if (!event) return ''
  return event.kind === 'line' ? event.text : event.text || eventSentence(session, event)
}

export const ShotCard = memo(function ShotCard({ sessionId, session, derived, status, takes, itemById, selected, current, onPick, onOpen, menu }: {
  sessionId: string
  session: ScriptsSession
  derived: DerivedShot
  status: ShotStatus
  /** the shot's own takes (the pool's, by shot) */
  takes: readonly ScriptsItem[]
  itemById: ReadonlyMap<string, ScriptsItem>
  selected: boolean
  /** the keyboard cursor is on this card */
  current: boolean
  onPick: (shotId: string, mods: PickMods) => void
  onOpen: (shotId: string) => void
  menu: (shotId: string) => ContextMenuItem[]
}) {
  const { shot, scene } = derived
  const [hover, setHover] = useState(false)
  const openItem = useOpenItem()
  const take = shot.chosenTake ? itemById.get(shot.chosenTake) ?? null : null
  const making = makingTake(takes, shot.id)
  const job = useJob(making?.id ?? null)
  const firstItem = derived.first?.item ? itemById.get(derived.first.item) ?? null : null
  const poster = take ? itemSrc(sessionId, take, true) : firstItem ? itemSrc(sessionId, firstItem, true) : null
  const fraction = job?.progress && job.progress.max > 0 ? job.progress.value / job.progress.max : null
  const percent = fraction === null ? null : Math.round(fraction * 100)
  const sentence = useMemo(() => firstSentence(session, derived), [session, derived])
  const faces = useMemo(() => {
    const ids = new Set<string>()
    for (const state of [...Object.values(derived.states.start), ...Object.values(derived.states.end)]) if (state.present) ids.add(state.entity)
    return session.entities.filter((entity) => entity.kind === 'character' && ids.has(entity.id))
      .map((entity) => ({ entity, item: faceItem(entity, scene.appearances?.[entity.id], itemById) }))
  }, [session.entities, derived.states, scene.appearances, itemById])
  const posterId = take?.id ?? firstItem?.id ?? null
  const among = [...(posterId ? [posterId] : []), ...faces.flatMap(({ item }) => item ? [item.id] : [])]
  const view = (id: string | null) => (event: MouseEvent) => { if (!id) return; event.stopPropagation(); openItem(id, among) }
  const pick = (event: MouseEvent) => onPick(shot.id, { range: event.shiftKey, toggle: event.ctrlKey || event.metaKey })

  return <ContextMenu items={menu(shot.id)}>
    <div id={`shot-${shot.id}`} role="option" aria-selected={selected} aria-label={`Shot ${derived.number}${shot.name ? `, ${shot.name}` : ''}`} data-shot={shot.id}
      onClick={pick} onDoubleClick={() => onOpen(shot.id)} onMouseEnter={() => setHover(true)} onMouseLeave={() => setHover(false)}
      className={cn('group relative flex min-w-0 cursor-default flex-col overflow-hidden rounded-lg border bg-card text-left',
        selected ? 'border-primary bg-accent' : 'border-border/60 hover:border-border', current && 'ring-2 ring-ring/60')}>
      <div className="relative aspect-video w-full overflow-hidden bg-muted/40" title={posterId ? 'Double-click to view large' : undefined} onDoubleClick={view(posterId)}>
        {poster ? <img src={poster} alt="" draggable={false} className="size-full object-contain" /> : <div className="flex size-full flex-col items-center justify-center gap-1 p-3 text-center text-muted-foreground">
          <Clapperboard className="size-4 shrink-0 opacity-60" aria-hidden />
          {sentence ? <p className="line-clamp-3 text-[11px]">{sentence}</p> : <p className="text-[11px]">Nothing written yet</p>}
        </div>}
        {take && hover && !making ? <video src={itemFileUrl(sessionId, take)} muted loop autoPlay playsInline className="absolute inset-0 size-full bg-black object-contain" /> : null}
        {making ? <MakingFill state={making.state === 'queued' && !job?.running ? 'queued' : 'running'} fraction={fraction} stage={job?.stage ?? null} compact /> : null}
        {making && percent !== null ? <span className="absolute right-1.5 top-1.5 rounded bg-background/80 px-1 text-[10px] tabular-nums">{percent}%</span> : null}
        <button type="button" role="checkbox" aria-checked={selected} aria-label={`Select shot ${derived.number}`} tabIndex={-1}
          onClick={(event) => { event.stopPropagation(); onPick(shot.id, { range: event.shiftKey, toggle: true }) }}
          onDoubleClick={(event) => event.stopPropagation()}
          className={cn('absolute left-1.5 top-1.5 flex size-5 items-center justify-center rounded border bg-background/90 transition-opacity',
            selected ? 'border-primary bg-primary text-primary-foreground opacity-100' : 'border-border opacity-0 group-hover:opacity-100')}>
          {selected ? <Check className="size-3.5" aria-hidden /> : null}
        </button>
      </div>
      <div className="flex min-w-0 flex-col gap-1 p-2">
        <div className="flex min-w-0 items-baseline gap-1.5">
          <span className="truncate text-ui font-medium"><span className="tabular-nums text-muted-foreground">{derived.number}</span> · {shot.name || 'Untitled shot'}</span>
          <span className="ml-auto shrink-0 text-[11px] tabular-nums text-muted-foreground">{shot.seconds}s</span>
        </div>
        <div className="flex min-w-0 items-center gap-2">
          <div className="flex min-w-0 flex-1 items-center -space-x-1.5 overflow-hidden" aria-label="Who is in the shot">
            {faces.map(({ entity, item }) => item
              ? <span key={entity.id} title={`${entity.name}: double-click to view large`} onDoubleClick={view(item.id)} className="shrink-0"><ItemThumb item={item} thumb className={AVATAR} /></span>
              : <span key={entity.id} title={entity.name} className={cn(AVATAR, 'flex items-center justify-center bg-muted text-[9px] font-medium uppercase text-muted-foreground')}>{entity.name.slice(0, 1)}</span>)}
          </div>
          <StatusPill status={status} />
        </div>
      </div>
    </div>
  </ContextMenu>
})
