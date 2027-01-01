/*
 * One shot in the Script view, a row the user can watch and act on without leaving the script: its take at a watchable size
 * (status under it), the camera line, the actions as sentences, the lines in screenplay form, who is where at the start and the
 * problems with their fix, then what the take is made from and the buttons (Rerun, Open). Hovering shows the tools: edit (the
 * events editor in place), render, open focus. The camera line is clickable and turns into selects. Everything applies as it
 * is changed.
 */
import { Check, Maximize2, Pencil, Play, RefreshCw } from 'lucide-react'
import { memo, useMemo, useState } from 'react'
import { ContextMenu } from '~/components/ui/context-menu'
import { Button } from '~/components/ui/button'
import { Select } from '~/components/ui/select'
import { cn } from '~/lib/utils'
import type { Camera, CameraAngle, CameraHeight, CameraMove, Framing, ScriptsItem, ShotEvent } from '../../contracts/types'
import type { DerivedInput, DerivedShot } from '../../domain/derive'
import { isStale, shotStatus, takeChanges } from '../../domain/derive'
import { eventSentence, nameOf } from '../../domain/state'
import { MentionedText } from '../kit/entity-text'
import { tryOr } from '../kit/guard'
import { inputLabel } from '../kit/looks'
import { EventList } from '../kit/event-editor'
import { ItemThumb } from '../kit/item-thumb'
import { StatusPill } from '../kit/status'
import { jobPercent, makingTake } from '../kit/media'
import { useJob, useOpenShot, useRunning, useScripts, useSelectedShot } from '../state/hooks'
import { ShotWho } from './shot-who'
import { TakeTile } from './take-tile'

const ANGLES: CameraAngle[] = ['front', 'three-quarter', 'side', 'back', 'over-shoulder', 'top', 'low']
const HEIGHTS: CameraHeight[] = ['low', 'eye', 'high']
const FRAMINGS: Framing[] = ['wide', 'full', 'medium', 'close', 'extreme-close']
const MOVES: CameraMove[] = ['static', 'pan-left', 'pan-right', 'tilt-up', 'tilt-down', 'push-in', 'pull-out', 'track-left', 'track-right', 'orbit', 'handheld']

const words = (value: string | null | undefined) => (value ?? '').replace(/-/g, ' ')
const NO_TAKES: readonly ScriptsItem[] = []

function CameraSelect<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: readonly T[]; onChange: (value: T) => void }) {
  return (
    <Select aria-label={label} value={value} onChange={(event) => onChange(event.target.value as T)} containerClassName="w-auto min-w-24" className="h-7 text-small">
      {options.map((option) => <option key={option} value={option}>{words(option)}</option>)}
    </Select>
  )
}

function CameraLine({ shotId, camera }: { shotId: string; camera: Camera }) {
  const { actions } = useScripts()
  const [open, setOpen] = useState(false)
  const set = (patch: Partial<Camera>) => void actions.change({ type: 'shot.update', id: shotId, patch: { camera: { ...camera, ...patch } } })
  if (!open) {
    return (
      <button
        type="button"
        aria-label="Edit the camera"
        onClick={() => setOpen(true)}
        className="rounded text-left text-[11px] font-medium tracking-wider text-muted-foreground uppercase outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/40"
      >
        {[camera.framing, camera.height, camera.move].map(words).join(' · ')}
      </button>
    )
  }
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      <CameraSelect label="Camera angle" value={camera.angle} options={ANGLES} onChange={(angle) => set({ angle })} />
      <CameraSelect label="Camera height" value={camera.height} options={HEIGHTS} onChange={(height) => set({ height })} />
      <CameraSelect label="Framing" value={camera.framing} options={FRAMINGS} onChange={(framing) => set({ framing })} />
      <CameraSelect label="Camera move" value={camera.move} options={MOVES} onChange={(move) => set({ move })} />
      <Button variant="ghost" size="icon-sm" aria-label="Done with the camera" onClick={() => setOpen(false)}><Check className="size-3.5" /></Button>
    </div>
  )
}

function EventView({ event }: { event: ShotEvent }) {
  const { session } = useScripts()
  if (!session) return null
  if (event.kind === 'action') {
    return <p className="text-ui leading-relaxed"><MentionedText text={event.text.trim() || eventSentence(session, event)} /></p>
  }
  // A line in screenplay form: the speaker centred in small caps, how in parentheses, then the words.
  return (
    <div className="mx-auto max-w-[40ch] text-center">
      <p className="text-[11px] font-medium tracking-wider uppercase">{nameOf(session, event.speaker)}</p>
      {event.how ? <p className="text-small text-muted-foreground">({event.how})</p> : null}
      <p className="text-ui">{event.text}</p>
    </div>
  )
}

/** The status pill with the real percent while a take renders (the run is read here so only the pill redraws). */
function ShotStatusPill({ derived }: { derived: DerivedShot }) {
  const { items, index } = useScripts()
  const running = useRunning()
  const making = makingTake(index.takesByShot.get(derived.shot.id) ?? NO_TAKES, derived.shot.id)
  const job = useJob(making?.id)
  return <StatusPill status={shotStatus(derived, items, running)} percent={jobPercent(job)} />
}

/** What the take is made from: small letterboxed pictures, a drawing that is out of date ringed amber. */
function MadeFrom({ inputs }: { inputs: DerivedInput[] }) {
  const { session, index, staleDrawing } = useScripts()
  const shown = inputs.filter((input) => input.item)
  if (!session || shown.length === 0) return null
  return (
    <div className="space-y-1">
      <p className="text-[11px] font-medium tracking-wider text-muted-foreground uppercase">Made from</p>
      <div className="flex flex-wrap gap-1">
        {shown.map((input) => {
          const item = input.item ? index.byId.get(input.item) ?? null : null
          const why = item ? staleDrawing(item) : null
          const label = inputLabel(session, input, item)
          return (
            <span key={`${input.role}:${input.item}:${input.label}`} title={why ? `${label}: ${why}` : label}
              className={cn('block rounded-md', why && 'ring-2 ring-amber-500')}>
              <ItemThumb item={item} className="h-10 w-14 aspect-auto" />
            </span>
          )
        })}
      </div>
    </div>
  )
}

export const ShotBlock = memo(function ShotBlock({ derived }: { derived: DerivedShot }) {
  const { session, items, index, actions } = useScripts()
  const running = useRunning()
  const openShot = useOpenShot()
  const [selected, select] = useSelectedShot()
  const [editing, setEditing] = useState(false)
  const { shot } = derived
  const status = shotStatus(derived, items, running)
  const isSelected = selected === shot.id
  const chosen = shot.chosenTake ? index.byId.get(shot.chosenTake) : undefined
  const take = chosen?.state === 'ready' ? chosen : null
  const hasTake = (index.takesByShot.get(shot.id)?.length ?? 0) > 0
  const changed = useMemo(() => {
    if (!session || !take || !isStale(take, derived)) return null
    return tryOr('could not tell what changed since the take', () => takeChanges(session, items, take, derived)?.[0] ?? null, null)
  }, [session, items, take, derived])
  const blocked = derived.problems.find((problem) => problem.level === 'error')?.message ?? 'Not ready yet'
  const open = () => openShot(shot.id)
  const rerun = () => void actions.rerun(shot.id)
  const canRun = derived.ready && status !== 'rendering'
  const loraTitles = [...shot.pictureLoras ?? [], ...shot.videoLoras ?? []].map((lora) => (lora.name ?? '').replace(/\.[^.]+$/, '')).filter((name, index, all) => all.indexOf(name) === index).join(', ')
  const inputs = useMemo(() => [...derived.first ? [derived.first] : [], ...derived.references], [derived.first, derived.references])

  return (
    <ContextMenu items={[
      { label: 'Open', icon: Maximize2, onSelect: open },
      { label: hasTake ? 'Rerun' : 'Make the take', icon: RefreshCw, disabled: !canRun, onSelect: rerun },
      { label: editing ? 'Stop editing' : 'Edit the shot', icon: Pencil, onSelect: () => setEditing(!editing) },
    ]}>
      <div
        data-shot={shot.id}
        onClick={() => select(shot.id)}
        className={cn('group relative grid grid-cols-1 gap-3 rounded-lg border border-transparent p-2 transition-colors hover:bg-muted/40 @xl:grid-cols-[12rem_minmax(0,1fr)] @4xl:grid-cols-[18rem_minmax(0,1fr)_11rem]', isSelected && 'border-border/60 bg-accent/50')}
      >
        <div className="flex min-w-0 flex-col items-start gap-1.5">
          <div className="flex items-center gap-2">
            <span className="text-small font-medium text-muted-foreground tabular-nums">{derived.number}</span>
            <ShotStatusPill derived={derived} />
          </div>
          <TakeTile derived={derived} onOpen={open} />
        </div>
        <div className="min-w-0 space-y-1.5">
          <CameraLine shotId={shot.id} camera={shot.camera} />
          {editing ? <EventList shotId={shot.id} /> : (shot.events ?? []).length === 0
            ? <p className="text-small text-muted-foreground">Nothing happens yet. Edit the shot to add actions and lines.</p>
            : shot.events.map((event) => <EventView key={event.id} event={event} />)}
          <ShotWho derived={derived} />
          {derived.problems.map((problem, index) => (
            <p key={index} className={cn('text-small', problem.level === 'error' ? 'text-destructive' : 'text-amber-600 dark:text-amber-400')}>
              {problem.message}{problem.fix ? <span className="text-muted-foreground"> {problem.fix}</span> : null}
            </p>
          ))}
        </div>
        <div className="min-w-0 space-y-2 @xl:col-start-2 @4xl:col-start-3">
          <MadeFrom inputs={inputs} />
          {loraTitles ? <p className="truncate text-small text-muted-foreground" title={`LoRAs: ${loraTitles}`}>LoRAs: {loraTitles}</p> : null}
          {changed
            ? <button type="button" onClick={(event) => { event.stopPropagation(); open() }} className="block text-left text-small text-amber-600 hover:underline dark:text-amber-400">Changed since the take: {changed}</button>
            : null}
          <div className="flex flex-wrap items-center gap-1.5">
            <span title={canRun ? undefined : status === 'rendering' ? 'A take is rendering' : blocked}>
              <Button size="xs" disabled={!canRun} onClick={(event) => { event.stopPropagation(); rerun() }}>
                <RefreshCw className="size-3.5" aria-hidden />{hasTake ? 'Rerun' : 'Make the take'}
              </Button>
            </span>
            <Button variant="outline" size="xs" onClick={(event) => { event.stopPropagation(); open() }}>Open</Button>
          </div>
        </div>
        <div className="absolute top-1.5 right-1.5 flex gap-0.5 rounded-md bg-background/90 p-0.5 opacity-0 shadow-xs transition-opacity group-focus-within:opacity-100 group-hover:opacity-100">
          <Button variant="ghost" size="icon-sm" aria-label={editing ? 'Stop editing the shot' : 'Edit the shot'} onClick={(event) => { event.stopPropagation(); setEditing(!editing) }}>
            {editing ? <Check className="size-3.5" /> : <Pencil className="size-3.5" />}
          </Button>
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label={derived.ready ? 'Render the shot' : 'Render the shot (not ready yet)'}
            disabled={!derived.ready}
            onClick={(event) => { event.stopPropagation(); void actions.render({ shots: [shot.id] }) }}
          >
            <Play className="size-3.5" />
          </Button>
          <Button variant="ghost" size="icon-sm" aria-label="Open the shot in focus" onClick={(event) => { event.stopPropagation(); open() }}>
            <Maximize2 className="size-3.5" />
          </Button>
        </div>
      </div>
    </ContextMenu>
  )
})
