import { Check, ChevronRight, Plus } from 'lucide-react'
import { memo, type DragEvent, useCallback, useMemo, useRef, useState } from 'react'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { ContextMenu, type ContextMenuItem } from '~/components/ui/context-menu'
import { useDraftText } from '~/lib/hooks/use-draft'
import { cn } from '~/lib/utils'
import { scriptsTarget, SCRIPTS_ATTR } from '../../contracts/targets'
import type { EntityKind, Scene, ScriptsSession, Shot } from '../../contracts/types'
import { isStale, shotStatus } from '../../domain/derive'
import { askedWords, outlineEntries } from '../../domain/outline'
import { MEDIUM_HELP, MediumField } from '../kit/medium-field'
import { ChangedMark, StatusDot, type ShotStatus } from '../kit/status'
import { useJob, useOpenShot, useRemembered, useRunning, useScripts, useScriptsView, useSelectedShot, useWorldFocus } from '../state/hooks'

/*
 * The Outline: the rail of the page. The logline at the top (click to edit), the scenes in order, each a row that
 * folds open to its shots (number, name, length and one status dot), and under them the World in one line per kind. Drag a shot
 * to reorder it inside its scene; right-click a scene or a shot for add, delete and render; clicking a shot selects it everywhere
 * and opens Shot focus.
 */

const NO_IDS: string[] = []
const WORLD_KINDS: { kind: EntityKind; label: string }[] = [{ kind: 'character', label: 'Characters' }, { kind: 'outfit', label: 'Outfits' }, { kind: 'object', label: 'Objects' }, { kind: 'place', label: 'Places' }]

/** The logline, shown as text and edited in place: a click opens a field, which saves after a pause and when it loses the focus. */
const Logline = memo(function Logline() {
  const { session, actions } = useScripts()
  const [editing, setEditing] = useState(false)
  const stored = session?.story?.logline ?? ''
  const draft = useDraftText(stored, (logline) => { void actions.change({ type: 'story', patch: { logline } }) })
  if (editing) {
    return <textarea autoFocus aria-label="Logline" rows={3} value={draft.value} placeholder="One sentence: who wants what, and what stands in the way"
      onChange={(event) => draft.onChange(event.target.value)} onFocus={draft.onFocus}
      onBlur={() => { draft.onBlur(); setEditing(false) }}
      onKeyDown={(event) => { if (event.key === 'Escape') event.currentTarget.blur() }}
      className="w-full resize-none rounded-md border border-input bg-background px-2 py-1.5 text-small leading-snug outline-none focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/30" />
  }
  return <button type="button" onClick={() => setEditing(true)} aria-label={`Logline: ${stored || 'empty'}. Click to edit`}
    className="block w-full rounded-md px-2 py-1.5 text-left text-small leading-snug outline-none hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring/50">
    {stored ? <span className="line-clamp-4">{stored}</span> : <span className="text-muted-foreground">Add a logline</span>}
  </button>
})

/** The story's medium (how every picture is rendered), saved like the logline. */
const Medium = memo(function Medium() {
  return <div className="mt-1 space-y-1 px-2">
    <label htmlFor="scripts-outline-medium" className="block text-small font-medium">Medium</label>
    <MediumField id="scripts-outline-medium" />
    <p className="text-[11px] text-muted-foreground">{MEDIUM_HELP}</p>
  </div>
})

/** The story's style tags (Danbooru), saved like the logline: after a pause and on blur. */
const StyleTags = memo(function StyleTags() {
  const { session, actions } = useScripts()
  const draft = useDraftText(session?.story?.styleTags ?? '', (styleTags) => { void actions.change({ type: 'story', patch: { styleTags } }) })
  return <div className="mt-1 space-y-1 px-2">
    <span className="block text-small font-medium">Style tags</span>
    <textarea aria-label="Style tags" rows={2} value={draft.value} placeholder="masterpiece, anime coloring, …"
      onChange={(event) => draft.onChange(event.target.value)} onFocus={draft.onFocus} onBlur={draft.onBlur}
      className="w-full resize-none rounded-md border border-input bg-background px-2 py-1.5 text-small leading-snug outline-none focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/30" />
    <p className="text-[11px] text-muted-foreground">Danbooru tags for tag-prompted engines (Illustrious, NoobAI, Pony): 1girl, long hair, …</p>
  </div>
})

/** Bit's memory, read-only: the steps he planned (done ones checked, the first open one marked next) and the notes he keeps. Folds; hidden when both are empty. */
const BitPlan = memo(function BitPlan() {
  const { session } = useScripts()
  const [open, setOpen] = useRemembered<boolean>('outline:plan', true)
  const plan = session?.memory?.plan ?? []
  const notes = session?.memory?.notes ?? []
  const asked = askedWords(session?.memory?.asked)
  if (plan.length === 0 && notes.length === 0 && !asked) return null
  const next = plan.findIndex((step) => !step.done)
  return <div className="mt-1 px-2">
    <button type="button" onClick={() => setOpen(!open)} aria-expanded={open} aria-label={`Bit's plan. ${open ? 'Fold' : 'Open'}`}
      className="flex w-full items-center gap-1.5 rounded-md py-1 text-left outline-none hover:bg-accent/60 focus-visible:ring-2 focus-visible:ring-ring/50">
      <ChevronRight aria-hidden className={cn('size-3.5 shrink-0 text-muted-foreground transition-transform', open && 'rotate-90')} />
      <span className="text-small font-medium">Bit's plan</span>
    </button>
    {open
      ? <div className="space-y-1.5 pb-1">
        {asked ? <p className="text-small text-muted-foreground" data-scripts="asked">The user asked for {asked}.</p> : null}
        {plan.length > 0
          ? <ol className="space-y-0.5">
            {plan.map((step, at) => <li key={step.id} className="flex items-start gap-1.5 text-small leading-snug">
              <span className="flex w-4 shrink-0 items-center justify-end pt-px text-[11px] text-muted-foreground tabular-nums">
                {step.done ? <Check aria-label="Done" className="size-3" /> : at + 1}
              </span>
              <span className={cn('min-w-0 flex-1', step.done ? 'text-muted-foreground' : at === next && 'font-medium')}>
                {step.text}
                {at === next ? <span className="ml-1.5 rounded bg-accent px-1 text-[11px] font-normal text-muted-foreground">next</span> : null}
              </span>
            </li>)}
          </ol>
          : null}
        {notes.length > 0
          ? <div>
            <span className="block text-[11px] font-medium text-muted-foreground">Notes</span>
            <ul className="list-disc space-y-0.5 pl-4 text-small leading-snug text-muted-foreground">
              {notes.map((note) => <li key={note.id}>{note.text}</li>)}
            </ul>
          </div>
          : null}
      </div>
      : null}
  </div>
})

/** The dot of a shot that is rendering: it reads the run itself, so only the dot redraws as the percent moves. */
const RenderingDot = memo(function RenderingDot({ takeId }: { takeId: string }) {
  const job = useJob(takeId)
  const percent = job?.progress && job.progress.unit !== 'bytes' && job.progress.max > 0 ? Math.round(job.progress.value / job.progress.max * 100) : null
  return <StatusDot status="rendering" percent={percent} />
})

type ShotRowProps = {
  shot: Shot
  number: number
  status: ShotStatus
  /** the chosen take was made for older words, pictures or settings */
  changed: boolean
  renderingTake: string | null
  selected: boolean
  menu: ContextMenuItem[]
  onOpen: (shotId: string) => void
  onDragStart: (event: DragEvent<HTMLElement>, shot: Shot) => void
  onDragOver: (event: DragEvent<HTMLElement>, shot: Shot) => void
  onDragLeave: (event: DragEvent<HTMLElement>) => void
  onDrop: (event: DragEvent<HTMLElement>, shot: Shot) => void
}

/** One shot of a scene. Dragging shows a line before or after the row under the pointer; the line is drawn straight on the element, not through state. */
const ShotRow = memo(function ShotRow({ shot, number, status, changed, renderingTake, selected, menu, onOpen, onDragStart, onDragOver, onDragLeave, onDrop }: ShotRowProps) {
  const name = shot.name?.trim() || `Shot ${number}`
  return <ContextMenu items={menu}>
    <div role="button" tabIndex={0} draggable aria-label={`Shot ${number}, ${name}, ${shot.seconds} seconds. Open`} aria-current={selected ? 'true' : undefined}
      {...{ [SCRIPTS_ATTR]: scriptsTarget.shot(shot.id) }}
      onClick={() => onOpen(shot.id)} onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onOpen(shot.id) } }}
      onDragStart={(event) => onDragStart(event, shot)} onDragOver={(event) => onDragOver(event, shot)} onDragLeave={onDragLeave} onDrop={(event) => onDrop(event, shot)}
      className={cn('flex h-7 cursor-pointer items-center gap-2 rounded-md border-y-2 border-transparent px-2 text-small outline-none select-none',
        'focus-visible:ring-2 focus-visible:ring-ring/50 data-[drop=after]:border-b-primary data-[drop=before]:border-t-primary',
        selected ? 'bg-accent text-foreground' : 'hover:bg-accent/60')}>
      <span className="w-5 shrink-0 text-right text-[11px] text-muted-foreground tabular-nums">{number}</span>
      <span className="min-w-0 flex-1 truncate">{name}</span>
      <span className="shrink-0 text-[11px] text-muted-foreground tabular-nums">{shot.seconds}s</span>
      {changed ? <ChangedMark /> : null}
      {renderingTake ? <RenderingDot takeId={renderingTake} /> : <StatusDot status={status} />}
    </div>
  </ContextMenu>
})

type Doomed = { kind: 'scene' | 'shot'; id: string; label: string }

/** The scenes' state of folds: open unless remembered closed. */
function useFolds(): [ReadonlySet<string>, (sceneId: string) => void] {
  const [closed, setClosed] = useRemembered<string[]>('outline:closed', NO_IDS)
  const set = useMemo(() => new Set(closed), [closed])
  const toggle = useCallback((sceneId: string) => setClosed(set.has(sceneId) ? closed.filter((id) => id !== sceneId) : [...closed, sceneId]), [closed, set, setClosed])
  return [set, toggle]
}

const sceneLine = (session: ScriptsSession, scene: Scene) => {
  const place = session.entities.find((entity) => entity.id === scene.place)?.name
  return [place, scene.time].filter(Boolean).join(' · ')
}

/** The rail: logline, scenes with their shots, the World's one line per kind. */
export const Outline = memo(function Outline() {
  const { session, items, index, derived, actions } = useScripts()
  const running = useRunning()
  const [selected] = useSelectedShot()
  const openShot = useOpenShot()
  const [, setView] = useScriptsView()
  const [, setWorld] = useWorldFocus()
  const [closed, toggle] = useFolds()
  const [doomed, setDoomed] = useState<Doomed | null>(null)
  const dragging = useRef<Shot | null>(null)

  // the take of each shot that is being made now (its dot shows the run's percent)
  const renderingTakes = useMemo(() => {
    const byShot = new Map<string, string>()
    for (const item of items) if (item.kind === 'take' && item.for.shot && running(item.id)) byShot.set(item.for.shot, item.id)
    return byShot
  }, [items, running])

  // the shots whose chosen take is out of date
  const changedShots = useMemo(() => {
    const out = new Set<string>()
    for (const [id, one] of derived) {
      const take = one.shot.chosenTake ? index.byId.get(one.shot.chosenTake) : undefined
      if (take?.state === 'ready' && isStale(take, one)) out.add(id)
    }
    return out
  }, [derived, index])

  const shotsOf = useMemo(() => {
    const by = new Map<string, Shot[]>()
    for (const shot of session?.shots ?? []) by.set(shot.scene, [...by.get(shot.scene) ?? [], shot])
    return by
  }, [session?.shots])

  const addShot = useCallback((scene: string, index?: number) => { void actions.change({ type: 'shot.add', shot: { scene }, ...index === undefined ? {} : { index } }) }, [actions])
  const addScene = useCallback((index?: number) => { void actions.change({ type: 'scene.add', scene: { title: 'New scene' }, ...index === undefined ? {} : { index } }) }, [actions])
  const render = useCallback((shots: string[]) => { if (shots.length) void actions.render({ shots }) }, [actions])

  const onDragStart = useCallback((event: DragEvent<HTMLElement>, shot: Shot) => {
    dragging.current = shot
    event.dataTransfer.effectAllowed = 'move'
    event.dataTransfer.setData('text/plain', shot.id)
  }, [])
  /** Marks the row under the pointer with a line before or after it (only inside the dragged shot's own scene), on the element itself. */
  const onDragOver = useCallback((event: DragEvent<HTMLElement>, shot: Shot) => {
    const from = dragging.current
    if (!from || from.scene !== shot.scene) return
    event.preventDefault()
    const box = event.currentTarget.getBoundingClientRect()
    event.currentTarget.dataset.drop = event.clientY < box.top + box.height / 2 ? 'before' : 'after'
  }, [])
  const onDragLeave = useCallback((event: DragEvent<HTMLElement>) => { delete event.currentTarget.dataset.drop }, [])
  const onDrop = useCallback((event: DragEvent<HTMLElement>, shot: Shot) => {
    const from = dragging.current
    const side = event.currentTarget.dataset.drop
    delete event.currentTarget.dataset.drop
    dragging.current = null
    if (!from || from.scene !== shot.scene || from.id === shot.id) return
    event.preventDefault()
    // the index is the place among the scene's shots once the dragged one is out of it
    const rest = (shotsOf.get(shot.scene) ?? []).filter((one) => one.id !== from.id)
    const at = rest.findIndex((one) => one.id === shot.id)
    void actions.change({ type: 'shot.move', id: from.id, scene: shot.scene, index: side === 'after' ? at + 1 : at })
  }, [actions, shotsOf])

  if (!session) return null
  const confirmDelete = () => {
    const target = doomed
    if (!target) return
    void actions.change(target.kind === 'scene' ? { type: 'scene.remove', id: target.id } : { type: 'shot.remove', id: target.id })
  }
  // the outline's scenes still to write, under the written ones
  const toWrite = outlineEntries(session).filter((scene) => !scene.written)
  const counts: Record<EntityKind, number> = { character: 0, outfit: 0, object: 0, place: 0 }
  for (const entity of session.entities) counts[entity.kind]++

  return <div className="flex h-full min-h-0 flex-col" data-scripts="view:outline">
    <div className="shrink-0 border-b border-border/60 p-2"><Logline /><Medium /><StyleTags /></div>
    <div className="min-h-0 flex-1 overflow-y-auto p-1.5">
      <BitPlan />
      {session.scenes.length === 0
        ? <p className="px-2 py-3 text-small text-muted-foreground">No scenes yet. Add one, or ask Bit to write the script.</p>
        : null}
      {session.scenes.map((scene, sceneIndex) => {
        const shots = shotsOf.get(scene.id) ?? []
        const open = !closed.has(scene.id)
        const sceneMenu: ContextMenuItem[] = [
          { label: 'Add shot', onSelect: () => addShot(scene.id) },
          { label: 'Add scene after', onSelect: () => addScene(sceneIndex + 1) },
          { label: 'Render this scene', disabled: shots.length === 0, onSelect: () => render(shots.map((shot) => shot.id)) },
          null,
          { label: 'Delete scene', destructive: true, onSelect: () => void actions.change({ type: 'scene.remove', id: scene.id }) },
        ]
        return <section key={scene.id} className="mb-0.5" {...{ [SCRIPTS_ATTR]: scriptsTarget.scene(scene.id) }}>
          <ContextMenu items={sceneMenu}>
            <button type="button" onClick={() => toggle(scene.id)} aria-expanded={open} aria-label={`Scene ${sceneIndex + 1}, ${scene.title}. ${open ? 'Fold' : 'Open'}`}
              className="flex w-full items-start gap-1.5 rounded-md px-1.5 py-1 text-left outline-none hover:bg-accent/60 focus-visible:ring-2 focus-visible:ring-ring/50">
              <ChevronRight aria-hidden className={cn('mt-0.5 size-3.5 shrink-0 text-muted-foreground transition-transform', open && 'rotate-90')} />
              <span className="w-4 shrink-0 text-right text-[11px] font-medium text-muted-foreground tabular-nums">{sceneIndex + 1}</span>
              <span className="min-w-0 flex-1">
                <span className="block truncate text-ui font-medium">{scene.title || 'Untitled scene'}</span>
                <span className="block truncate text-[11px] text-muted-foreground">{sceneLine(session, scene) || 'No place yet'}</span>
              </span>
            </button>
          </ContextMenu>
          {open
            ? <div className="mt-0.5 ml-4 space-y-px border-l border-border/60 pl-1">
              {shots.map((shot, shotIndex) => {
                const shotDerived = derived.get(shot.id)
                const status: ShotStatus = shotDerived ? shotStatus(shotDerived, items, running) : 'blocked'
                const shotMenu: ContextMenuItem[] = [
                  { label: 'Open', onSelect: () => openShot(shot.id) },
                  { label: 'Add shot after', onSelect: () => addShot(scene.id, shotIndex + 1) },
                  { label: 'Render', onSelect: () => render([shot.id]) },
                  null,
                  { label: 'Delete shot', destructive: true, onSelect: () => void actions.change({ type: 'shot.remove', id: shot.id }) },
                ]
                return <ShotRow key={shot.id} shot={shot} number={shotDerived?.number ?? shotIndex + 1} status={status} changed={changedShots.has(shot.id)} renderingTake={renderingTakes.get(shot.id) ?? null}
                  selected={selected === shot.id} menu={shotMenu} onOpen={openShot}
                  onDragStart={onDragStart} onDragOver={onDragOver} onDragLeave={onDragLeave} onDrop={onDrop} />
              })}
              <button type="button" onClick={() => addShot(scene.id)} aria-label={`Add a shot to scene ${sceneIndex + 1}`}
                className="flex h-6 w-full items-center gap-1.5 rounded-md px-2 text-[11px] text-muted-foreground outline-none hover:bg-accent/60 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50">
                <Plus className="size-3" aria-hidden />Add shot
              </button>
            </div>
            : null}
        </section>
      })}
      {toWrite.map((scene) => <div key={scene.id} className="flex items-start gap-1.5 rounded-md px-1.5 py-1 opacity-70" data-scripts="outline-to-write"
        title={`Scene ${scene.number} of the outline, not written yet: ${scene.what}`}>
        <span aria-hidden className="size-3.5 shrink-0" />
        <span className="w-4 shrink-0 text-right text-[11px] font-medium text-muted-foreground tabular-nums">{scene.number}</span>
        <span className="min-w-0 flex-1">
          <span className="block truncate text-ui text-muted-foreground">{scene.title}<span className="ml-1.5 rounded bg-muted px-1 text-[11px]">not written</span></span>
          <span className="block truncate text-[11px] text-muted-foreground">{scene.what}</span>
        </span>
      </div>)}
      <button type="button" onClick={() => addScene()} aria-label="Add a scene"
        className="mt-1 flex h-7 w-full items-center gap-1.5 rounded-md px-2 text-small text-muted-foreground outline-none hover:bg-accent/60 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50">
        <Plus className="size-3.5" aria-hidden />Add scene
      </button>
    </div>
    <div className="flex shrink-0 flex-wrap items-center gap-x-1 gap-y-0.5 border-t border-border/60 px-2 py-1.5 text-[11px] text-muted-foreground" aria-label="The World">
      {WORLD_KINDS.map(({ kind, label }, at) => <span key={kind} className="inline-flex items-center gap-1">
        {at ? <span aria-hidden>·</span> : null}
        <button type="button" onClick={() => { setWorld({ kind, entity: null }); setView('world') }} aria-label={`${label}: ${counts[kind]}. Open in the World`}
          className="rounded px-0.5 outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50">{label} <span className="tabular-nums">{counts[kind]}</span></button>
      </span>)}
    </div>
    <ConfirmDialog open={doomed !== null} onOpenChange={(open) => { if (!open) setDoomed(null) }} destructive
      title={doomed?.kind === 'scene' ? 'Delete this scene?' : 'Delete this shot?'}
      description={doomed ? `${doomed.label} and ${doomed.kind === 'scene' ? 'its shots go' : 'its actions and lines go'}. Takes already made stay in the pool.` : undefined}
      confirmLabel="Delete" onConfirm={confirmDelete} />
  </div>
})
