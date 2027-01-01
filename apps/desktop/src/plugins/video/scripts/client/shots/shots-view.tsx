import { Clapperboard, Film, ImagePlus, Pencil, RefreshCw, Trash2 } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import type { ContextMenuItem } from '~/components/ui/context-menu'
import { EmptyState } from '~/components/ui/empty-state'
import { Tabs } from '~/components/ui/tabs'
import { plural } from '~/lib/format'
import type { ScriptsItem } from '../../contracts/types'
import { shotStatus, type DerivedShot } from '../../domain/derive'
import { nameOf } from '../../domain/state'
import { useOpenShot, useRemembered, useRunning, useScripts, useSelectedShot } from '../state/hooks'
import { SelectionBar } from './selection-bar'
import { ShotCard, type PickMods } from './shot-card'

type Size = 's' | 'm' | 'l'
const SIZES = [{ id: 's', label: 'S' }, { id: 'm', label: 'M' }, { id: 'l', label: 'L' }] as const
/** The narrowest a card may get in each size; the grid fills the width with as many as fit. */
const MIN_WIDTH: Record<Size, string> = { s: '9.5rem', m: '14rem', l: '22rem' }
const DEFAULT_SIZE: Size = 'm'
const NO_TAKES: readonly ScriptsItem[] = []

/** The board of every shot in story order, a scene at a time: pick shots, act on several at once, open one in Shot focus. */
export function ShotsView() {
  const { sessionId, session, items, index, derived, actions } = useScripts()
  const running = useRunning()
  const openShot = useOpenShot()
  const [cursor, setCursor] = useSelectedShot()
  const [stored, setSize] = useRemembered<Size>('shots.size', DEFAULT_SIZE)
  const size: Size = stored in MIN_WIDTH ? stored : DEFAULT_SIZE
  const [picked, setPicked] = useState<ReadonlySet<string>>(new Set())
  const [anchor, setAnchor] = useState<string | null>(null)
  const [deleting, setDeleting] = useState<string[] | null>(null)
  const boardRef = useRef<HTMLDivElement>(null)

  const itemById = index.byId
  const scenes = useMemo(() => (session?.scenes ?? []).map((scene) => ({
    scene,
    shots: (session?.shots ?? []).filter((shot) => shot.scene === scene.id).map((shot) => derived.get(shot.id)).filter((d): d is DerivedShot => !!d),
  })).filter((group) => group.shots.length > 0), [session, derived])
  const order = useMemo(() => scenes.flatMap((group) => group.shots.map((d) => d.shot.id)), [scenes])
  const statuses = useMemo(() => new Map([...derived].map(([id, d]) => [id, shotStatus(d, items, running)])), [derived, items, running])

  // a shot that was deleted leaves the selection
  useEffect(() => {
    setPicked((now) => {
      const kept = [...now].filter((id) => derived.has(id))
      return kept.length === now.size ? now : new Set(kept)
    })
  }, [derived])

  const pick = useCallback((shotId: string, mods: PickMods) => {
    setCursor(shotId)
    if (mods.range && anchor && order.includes(anchor)) {
      const [from, to] = [order.indexOf(anchor), order.indexOf(shotId)].sort((a, b) => a - b)
      setPicked(new Set(order.slice(from, to! + 1)))
      return
    }
    setAnchor(shotId)
    setPicked((now) => {
      if (mods.toggle) {
        const next = new Set(now)
        if (!next.delete(shotId)) next.add(shotId)
        return next
      }
      return now.size === 1 && now.has(shotId) ? now : new Set([shotId])
    })
  }, [anchor, order, setCursor])

  const chosen = useMemo(() => order.filter((id) => picked.has(id)), [order, picked])
  const renderable = (id: string) => !!derived.get(id)?.ready && statuses.get(id) !== 'rendering'
  const needsFrame = (id: string) => !derived.get(id)?.first?.item
  const counts = {
    selected: chosen.length,
    render: chosen.filter(renderable).length,
    stale: chosen.filter((id) => statuses.get(id) === 'stale' && renderable(id)).length,
    frames: chosen.filter(needsFrame).length,
  }

  const render = (ids: string[]) => { if (ids.length) void actions.render({ shots: ids }) }
  const rerunStale = (ids: string[]) => { if (ids.length) void actions.render({ shots: ids, takes: 1 }) }
  const makeFrames = (ids: string[]) => { for (const shot of ids) void actions.composeFrame({ shot, role: 'first' }) }
  const remove = async (ids: string[]) => {
    await actions.changes(ids.map((id) => ({ type: 'shot.remove' as const, id })))
    setPicked((now) => new Set([...now].filter((id) => !ids.includes(id))))
  }

  const menu = useCallback((shotId: string): ContextMenuItem[] => {
    const d = derived.get(shotId)
    const status = statuses.get(shotId)
    const canRender = !!d?.ready && status !== 'rendering'
    return [
      { label: 'Open', icon: Pencil, hint: 'Enter', onSelect: () => openShot(shotId) },
      null,
      { label: 'Render', icon: Film, disabled: !canRender || status === 'chosen', onSelect: () => render([shotId]) },
      { label: 'Re-render', icon: RefreshCw, disabled: !canRender || (status !== 'stale' && status !== 'chosen'), onSelect: () => render([shotId]) },
      { label: 'Make first frame', icon: ImagePlus, disabled: !needsFrame(shotId), onSelect: () => makeFrames([shotId]) },
      null,
      { label: 'Delete', icon: Trash2, destructive: true, onSelect: () => void remove([shotId]) },
    ]
  }, [derived, statuses, openShot])

  const columns = () => {
    const grid = boardRef.current?.querySelector<HTMLElement>('[data-grid]')
    return Math.max(1, grid ? getComputedStyle(grid).gridTemplateColumns.split(' ').length : 1)
  }
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.altKey || event.ctrlKey || event.metaKey || order.length === 0) return
    const at = cursor ? order.indexOf(cursor) : -1
    const step = event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : event.key === 'ArrowDown' ? columns() : event.key === 'ArrowUp' ? -columns() : 0
    if (step) {
      event.preventDefault()
      const next = order[Math.min(order.length - 1, Math.max(0, at < 0 ? 0 : at + step))]!
      if (event.shiftKey) pick(next, { range: true, toggle: false })
      else setCursor(next)
    } else if (event.key === 'Enter' && cursor) {
      event.preventDefault()
      openShot(cursor)
    } else if (event.key === ' ' && cursor) {
      event.preventDefault()
      pick(cursor, { range: false, toggle: true })
    } else if (event.key === 'Escape' && picked.size > 0) {
      setPicked(new Set())
    }
  }

  // the card the keyboard is on stays in view
  useEffect(() => {
    if (cursor) boardRef.current?.querySelector(`[data-shot="${CSS.escape(cursor)}"]`)?.scrollIntoView({ block: 'nearest' })
  }, [cursor])

  if (!session) return null
  if (scenes.length === 0) {
    return <div className="flex h-full items-center justify-center p-6">
      <EmptyState icon={Clapperboard} title="No shots yet">Write the story in the Script view and its shots appear here, a scene at a time.</EmptyState>
    </div>
  }

  return <div className="@container/shots flex h-full min-h-0 w-full flex-col">
    <div className="flex h-10 shrink-0 items-center gap-3 border-b border-border/60 px-3">
      <Tabs ariaLabel="Card size" variant="segmented" value={size} onChange={setSize} items={SIZES} />
      <span className="text-small text-muted-foreground tabular-nums">{plural(order.length, 'shot')}</span>
      {chosen.length > 0
        ? <SelectionBar counts={counts} onRender={() => render(chosen.filter(renderable))} onRerender={() => rerunStale(chosen.filter((id) => statuses.get(id) === 'stale' && renderable(id)))}
            onFrames={() => makeFrames(chosen.filter(needsFrame))} onDelete={() => void remove(chosen)} onClear={() => setPicked(new Set())} />
        : null}
    </div>
    <div ref={boardRef} role="listbox" aria-label="Shots" aria-multiselectable tabIndex={0} aria-activedescendant={cursor ? `shot-${cursor}` : undefined} onKeyDown={onKeyDown}
      className="min-h-0 flex-1 overflow-y-auto p-3 outline-none">
      {scenes.map(({ scene, shots }) => <section key={scene.id} aria-label={scene.title} className="mb-5 last:mb-0">
        <div className="mb-2 flex items-baseline gap-2">
          <span className="text-small font-medium tabular-nums text-muted-foreground">Scene {shots[0]!.sceneNumber}</span>
          <h3 className="truncate text-ui font-medium">{scene.title}</h3>
          {scene.place ? <span className="truncate text-small text-muted-foreground">{nameOf(session, scene.place)}</span> : null}
        </div>
        <div data-grid className="grid gap-3" style={{ gridTemplateColumns: `repeat(auto-fill, minmax(${MIN_WIDTH[size]}, 1fr))` }}>
          {shots.map((d) => <ShotCard key={d.shot.id} sessionId={sessionId} session={session} derived={d} status={statuses.get(d.shot.id) ?? 'blocked'} takes={index.takesByShot.get(d.shot.id) ?? NO_TAKES} itemById={itemById}
            selected={picked.has(d.shot.id)} current={cursor === d.shot.id} onPick={pick} onOpen={openShot} menu={menu} />)}
        </div>
      </section>)}
    </div>
    <ConfirmDialog open={deleting !== null} onOpenChange={(open) => { if (!open) setDeleting(null) }} destructive confirmLabel="Delete"
      title={deleting && deleting.length === 1 ? 'Delete this shot?' : `Delete ${deleting?.length ?? 0} shots?`}
      description="Their takes and frames go with them. This cannot be undone."
      onConfirm={() => deleting ? remove(deleting) : undefined} />
  </div>
}
