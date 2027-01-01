import { GitCompareArrows } from 'lucide-react'
import { EmptyState } from '~/components/ui/empty-state'
import { Segmented } from '~/components/ui/segmented'
import { useOpenShot, useRemembered, useScripts, useSelectedShot } from '../state/hooks'
import { StateGrid } from './state-grid'
import type { Zoom } from './state-cell'

const ZOOMS: { value: Zoom; label: string }[] = [{ value: 's', label: 'S' }, { value: 'm', label: 'M' }, { value: 'l', label: 'L' }]
const ZOOM_FALLBACK: Zoom = 'm'

/** Where everyone is at the end of every shot: a row per character and object, a column per shot, editable in place. */
export function TimelineView() {
  const { session, index, derived } = useScripts()
  const [stored, setZoom] = useRemembered<Zoom>('timeline-zoom', ZOOM_FALLBACK)
  const zoom: Zoom = ZOOMS.some((one) => one.value === stored) ? stored : ZOOM_FALLBACK
  const [selected, select] = useSelectedShot()
  const openShot = useOpenShot()
  if (!session) return null
  const people = session.entities.some((entity) => entity.kind === 'character' || entity.kind === 'object')
  if (!session.shots.length || !people) {
    return <div className="p-4"><EmptyState icon={GitCompareArrows} title="Nothing to follow yet">
      {people ? 'Add shots to a scene and each one will show where everyone is when it ends.' : 'Add characters or objects in World, and shots in Script, and each shot will show where everyone is when it ends.'}
    </EmptyState></div>
  }
  return <div className="flex h-full min-h-0 flex-col">
    <div className="flex items-center gap-3 border-b border-border/60 px-3 py-2">
      <p className="min-w-0 flex-1 truncate text-small text-muted-foreground">Each cell is where someone is when the shot ends. Shaded: changed in this shot (where, hands, clothes). Outfits show who wears them. Red: a rule is broken. Click a cell to change it.</p>
      <div className="w-28 shrink-0"><Segmented label="Cell size" value={zoom} options={ZOOMS} onChange={setZoom} /></div>
    </div>
    <div className="min-h-0 flex-1">
      <StateGrid session={session} items={index.byId} derived={derived} zoom={zoom} selected={selected} onSelect={select} onOpenShot={openShot} />
    </div>
  </div>
}
