import { Plus, Trash2 } from 'lucide-react'
import { memo } from 'react'
import { Button } from '~/components/ui/button'
import { NumberBox } from '~/components/ui/number-input'
import { useDraftText } from '~/lib/hooks/use-draft'
import type { Entity, Zone } from '../../contracts/types'
import { useScripts } from '../state/hooks'

const FIELD = 'h-7 min-w-0 rounded-md border border-input bg-background px-2 text-small outline-none placeholder:text-muted-foreground focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/30 dark:bg-black/25'

/** A text field of a zone that saves after a pause or on blur. */
function ZoneText({ value, onCommit, ariaLabel, placeholder, className }: { value: string; onCommit: (value: string) => void; ariaLabel: string; placeholder: string; className: string }) {
  const draft = useDraftText(value, onCommit)
  return <input aria-label={ariaLabel} placeholder={placeholder} value={draft.value} onChange={(event) => draft.onChange(event.target.value)}
    onFocus={draft.onFocus} onBlur={draft.onBlur} className={`${FIELD} ${className}`} />
}

const ZoneRow = memo(function ZoneRow({ place, zone }: { place: Entity; zone: Zone }) {
  const { actions } = useScripts()
  const update = (patch: Partial<Omit<Zone, 'id'>>) => actions.change({ type: 'zone.update', place: place.id, id: zone.id, patch })
  return <li className="flex flex-wrap items-center gap-2">
    <ZoneText value={zone.name} ariaLabel={`Zone name in ${place.name}`} placeholder="Name" className="w-40" onCommit={(name) => { if (name.trim()) void update({ name: name.trim() }) }} />
    <ZoneText value={zone.description} ariaLabel={`Description of ${zone.name}`} placeholder="What is there" className="min-w-48 flex-1" onCommit={(description) => void update({ description })} />
    <label className="flex items-center gap-1 text-[11px] text-muted-foreground">Across
      <NumberBox value={zone.x} min={0} max={1000} step={10} integer ariaLabel={`${zone.name} across the frame, 0 to 1000`} className="w-16" onCommit={(x) => void update({ x })} />
    </label>
    <label className="flex items-center gap-1 text-[11px] text-muted-foreground">Down
      <NumberBox value={zone.y} min={0} max={1000} step={10} integer ariaLabel={`${zone.name} down the frame, 0 to 1000`} className="w-16" onCommit={(y) => void update({ y })} />
    </label>
    <Button size="icon-sm" variant="ghost" aria-label={`Remove zone ${zone.name}`} onClick={() => void actions.change({ type: 'zone.remove', place: place.id, id: zone.id })}><Trash2 className="size-3.5" /></Button>
  </li>
})

/** The parts of a place where people and things can be: name, what is there, and where it sits in the frame (thousandths). */
export function Zones({ place }: { place: Entity }) {
  const { actions } = useScripts()
  const add = () => {
    const zones = place.zones ?? []
    let n = zones.length + 1
    while (zones.some((zone) => zone.name.toLowerCase() === `zone ${n}`)) n++
    return actions.change({ type: 'zone.add', place: place.id, zone: { name: `Zone ${n}` } })
  }
  return <section aria-label={`Zones of ${place.name}`} className="space-y-2">
    <div className="flex items-center gap-2">
      <h3 className="text-ui font-medium">Zones</h3>
      <span className="text-[11px] text-muted-foreground">Where people and things can be; across and down are thousandths of the frame from the main camera side.</span>
    </div>
    {place.zones?.length
      ? <ul className="space-y-1.5">{place.zones.map((zone) => <ZoneRow key={zone.id} place={place} zone={zone} />)}</ul>
      : <p className="text-small text-muted-foreground">No zones yet.</p>}
    <Button size="sm" variant="outline" onClick={() => void add()}><Plus className="size-3.5" />Zone</Button>
  </section>
}
