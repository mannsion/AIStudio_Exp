import { ArrowDown, ArrowUp, MessageSquareQuote, Plus, Trash2, Zap } from 'lucide-react'
import { memo, type ReactNode, useCallback, useMemo } from 'react'
import { Button } from '~/components/ui/button'
import { Combobox, type ComboboxOption } from '~/components/ui/combobox'
import { Input } from '~/components/ui/input'
import { Select } from '~/components/ui/select'
import { useDraftText } from '~/lib/hooks/use-draft'
import type { HandSide, ScriptsSession, Shot, ShotEvent, Verb } from '../../contracts/types'
import type { DerivedShot } from '../../domain/derive'
import { eventSentence, type RuleProblem } from '../../domain/state'
import { useDerived, useScripts } from '../state/hooks'

/** What each verb takes and how it reads on the page: the fields shown beside it (what, where, which hand). */
type VerbSpec = { label: string; object?: string; to?: string; hand?: boolean }

const VERBS: Record<Verb, VerbSpec> = {
  'pick-up': { label: 'Picks up', object: 'What', hand: true },
  'set-down': { label: 'Sets down', object: 'What', to: 'Where', hand: true },
  'hand-to': { label: 'Hands over', object: 'What', to: 'To whom', hand: true },
  'let-go': { label: 'Lets go of', object: 'What', hand: true },
  'touch': { label: 'Touches', object: 'What', hand: true },
  'rest-on': { label: 'Rests a hand on', object: 'What', hand: true },
  'sit': { label: 'Sits', object: 'On what', to: 'Where' },
  'stand': { label: 'Stands up' },
  'lie-down': { label: 'Lies down', object: 'On what' },
  'kneel': { label: 'Kneels', to: 'Where' },
  'crouch': { label: 'Crouches', to: 'Where' },
  'walk-to': { label: 'Walks to', to: 'Where' },
  'run-to': { label: 'Runs to', to: 'Where' },
  'stop': { label: 'Stops' },
  'turn-to': { label: 'Turns to', to: 'Toward' },
  'look-at': { label: 'Looks at', object: 'At what' },
  'put-on': { label: 'Puts on', object: 'What' },
  'take-off': { label: 'Takes off', object: 'What' },
  'open': { label: 'Opens', object: 'What' },
  'close': { label: 'Closes', object: 'What' },
  'enter': { label: 'Enters', to: 'Where' },
  'leave': { label: 'Leaves' },
  'express': { label: 'Shows a look', to: 'Which look' },
  'other': { label: 'Something else' },
}
const VERB_ORDER = Object.keys(VERBS) as Verb[]

const NONE = '__none'
const HANDS: { value: HandSide | 'both' | ''; label: string }[] = [
  { value: '', label: 'Either hand' },
  { value: 'left', label: 'Left hand' },
  { value: 'right', label: 'Right hand' },
  { value: 'both', label: 'Both hands' },
]
const KIND_GROUP = { character: 'Characters', outfit: 'Outfits', object: 'Objects', place: 'Places' } as const

/** A fresh event id; the server keeps whatever the shot holds. */
const newId = () => crypto.randomUUID()

type Options = { people: ComboboxOption[]; things: ComboboxOption[]; outfits: ComboboxOption[]; targets: ComboboxOption[] }

/** The choices an event's fields offer: who is in the scene, every entity, and the places' zones next to the entities. */
function optionsFor(session: ScriptsSession, derived: DerivedShot | null): Options {
  const present = new Set(derived?.scene.present ?? [])
  const place = session.entities.find((entity) => entity.id === derived?.scene.place)
  const entity = (id: string): ComboboxOption | null => {
    const found = session.entities.find((candidate) => candidate.id === id)
    return found ? { value: found.id, label: found.name, group: KIND_GROUP[found.kind] } : null
  }
  const people = [...present].map(entity).filter((option): option is ComboboxOption => option !== null && session.entities.find((e) => e.id === option.value)?.kind !== 'place')
  const things = session.entities.filter((candidate) => candidate.kind !== 'place').map((candidate) => ({ value: candidate.id, label: candidate.name, group: KIND_GROUP[candidate.kind] }))
  const outfits = session.entities.filter((candidate) => candidate.kind === 'outfit').map((candidate) => ({ value: candidate.id, label: candidate.name, group: KIND_GROUP[candidate.kind] }))
  const zones = (place?.zones ?? []).map((zone) => ({ value: zone.id, label: zone.name, group: place ? `In ${place.name}` : 'Zones' }))
  return { people, things, outfits, targets: [...zones, ...session.entities.map((candidate) => ({ value: candidate.id, label: candidate.name, group: KIND_GROUP[candidate.kind] }))] }
}

/** The options plus the field's current value when it is not among them (a removed entity, a few free words). */
function withCurrent(options: ComboboxOption[], value: string | null, session: ScriptsSession): ComboboxOption[] {
  if (!value || options.some((option) => option.value === value)) return options
  const entity = session.entities.find((candidate) => candidate.id === value)
  return [{ value, label: entity?.name ?? value }, ...options]
}

/** A Combobox for an optional field: "None" clears it, and typed words are kept as they are. */
function FieldPick({ label, value, options, session, onChange, custom = true }: {
  label: string; value: string | null; options: ComboboxOption[]; session: ScriptsSession; onChange: (value: string | null) => void; custom?: boolean
}) {
  const choices = useMemo(() => [{ value: NONE, label: 'None' }, ...withCurrent(options, value, session)], [options, value, session])
  return <Combobox aria-label={label} placeholder={label} value={value ?? NONE} options={choices} allowCustom={custom} className="h-7 w-36 text-small"
    onChange={(next) => onChange(next === NONE ? null : next)} />
}

function Problems({ problems }: { problems: RuleProblem[] }) {
  if (!problems.length) return null
  return <ul className="mt-1 space-y-0.5 pl-1" role="alert">
    {problems.map((problem, index) => <li key={index} className="text-small text-destructive">
      {problem.message} <span className="text-destructive/80">{problem.fix}</span>
    </li>)}
  </ul>
}

/** One event's sentence or words: edited in place, saved after a pause or on leaving the field. */
function EventText({ value, placeholder, label, onCommit }: { value: string; placeholder: string; label: string; onCommit: (text: string) => void }) {
  const draft = useDraftText(value, onCommit)
  return <Input aria-label={label} placeholder={placeholder} value={draft.value} className="h-7 text-small"
    onChange={(event) => draft.onChange(event.target.value)} onFocus={draft.onFocus} onBlur={draft.onBlur} />
}

type RowProps = {
  session: ScriptsSession
  event: ShotEvent
  index: number
  count: number
  options: Options
  problems: RuleProblem[]
  onChange: (index: number, event: ShotEvent) => void
  onMove: (index: number, by: -1 | 1) => void
  onRemove: (index: number) => void
}

const EventRow = memo(function EventRow({ session, event, index, count, options, problems, onChange, onMove, onRemove }: RowProps) {
  const controls = <div className="ml-auto flex shrink-0 items-center gap-0.5">
    <Button variant="ghost" size="icon-sm" aria-label="Move up" disabled={index === 0} onClick={() => onMove(index, -1)}><ArrowUp className="size-3.5" /></Button>
    <Button variant="ghost" size="icon-sm" aria-label="Move down" disabled={index === count - 1} onClick={() => onMove(index, 1)}><ArrowDown className="size-3.5" /></Button>
    <Button variant="ghost" size="icon-sm" aria-label="Delete" onClick={() => onRemove(index)}><Trash2 className="size-3.5" /></Button>
  </div>
  const frame = (children: ReactNode, icon: ReactNode) => <li className={`rounded-md border bg-card px-2 py-1.5 ${problems.length ? 'border-destructive/50' : 'border-border/60'}`}>
    <div className="flex flex-wrap items-center gap-1.5">{icon}{children}{controls}</div>
    <Problems problems={problems} />
  </li>

  if (event.kind === 'line') {
    const speakers = withCurrent(options.people, event.speaker, session)
    return frame(<>
      <Combobox aria-label="Speaker" placeholder="Speaker" value={event.speaker} options={speakers} className="h-7 w-32 text-small"
        onChange={(speaker) => onChange(index, { ...event, speaker })} />
      <EventText label="How it is said" placeholder="How (quietly, not looking up)" value={event.how} onCommit={(how) => onChange(index, { ...event, how })} />
      <div className="basis-full"><EventText label="Words" placeholder="What is said" value={event.text} onCommit={(text) => onChange(index, { ...event, text })} /></div>
    </>, <MessageSquareQuote className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />)
  }

  // a verb written by an older version or by hand reads as "something else" rather than breaking the row
  const spec = VERBS[event.verb] ?? VERBS.other
  const change = (patch: Partial<typeof event>) => onChange(index, { ...event, ...patch })
  const changeVerb = (verb: Verb) => {
    const next = VERBS[verb]
    change({ verb, object: next.object ? event.object : null, to: next.to ? event.to : null, hand: next.hand ? event.hand : null })
  }
  return frame(<>
    <Combobox aria-label="Who" placeholder="Who" value={event.subject} options={withCurrent(options.people, event.subject, session)} className="h-7 w-32 text-small"
      onChange={(subject) => change({ subject })} />
    <Select aria-label="Does what" value={event.verb} containerClassName="w-40" className="h-7 text-small" onChange={(e) => changeVerb(e.target.value as Verb)}>
      {VERB_ORDER.map((verb) => <option key={verb} value={verb}>{VERBS[verb].label}</option>)}
    </Select>
    {spec.object ? <FieldPick label={spec.object} value={event.object} options={event.verb === 'put-on' || event.verb === 'take-off' ? [...options.outfits, ...options.things.filter((option) => !options.outfits.some((outfit) => outfit.value === option.value))] : options.things} session={session} onChange={(object) => change({ object })} /> : null}
    {spec.to ? <FieldPick label={spec.to} value={event.to} options={options.targets} session={session} onChange={(to) => change({ to })} /> : null}
    {spec.hand ? <Select aria-label="Which hand" value={event.hand ?? ''} containerClassName="w-32" className="h-7 text-small"
      onChange={(e) => change({ hand: (e.target.value || null) as HandSide | 'both' | null })}>
      {HANDS.map((hand) => <option key={hand.value} value={hand.value}>{hand.label}</option>)}
    </Select> : null}
    <div className="basis-full">
      <EventText label="The sentence" placeholder={eventSentence(session, { ...event, text: '' })} value={event.text} onCommit={(text) => change({ text })} />
    </div>
  </>, <Zap className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />)
})

/** A shot's actions and lines in playback order, each editable in place; every change is a `shot.update` of its events. */
export function EventList({ shotId }: { shotId: string }) {
  const { session, actions } = useScripts()
  const derived = useDerived(shotId)
  const shot: Shot | undefined = session?.shots.find((candidate) => candidate.id === shotId)
  const events = shot?.events ?? []
  const options = useMemo(() => (session ? optionsFor(session, derived) : { people: [], things: [], outfits: [], targets: [] }), [session, derived])

  const save = useCallback((next: ShotEvent[]) => actions.change({ type: 'shot.update', id: shotId, patch: { events: next } }), [actions, shotId])
  const onChange = useCallback((index: number, event: ShotEvent) => { void save(events.map((old, at) => (at === index ? event : old))) }, [events, save])
  const onMove = useCallback((index: number, by: -1 | 1) => {
    const next = [...events]
    const [moved] = next.splice(index, 1)
    next.splice(index + by, 0, moved)
    void save(next)
  }, [events, save])
  const onRemove = useCallback((index: number) => { void save(events.filter((_, at) => at !== index)) }, [events, save])

  if (!session || !shot) return null
  const first = options.people[0]?.value ?? ''
  const addAction = () => void save([...events, { kind: 'action', id: newId(), subject: first, verb: 'stand', object: null, to: null, hand: null, text: '', changes: null }])
  const addLine = () => void save([...events, { kind: 'line', id: newId(), speaker: first, text: '', how: '' }])

  return <section aria-label="Actions and lines" className="space-y-2">
    {events.length
      ? <ul className="space-y-1.5">
        {events.map((event, index) => <EventRow key={event.id} session={session} event={event} index={index} count={events.length} options={options}
          problems={derived?.problems.filter((problem) => problem.event === event.id) ?? []} onChange={onChange} onMove={onMove} onRemove={onRemove} />)}
      </ul>
      : <p className="rounded-md border border-dashed border-border px-3 py-2 text-small text-muted-foreground">Nothing happens in this shot yet. Add an action or a line.</p>}
    <div className="flex gap-2">
      <Button variant="outline" size="sm" onClick={addAction}><Plus className="size-3.5" />Add action</Button>
      <Button variant="outline" size="sm" onClick={addLine}><Plus className="size-3.5" />Add line</Button>
    </div>
  </section>
}
