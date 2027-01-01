import * as Popover from '@radix-ui/react-popover'
import { useMemo, useRef, useState } from 'react'
import { Button } from '~/components/ui/button'
import { Combobox, type ComboboxOption } from '~/components/ui/combobox'
import { Select } from '~/components/ui/select'
import type { Entity, EntityState, HandSide, Posture, ScriptsSession, Shot, ShotEvent, Verb } from '../../contracts/types'
import type { DerivedShot } from '../../domain/derive'
import { defaultState } from '../../domain/defaults'
import { eventSentence, nameOf } from '../../domain/state'
import { useScripts } from '../state/hooks'

/** The cell being edited: which entity at which shot, and the cell's element the editor opens beside. */
export type EditTarget = { entity: string; shot: string; anchor: HTMLElement }

type VerbSpec = { verb: Verb; label: string; object: boolean; to: boolean; hand: boolean }
const VERBS: VerbSpec[] = [
  { verb: 'pick-up', label: 'picks up', object: true, to: false, hand: true },
  { verb: 'set-down', label: 'sets down', object: true, to: true, hand: true },
  { verb: 'sit', label: 'sits', object: false, to: true, hand: false },
  { verb: 'stand', label: 'stands', object: false, to: false, hand: false },
  { verb: 'walk-to', label: 'walks to', object: false, to: true, hand: false },
  { verb: 'turn-to', label: 'turns to', object: false, to: true, hand: false },
  { verb: 'look-at', label: 'looks at', object: false, to: true, hand: false },
  { verb: 'put-on', label: 'puts on', object: true, to: false, hand: false },
  { verb: 'take-off', label: 'takes off', object: true, to: false, hand: false },
  { verb: 'open', label: 'opens', object: true, to: false, hand: false },
  { verb: 'close', label: 'closes', object: true, to: false, hand: false },
  { verb: 'enter', label: 'enters', object: false, to: true, hand: false },
  { verb: 'leave', label: 'leaves', object: false, to: false, hand: false },
]
/** An object is moved by someone, so its row offers only what a person does to a thing. */
const OBJECT_VERBS: Verb[] = ['pick-up', 'set-down', 'put-on', 'take-off', 'open', 'close']
const POSTURE_CHOICES: { value: Posture; label: string }[] = [
  { value: 'standing', label: 'Standing' }, { value: 'sitting', label: 'Sitting' }, { value: 'lying', label: 'Lying' },
  { value: 'kneeling', label: 'Kneeling' }, { value: 'crouching', label: 'Crouching' }, { value: 'walking', label: 'Walking' }, { value: 'running', label: 'Running' },
]
const KIND_GROUPS = { character: 'Characters', outfit: 'Outfits', object: 'Objects', place: 'Places' } as const

const FIELD = 'flex flex-col gap-1 text-small text-muted-foreground'

function zoneOptions(session: ScriptsSession, placeId: string | null): ComboboxOption[] {
  const place = session.entities.find((entity) => entity.id === placeId)
  return (place?.zones ?? []).map((zone) => ({ value: zone.id, label: zone.name, group: place?.name }))
}

function entityOptions(session: ScriptsSession, kinds: Entity['kind'][], except: string | null): ComboboxOption[] {
  return session.entities.filter((entity) => kinds.includes(entity.kind) && entity.id !== except).map((entity) => ({ value: entity.id, label: entity.name, group: KIND_GROUPS[entity.kind] }))
}

/** The scene's start for this entity: the state it opens on, changed field by field as the user chooses. */
function StartForm({ entity, derived, session }: { entity: Entity; derived: DerivedShot; session: ScriptsSession }) {
  const { actions } = useScripts()
  const scene = derived.scene
  const current: EntityState = derived.states.start[entity.id] ?? scene.start?.[entity.id] ?? defaultState(entity)
  const hands = current.hands ?? defaultState(entity).hands
  const where = current.where ?? defaultState(entity).where
  const apply = (patch: Partial<EntityState>) => {
    const next: EntityState = { ...current, ...patch, entity: entity.id, present: true }
    const present = (scene.present ?? []).includes(entity.id) ? scene.present : [...scene.present ?? [], entity.id]
    void actions.change({ type: 'scene.update', id: scene.id, patch: { present, start: { ...scene.start, [entity.id]: next } } })
  }
  const zones = zoneOptions(session, scene.place)
  const things = entityOptions(session, ['object'], null)
  const person = entity.kind === 'character'
  const holds = (side: HandSide) => (hands[side]?.action === 'holding' ? hands[side].target ?? '' : '')
  const setHand = (side: HandSide, target: string) => apply({ hands: { ...hands, [side]: target ? { action: 'holding', target } : { action: 'free', target: null } } })
  return <div className="flex flex-col gap-2">
    <p className="text-small text-muted-foreground">Where {entity.name} is when “{scene.title}” begins.</p>
    {zones.length
      ? <label className={FIELD}>Where
        <Combobox value={where.zone ?? ''} onChange={(zone) => apply({ where: { zone: zone || null, on: where.on } })} options={[{ value: '', label: 'Nowhere in particular' }, ...zones]} placeholder="Choose a spot" aria-label={`Where ${entity.name} starts`} className="h-8" />
      </label>
      : null}
    {person
      ? <label className={FIELD}>Posture
        <Select value={current.posture} onChange={(event) => apply({ posture: event.target.value as Posture })} aria-label={`${entity.name}'s posture at the start`} className="h-8">
          {POSTURE_CHOICES.map((choice) => <option key={choice.value} value={choice.value}>{choice.label}</option>)}
        </Select>
      </label>
      : null}
    {person
      ? <div className="grid grid-cols-2 gap-2">
        {(['left', 'right'] as const).map((side) => <label key={side} className={FIELD}>{side === 'left' ? 'Left hand' : 'Right hand'}
          <Combobox value={holds(side)} onChange={(target) => setHand(side, target)} options={[{ value: '', label: 'Empty' }, ...things]} placeholder="Empty" aria-label={`${side} hand at the start`} className="h-8" />
        </label>)}
      </div>
      : null}
    {entity.appearances.length > 1
      ? <label className={FIELD}>Looks
        <Select value={current.appearance ?? entity.appearances[0]?.id ?? ''} onChange={(event) => apply({ appearance: event.target.value })} aria-label={`${entity.name}'s look at the start`} className="h-8">
          {entity.appearances.map((appearance) => <option key={appearance.id} value={appearance.id}>{appearance.label}</option>)}
        </Select>
      </label>
      : null}
    <p className="text-[11px] text-muted-foreground">Shot {derived.number} opens this scene, so this sets the scene’s start.</p>
  </div>
}

/** A new event on the shot: the user picks what happens and the sentence is written for them. */
function EventForm({ entity, shot, derived, session, onDone }: { entity: Entity; shot: Shot; derived: DerivedShot; session: ScriptsSession; onDone: () => void }) {
  const { actions } = useScripts()
  const isObject = entity.kind === 'object'
  const verbs = VERBS.filter((spec) => !isObject || OBJECT_VERBS.includes(spec.verb))
  const [verb, setVerb] = useState<Verb>(verbs[0]!.verb)
  const [object, setObject] = useState('')
  const [to, setTo] = useState('')
  const [hand, setHand] = useState<HandSide>('right')
  const [who, setWho] = useState('')
  const spec = verbs.find((candidate) => candidate.verb === verb) ?? verbs[0]!
  const subject = isObject ? who : entity.id
  const targets = useMemo(() => [...zoneOptions(session, derived.scene.place), ...entityOptions(session, ['character', 'outfit', 'object', 'place'], subject || null)], [session, derived.scene.place, subject])
  const things = useMemo(() => entityOptions(session, ['object'], null), [session])
  const people = useMemo(() => entityOptions(session, ['character'], null), [session])
  const objectId = isObject ? entity.id : object
  const ready = Boolean(subject) && (!spec.object || Boolean(objectId)) && (!spec.to || spec.verb === 'set-down' || Boolean(to))

  const add = () => {
    const draft: ShotEvent = { kind: 'action', id: crypto.randomUUID(), subject, verb, object: spec.object ? objectId : null, to: spec.to ? to || null : null, hand: spec.hand ? hand : null, text: '', changes: null }
    const event = { ...draft, text: eventSentence(session, draft) }
    void actions.change({ type: 'shot.update', id: shot.id, patch: { events: [...shot.events, event] } })
    onDone()
  }

  return <div className="flex flex-col gap-2">
    <p className="text-small text-muted-foreground">Add to shot {derived.number}{shot.name ? ` “${shot.name}”` : ''}: what happens to {entity.name}.</p>
    {isObject
      ? <label className={FIELD}>Who
        <Combobox value={who} onChange={setWho} options={people} placeholder="Choose a character" aria-label="Who does it" className="h-8" />
      </label>
      : null}
    <label className={FIELD}>What
      <Select value={verb} onChange={(event) => setVerb(event.target.value as Verb)} aria-label="What happens" className="h-8">
        {verbs.map((candidate) => <option key={candidate.verb} value={candidate.verb}>{candidate.label}</option>)}
      </Select>
    </label>
    {spec.object && !isObject
      ? <label className={FIELD}>Which thing
        <Combobox value={object} onChange={setObject} options={things} placeholder="Choose an object" aria-label="Which object" className="h-8" />
      </label>
      : null}
    {spec.to
      ? <label className={FIELD}>{spec.verb === 'set-down' ? 'Onto or into (optional)' : 'Where or whom'}
        <Combobox value={to} onChange={setTo} options={spec.verb === 'set-down' ? [{ value: '', label: 'Wherever they are' }, ...targets] : targets} placeholder="Choose" aria-label="Where or whom" className="h-8" />
      </label>
      : null}
    {spec.hand
      ? <label className={FIELD}>Hand
        <Select value={hand} onChange={(event) => setHand(event.target.value as HandSide)} aria-label="Which hand" className="h-8">
          <option value="right">Right hand</option>
          <option value="left">Left hand</option>
        </Select>
      </label>
      : null}
    <p className="min-h-4 text-[11px] text-muted-foreground">{ready ? eventSentence(session, { kind: 'action', id: 'preview', subject, verb, object: spec.object ? objectId : null, to: spec.to ? to || null : null, hand: spec.hand ? hand : null, text: '', changes: null }) : ''}</p>
    <Button size="sm" disabled={!ready} onClick={add} aria-label="Add this action to the shot">Add action</Button>
  </div>
}

/** The popover that opens beside a cell: the scene's start for a scene's first shot, a new action for any later one. */
export function CellEditor({ target, onClose }: { target: EditTarget | null; onClose: () => void }) {
  const { session, derived, actions } = useScripts()
  const anchor = useRef<HTMLElement | null>(null)
  if (target) anchor.current = target.anchor
  const shot = target ? session?.shots.find((candidate) => candidate.id === target.shot) ?? null : null
  const entity = target ? session?.entities.find((candidate) => candidate.id === target.entity) ?? null : null
  const info = shot ? derived.get(shot.id) ?? null : null
  if (!session) return null
  const first = Boolean(shot && info && session.shots.find((candidate) => candidate.scene === shot.scene) === shot)
  const inScene = Boolean(entity && info?.scene.present?.includes(entity.id))
  const addToScene = () => {
    if (!entity || !info) return
    void actions.change({ type: 'scene.update', id: info.scene.id, patch: { present: [...info.scene.present ?? [], entity.id] } })
    onClose()
  }
  return <Popover.Root open={Boolean(target && shot && entity && info)} onOpenChange={(open) => { if (!open) onClose() }}>
    <Popover.Anchor virtualRef={anchor} />
    <Popover.Portal>
      <Popover.Content
        side="bottom"
        align="start"
        sideOffset={4}
        collisionPadding={8}
        onCloseAutoFocus={(event) => { event.preventDefault(); anchor.current?.focus() }}
        aria-label="Change this cell"
        className="z-50 w-72 rounded-md border border-border bg-popover p-3 text-popover-foreground shadow-lg outline-none"
      >
        {target && shot && entity && info
          ? <div key={`${entity.id}:${shot.id}`} className="flex flex-col gap-2">
            <p className="text-ui font-medium">{entity.name} <span className="font-normal text-muted-foreground">· {nameOf(session, info.scene.place)} · shot {info.number}</span></p>
            {inScene || (first && entity.kind !== 'place')
              ? first
                ? <StartForm entity={entity} derived={info} session={session} />
                : <EventForm entity={entity} shot={shot} derived={info} session={session} onDone={onClose} />
              : <div className="flex flex-col gap-2">
                <p className="text-small text-muted-foreground">{entity.name} is not in “{info.scene.title}”.</p>
                <Button size="sm" onClick={addToScene} aria-label={`Add ${entity.name} to the scene`}>Add to scene</Button>
              </div>}
          </div>
          : null}
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}
