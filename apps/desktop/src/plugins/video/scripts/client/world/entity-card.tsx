import { Trash2 } from 'lucide-react'
import { useMemo, useState } from 'react'
import { RoleSlot } from '~/components/studio-kit/role-slot'
import { ActionMenu } from '~/components/ui/action-menu'
import { InlineName } from '~/components/ui/inline-name'
import type { Entity } from '../../contracts/types'
import { bodyOf } from '../../domain/derive'
import { adultOf } from '../../domain/defaults'
import { itemSrc } from '../kit/media'
import { useItem, useScripts } from '../state/hooks'
import { AppearanceGrid } from './appearance-grid'
import { PicturesPanel } from './pictures-panel'
import { GrowText } from './grow-text'
import { LooksPanel } from './looks-panel'
import { Zones } from './zones'

const CARD_HINT = {
  character: 'Age, build, body, face, skin, hair, marks: what stays the same in every scene. Clothes are outfits.',
  outfit: 'The clothes: cut, fabric, colour, fit…',
  object: 'Size, material, colour, parts.',
  place: 'Layout, landmarks, light.',
} as const

const ignoreDrop = () => {}

/** A character's voice: the words that describe it, and a sample the shots speak with. */
function Voice({ entity }: { entity: Entity }) {
  const { sessionId, actions } = useScripts()
  const sample = useItem(entity.voiceItem)
  return <div className="grid gap-3 @xl:grid-cols-[1fr_14rem]">
    <div className="space-y-1">
      <span className="block text-small font-medium">Voice</span>
      <GrowText value={entity.voice} ariaLabel={`Voice of ${entity.name}`} placeholder="Age, gender, pitch, timbre, pace, accent. Leave empty for a character who does not speak."
        onCommit={(voice) => void actions.change({ type: 'entity.update', id: entity.id, patch: { voice } })} />
    </div>
    <RoleSlot label="Voice sample" accepts={['audio']} compact
      value={sample ? { id: sample.id, label: sample.label, name: sample.label, thumb: itemSrc(sessionId, sample, true) } : null}
      onDrop={ignoreDrop}
      onFiles={(files) => void actions.upload(files.slice(0, 1), { entity: entity.id, appearance: null, drawing: null, view: null, shot: null, role: null })}
      onClear={() => void actions.change({ type: 'entity.update', id: entity.id, patch: { voiceItem: null } })} />
  </div>
}

const BODY_LINE = {
  bare: 'Base references: bare (adult content is on for this script)',
  underwear: 'Base references: in plain underwear',
  dressed: 'Base references: drawn clothed (no stated adult age)',
} as const

/** A character's age in years (empty: not stated), as the story has it; it saves when the field is left. */
function AgeField({ entity }: { entity: Entity }) {
  const { actions } = useScripts()
  const [text, setText] = useState(typeof entity.age === 'number' ? String(entity.age) : '')
  const commit = () => {
    const number = Number(text)
    const age = text.trim() === '' || !Number.isFinite(number) || number < 0 ? null : Math.round(number)
    setText(age === null ? '' : String(age))
    if (age !== (entity.age ?? null)) void actions.change({ type: 'entity.update', id: entity.id, patch: { age } })
  }
  return <div className="space-y-1">
    <label className="block text-small font-medium" htmlFor={`age-${entity.id}`}>Age</label>
    <input id={`age-${entity.id}`} type="number" min={0} max={999} inputMode="numeric" value={text} placeholder="Not stated" onChange={(event) => setText(event.target.value)} onBlur={commit}
      onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur() }}
      className="h-7 w-24 rounded-md border border-input bg-background px-2 text-small outline-none placeholder:text-muted-foreground focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/30 dark:bg-black/25" />
    <p className="text-[11px] text-muted-foreground">As the story has it; it does not decide how anyone is drawn.</p>
  </div>
}

/** "June (scenes 1–2)": who wears an outfit, from every shot's start and end state, with the numbers of the scenes. */
function WornBy({ outfit }: { outfit: Entity }) {
  const { session, derived } = useScripts()
  const line = useMemo(() => {
    if (!session) return ''
    const sceneNumber = new Map(session.scenes.map((scene, index) => [scene.id, index + 1]))
    const wearers = new Map<string, Set<number>>()
    for (const info of derived.values()) {
      const number = sceneNumber.get(info.scene.id)
      if (!number) continue
      for (const snapshot of [info.states.start, info.states.end]) {
        for (const [id, state] of Object.entries(snapshot)) {
          if (state.wearing?.includes(outfit.id)) wearers.set(id, (wearers.get(id) ?? new Set<number>()).add(number))
        }
      }
    }
    const range = (numbers: number[]) => {
      const parts: string[] = []
      for (let i = 0; i < numbers.length; i++) {
        let j = i
        while (numbers[j + 1] === numbers[j]! + 1) j++
        parts.push(j > i ? `${numbers[i]}–${numbers[j]}` : String(numbers[i]))
        i = j
      }
      return parts.join(', ')
    }
    const parts = [...wearers].map(([id, scenes]) => {
      const list = [...scenes].sort((a, b) => a - b)
      return `${session.entities.find((one) => one.id === id)?.name ?? 'Someone'} (${list.length > 1 || list[0] === undefined ? 'scenes' : 'scene'} ${range(list)})`
    })
    return parts.length ? `Worn by: ${parts.join(', ')}` : 'Worn by: nobody yet'
  }, [session, derived, outfit.id])
  return <p className="text-[11px] text-muted-foreground">{line}</p>
}

/** The chosen entity: its name and card as page text, a voice for characters, its appearances, and a place's zones. */
export function EntityCard({ entity }: { entity: Entity }) {
  const { session, view, actions } = useScripts()
  if (!session) return null
  return <div className="space-y-5">
    <div className="flex items-center gap-2" data-entity-name>
      <InlineName value={entity.name} ariaLabel="Name" className="text-base font-semibold"
        validate={(name) => session.entities.some((other) => other.id !== entity.id && other.name.toLowerCase() === name.toLowerCase()) ? 'Another entry has this name.' : null}
        onRename={(name) => actions.change({ type: 'entity.update', id: entity.id, patch: { name } })} />
      <ActionMenu label={`${entity.name} menu`} className="ml-auto" items={[{ label: `Remove ${entity.kind}`, icon: Trash2, destructive: true, onSelect: () => void actions.change({ type: 'entity.remove', id: entity.id }) }]} />
    </div>
    <div className="space-y-1">
      <span className="block text-small font-medium">Card</span>
      <GrowText value={entity.card} ariaLabel={`Card of ${entity.name}`} placeholder={CARD_HINT[entity.kind]} minRows={3}
        onCommit={(card) => void actions.change({ type: 'entity.update', id: entity.id, patch: { card } })} />
    </div>
    <div className="space-y-1">
      <span className="block text-small font-medium">Tags</span>
      <GrowText value={entity.tags ?? ''} ariaLabel={`Tags of ${entity.name}`} placeholder="1girl, long hair, …" minRows={1} className="text-small"
        onCommit={(tags) => void actions.change({ type: 'entity.update', id: entity.id, patch: { tags } })} />
      <p className="text-[11px] text-muted-foreground">Danbooru tags for tag-prompted engines (Illustrious, NoobAI, Pony): 1girl, long hair, …</p>
    </div>
    {entity.kind === 'character' ? <AgeField entity={entity} /> : null}
    {entity.kind === 'character' ? <Voice entity={entity} /> : null}
    {entity.kind === 'character' ? <p className="text-[11px] text-muted-foreground">{BODY_LINE[bodyOf(entity, adultOf(session, view?.adultContent === true)) ?? 'dressed']}</p> : null}
    {entity.kind === 'outfit' ? <WornBy outfit={entity} /> : null}
    <AppearanceGrid entity={entity} />
    {entity.kind === 'character' ? <LooksPanel entity={entity} /> : null}
    <PicturesPanel entity={entity} />
    {entity.kind === 'place' ? <Zones place={entity} /> : null}
  </div>
}
