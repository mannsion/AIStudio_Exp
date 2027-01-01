import * as v from 'valibot'
import { sexOf } from '../../domain/derive'
import { uuidv7 } from '~/lib/ids'
import type { AgentToolResult } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import { appearanceNamed, entityNamed, given, isClothing, key, kindOf, problemsOf, sceneIds, Teach, worldWords } from './handles'
import { kit } from './kit'
import type { Entity, ScriptsChange, ScriptsSession } from '../../contracts/types'

/**
 * The World toolset (agent doc toolsets/video-scripts-world): characters, objects and places with their cards, appearances
 * (outfits and states) and a place's zones. Entities are named by their exact World name. `add_entity` takes one entity or
 * several, each on its own batch (one that fails never loses the others); a name the World has already is updated, never
 * refused, and a zone a place has is updated, never added twice. Fields that do not fit the kind (an age or voice on a
 * non-character, zones on a non-place) are dropped with a note. A change the domain refuses answers with its own sentence.
 */

export function registerWorld(context: ToolsetContext) {
  const { tool, record, apply, load, schema } = kit(context, 'video-scripts-world')
  const { reqName, name, text } = schema
  const coordinate = v.optional(v.pipe(v.number(), v.minValue(0), v.maxValue(1000)))
  const zoneInput = v.union([reqName, v.strictObject({ name: reqName, description: schema.text, x: coordinate, y: coordinate })])
  const entityInput = v.strictObject({ kind: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(60))), name: reqName, card: schema.text, voice: schema.text, age: schema.age, tags: schema.tags, zones: v.optional(v.array(zoneInput)) })
  type ZoneIn = v.InferOutput<typeof zoneInput>
  const zoneFields = (zone: ZoneIn): { name: string; description?: string; x?: number; y?: number } => typeof zone === 'string' ? { name: zone } : zone

  /** The changes that put zones into a place: a zone it has (same name, any case) is updated with what is given, else added. */
  const zoneChanges = (place: { id: string; zones: readonly { id: string; name: string }[] }, zones: readonly ZoneIn[], notes: string[]): ScriptsChange[] => {
    const seen = new Map(place.zones.map((zone) => [key(zone.name), zone.id]))
    const changes: ScriptsChange[] = []
    for (const input of zones) {
      const zone = zoneFields(input)
      const patch = given({ description: zone.description, x: zone.x, y: zone.y })
      const known = seen.get(key(zone.name))
      if (known) {
        if (Object.keys(patch).length) changes.push({ type: 'zone.update', place: place.id, id: known, patch })
        notes.push(`${zone.name} is a zone of the place already: kept${Object.keys(patch).length ? ' and updated' : ''}.`)
        continue
      }
      const id = uuidv7()
      seen.set(key(zone.name), id)
      changes.push({ type: 'zone.add', place: place.id, zone: { id, name: zone.name.trim(), description: patch.description ?? '', ...given({ x: patch.x, y: patch.y }) } })
      // a zone's description places the people a scene drawing puts at it ("against the back wall, staff stand behind it")
      if (!patch.description?.trim()) notes.push(`The zone "${zone.name.trim()}" has no description: say in a few words where it is in the place and how people use it, add_zone(place="...", name="${zone.name.trim()}", description="...").`)
    }
    return changes
  }

  tool({
    name: 'add_entity', input: v.strictObject({ kind: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(60))), name: v.optional(name), card: schema.text, voice: schema.text, age: schema.age, tags: schema.tags, zones: v.optional(v.array(zoneInput)), entities: v.optional(v.array(entityInput)) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'add_entity(kind="character", name="June", card="A woman in her thirties.", age=34, voice="Low and warm.")'
      const { entities: more, ...own } = data
      const list = [...own.name ? [{ ...own, name: own.name }] : [], ...more ?? []]
      if (!list.length) throw new Teach('Give the entity\'s name (or a list in entities).', example)
      const notes: string[] = []
      const added: string[] = []
      const kept: string[] = []
      const notAdded: { name: string; error: string }[] = []
      let session: ScriptsSession = (await load()).session
      let next: string | undefined
      for (const item of list) {
        const mine: string[] = []
        const existing: Entity | undefined = session.entities.find((one) => key(one.name) === key(item.name))
        try {
          const wanted = item.kind ? kindOf(item.kind) : null
          if (item.kind && !wanted && !existing) mine.push(`"${item.kind}" is not a kind of the World (character, outfit, object, place).`)
          const kind = existing?.kind ?? wanted ?? (item.age != null || item.voice ? 'character' : 'object')
          if (existing && wanted && wanted !== existing.kind) mine.push(`${existing.name} is a ${existing.kind} in the World already: its kind stays.`)
          if (!existing && !wanted) mine.push(`Read ${item.name} as ${kind === 'character' ? 'a character' : 'an object'}.`)
          if (item.age != null && kind !== 'character') mine.push(`${item.name} is a ${kind}: only a character has an age (dropped).`)
          if (item.voice && kind !== 'character') mine.push(`${item.name} is a ${kind}: only a character has a voice (dropped).`)
          if (item.zones?.length && kind !== 'place') mine.push(`${item.name} is a ${kind}: only a place has zones (ignored).`)
          // a card that never says man or woman leaves every picture and take calling them "the person"
          const card = item.card ?? existing?.card ?? ''
          if (kind === 'character' && card.trim() && sexOf({ card }) === 'person') mine.push(`${item.name}'s card never says man or woman (boy, girl), so pictures and takes call them "the person": say it in the card's first words.`)
          const fields = given({ card: item.card, voice: kind === 'character' ? item.voice : undefined, age: kind === 'character' ? item.age : undefined, tags: item.tags })
          const zones = kind === 'place' ? item.zones ?? [] : []
          const changes: ScriptsChange[] = []
          let id: string
          if (existing) {
            id = existing.id
            if (Object.keys(fields).length) changes.push({ type: 'entity.update', id, patch: fields })
          } else {
            id = uuidv7()
            changes.push({ type: 'entity.add', entity: { id, kind, name: item.name.trim(), card: item.card ?? '', ...fields.voice ? { voice: fields.voice } : {}, ...fields.age !== undefined ? { age: fields.age } : {}, ...fields.tags ? { tags: fields.tags } : {} } })
          }
          if (zones.length) changes.push(...zoneChanges({ id, zones: existing?.zones ?? [] }, zones, mine))
          session = await apply(changes, example)
          ;(existing ? kept : added).push(existing?.name ?? item.name.trim())
          if (!existing && kind === 'place' && !zones.length) next ??= `add_zone(place="${item.name.trim()}", name="...")`
          notes.push(...mine)
        } catch (error) {
          notAdded.push({ name: item.name, error: error instanceof Error ? error.message : String(error) })
        }
      }
      if (!added.length && !kept.length) return { output: { ok: false, error: notAdded.map((one) => `${one.name}: ${one.error}`).join(' '), not_added: notAdded, ...notes.length ? { notes } : {}, fix: example } }
      record('add_entity', `Added ${added.join(', ') || 'none'}${kept.length ? `; updated ${kept.join(', ')}` : ''}`)
      const brief = `${added.length ? `Added ${added.join(', ')}.` : ''}${kept.length ? ` Updated ${kept.join(', ')} (already in the World).` : ''}${notAdded.length ? ` ${notAdded.length} not added.` : ''}`.trim()
      return {
        output: {
          ok: true, added, ...kept.length ? { kept } : {}, ...notAdded.length ? { not_added: notAdded } : {}, ...notes.length ? { notes } : {},
          world: worldWords(session.entities), brief, ...next ? { next } : {},
        },
      }
    },
  })

  tool({
    name: 'set_entity', input: v.strictObject({ entity: reqName, name, card: schema.text, voice: schema.text, age: schema.age, tags: schema.tags }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'set_entity(entity="June", card="...")'
      const { session } = await load()
      const found = entityNamed(session, data.entity, undefined, example)
      const notes: string[] = []
      if (data.age != null && found.kind !== 'character') notes.push(`${found.name} is a ${found.kind}: only a character has an age (dropped).`)
      if (data.voice && found.kind !== 'character') notes.push(`${found.name} is a ${found.kind}: only a character has a voice (dropped).`)
      const character = found.kind === 'character'
      const patch = given({ name: data.name, card: data.card, voice: character ? data.voice : undefined, age: character ? data.age : undefined, tags: data.tags })
      if (!Object.keys(patch).length) return { output: { ok: true, changed: [], note: 'Nothing to change: set_entity takes name, card, voice, age or tags.', ...notes.length ? { notes } : {} } }
      await apply([{ type: 'entity.update', id: found.id, patch }], example)
      record('set_entity', `Changed ${found.name}`, Object.keys(patch).join(', '))
      return { output: { ok: true, entity: data.name ?? found.name, changed: Object.keys(patch), ...data.tags ? { tags: data.tags } : {}, ...notes.length ? { notes } : {}, brief: `Changed ${found.name}'s ${Object.keys(patch).join(', ')}.` } }
    },
  })

  tool({
    name: 'remove_entity', input: v.strictObject({ entity: reqName }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'remove_entity(entity="Old cup")'
      const { session } = await load()
      const found = entityNamed(session, data.entity, undefined, example)
      const next = await apply([{ type: 'entity.remove', id: found.id }], example)
      const problems = problemsOf(next)
      record('remove_entity', `Removed ${found.name}`)
      return { output: { ok: true, done: problems.errors === 0, removed: found.name, brief: `Removed ${found.name}.`, ...problems.list.length ? { problems: problems.list, ...problems.more ? { more_problems: problems.more } : {} } : {} } }
    },
  })

  tool({
    name: 'add_appearance', input: v.strictObject({ entity: reqName, label: reqName, description: text, scenes: schema.refs, tags: schema.tags }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'add_appearance(entity="June", label="Green coat", description="She wears a long green coat.")'
      const { session } = await load()
      const found = entityNamed(session, data.entity, undefined, example)
      const scenes = sceneIds(session, data.scenes, example)
      // clothes are an outfit of their own, never a character's look: worn over the bare references and taken off on screen
      if (found.kind === 'character' && isClothing(data.label)) {
        const existing = session.entities.find((one) => key(one.name) === key(data.label))
        if (existing && existing.kind !== 'outfit') throw new Teach(`"${data.label}" is a ${existing.kind} in the World already.`, example)
        if (!existing) await apply([{ type: 'entity.add', entity: { id: uuidv7(), kind: 'outfit', name: data.label.trim(), card: data.description?.trim() || data.label.trim() } }], example)
        record('add_appearance', `Added the outfit ${data.label}`)
        return {
          output: {
            ok: true, outfit: data.label.trim(), brief: `"${data.label}" is clothes, so it is an outfit of its own${existing ? ' (it was already)' : ''}, not a look of ${found.name}.`,
            next: `Dress ${found.name} in it with set_start(scene=..., entity="${found.name}", wearing=[...]); take it off on screen with take-off (object "${data.label.trim()}").`,
          },
        }
      }
      await apply([{ type: 'appearance.add', entity: found.id, appearance: { id: uuidv7(), label: data.label, description: data.description ?? '', ...scenes ? { scenes } : {}, ...data.tags ? { tags: data.tags } : {} } }], example)
      record('add_appearance', `Added ${found.name}: ${data.label}`)
      return { output: { ok: true, entity: found.name, appearance: data.label, ...data.tags ? { tags: data.tags } : {}, brief: `Added ${found.name}'s "${data.label}".`, next: `draw(entity="${found.name}", appearance="${data.label}")` } }
    },
  })

  tool({
    name: 'set_appearance', input: v.strictObject({ entity: reqName, appearance: schema.ref, label: name, description: schema.text, scenes: schema.refs, tags: schema.tags }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'set_appearance(entity="June", appearance="Green coat", scenes=[2])'
      const { session } = await load()
      const found = entityNamed(session, data.entity, undefined, example)
      const look = appearanceNamed(found, data.appearance, example)
      const patch = given({ label: data.label, description: data.description, scenes: sceneIds(session, data.scenes, example), tags: data.tags })
      await apply([{ type: 'appearance.update', entity: found.id, id: look.id, patch }], example)
      record('set_appearance', `Changed ${found.name}: ${look.label}`)
      return { output: { ok: true, entity: found.name, appearance: data.label ?? look.label, changed: Object.keys(patch), ...data.tags ? { tags: data.tags } : {}, brief: `Changed ${found.name}'s "${look.label}".` } }
    },
  })

  tool({
    name: 'add_zone', input: v.strictObject({ place: reqName, name: reqName, description: text, x: coordinate, y: coordinate }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'add_zone(place="Booth", name="The window seat", description="The seat by the window.")'
      const { session } = await load()
      const place = entityNamed(session, data.place, ['place'], example)
      const notes: string[] = []
      const changes = zoneChanges(place, [{ name: data.name, description: data.description, x: data.x, y: data.y }], notes)
      const kept = place.zones.some((zone) => key(zone.name) === key(data.name))
      await apply(changes, example)
      record('add_zone', `${kept ? 'Kept' : 'Added'} zone ${data.name} in ${place.name}`)
      return { output: { ok: true, place: place.name, zone: data.name, ...notes.length ? { note: notes.join(' ') } : {}, brief: kept ? `${place.name} has the zone "${data.name}" already.` : `Added the zone "${data.name}" to ${place.name}.` } }
    },
  })
}
