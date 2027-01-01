import * as v from 'valibot'
import type { AgentToolResult } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import { clothesProblems, contextProblems, fitSeconds, pacingProblems, placeProblems, shotTime, soundProblems } from '../../domain/derive'
import { plausibilityProblems } from '../../domain/plausibility'
import { scriptStates, stateSentences } from '../../domain/state'
import type { ScriptsChange, ShotEvent } from '../../contracts/types'
import { cameraOf, eventsOf, given, problemsOf, sceneNamed, shotChangeOf, shotNamed, shotsInOrder, startOf, Teach, worldOf } from './handles'
import type { EventInput, ShotInput, StartInput } from './handles'
import { kit, withinCard } from './kit'
import { installedPictureLoras, installedVideoLoras, loraChoices, LORA_RANGE, pictureLoraEngine } from './loras'

/**
 * The shots toolset (agent doc toolsets/video-scripts-shots): a shot's events and lines in order, its camera, length and model, and
 * a scene's start state. Names in events and starts are resolved to ids here; an impossible event is answered with the rule it
 * breaks and its fix.
 */

export function registerShots(context: ToolsetContext) {
  const { tool, record, apply, load, schema } = kit(context, 'video-scripts-shots')
  const { name } = schema
  /** A LoRA by name (strength 0.8 when not given); an empty list clears the shot's LoRAs of that kind. */
  const loras = v.optional(v.array(v.strictObject({ name: schema.reqName, strength: v.optional(v.pipe(v.number(), v.minValue(LORA_RANGE.min), v.maxValue(LORA_RANGE.max))) })))

  /**
   * The answer after a shot changed: its number, its seconds and what its events take in real time (`fills`), its rule problems (each
   * with its fix) and whether it is clear.
   */
  const after = (next: Awaited<ReturnType<typeof apply>>, shotId: string, brief: string) => {
    const entry = shotsInOrder(next).find((one) => one.shot.id === shotId)!
    // its rule problems, whether it plays in real time and whether its clothes come off as its words say (else it is not done)
    const pacing = [...pacingProblems(next), ...clothesProblems(next)].filter((problem) => problem.shot === shotId)
    const problems = problemsOf(next, (problem) => problem.shot === shotId, 12, [...pacing, ...contextProblems(next), ...placeProblems(next), ...soundProblems(next), ...plausibilityProblems(next)])
    return {
      ok: true, done: problems.errors === 0 && !pacing.length, shot: entry.number, name: entry.shot.name, seconds: entry.shot.seconds, fills: shotTime(entry.shot.events).seconds, brief,
      ...problems.list.length ? { problems: problems.list } : {},
    }
  }

  /** A new shot given no length runs what its events take in real time (within the card). */
  const fitted = async (change: ScriptsChange, given: number | undefined): Promise<ScriptsChange> => {
    if (given !== undefined || change.type !== 'shot.add' || !change.shot.events?.length) return change
    return { ...change, shot: { ...change.shot, seconds: (await withinCard(fitSeconds(change.shot.events as ShotEvent[]))).seconds } }
  }

  /** A failed item's reason in plain words, with its fix when it has one. */
  const reasonOf = (error: unknown) => error instanceof Teach ? `${error.message} ${error.fix}` : error instanceof Error ? error.message : String(error)
  const shotFields = v.strictObject({ name, seconds: schema.seconds, camera: schema.camera, continues: schema.flag, fresh: schema.flag, sound: schema.text, events: schema.optEvents })

  tool({
    name: 'add_shot', input: v.strictObject({ scene: schema.optRef, after: schema.optRef, before: schema.optRef, ...shotFields.entries, shots: v.optional(v.array(shotFields)) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'add_shot(scene=1, shots=[{seconds:5, events:[{subject:"June", verb:"sit", text:"June sits down."}]}])'
      const { session } = await load()
      const notes: string[] = []
      // the scene: the one named, else the scene of the shot it goes after (or before), else the script's last scene
      const previous = data.after !== undefined ? shotNamed(session, data.after, example) : null
      const following = previous === null && data.before !== undefined ? shotNamed(session, data.before, example) : null
      let scene
      if (data.scene !== undefined) scene = sceneNamed(session, data.scene, example).scene
      else if (previous) scene = previous.scene
      else if (following) scene = following.scene
      else if (session.scenes.length) scene = session.scenes[session.scenes.length - 1]
      else throw new Teach('Add a scene first: add_scene(...)', 'add_scene(title="The kitchen", place="The kitchen")')
      let index: number | undefined
      const anchor = previous ?? following
      if (anchor) {
        if (anchor.scene.id === scene.id) index = previous ? anchor.inScene + 1 : anchor.inScene
        else notes.push(`Shot ${anchor.number} is in scene ${anchor.sceneNumber}, not in "${scene.title}": the shots go at the end of "${scene.title}".`)
      }
      const inputs: ShotInput[] = (data.shots ?? [{ name: data.name, seconds: data.seconds, camera: data.camera, continues: data.continues, fresh: data.fresh, sound: data.sound, events: data.events }]) as ShotInput[]
      let current = session
      const added: string[] = []
      const failed: { index: number; error: string }[] = []
      for (const [at, input] of inputs.entries()) {
        try {
          const card = await withinCard(input.seconds)
          if (card.note) notes.push(card.note)
          const world = worldOf(current, { create: true })
          const change = await fitted(shotChangeOf(world, { id: scene.id, place: scene.place }, { ...input, seconds: card.seconds }, example, index), input.seconds)
          current = await apply([...world.creations(), change], example)
          notes.push(...world.notes())
          added.push((change as Extract<ScriptsChange, { type: 'shot.add' }>).shot.id ?? '')
          if (index !== undefined) index += 1
        } catch (error) {
          failed.push({ index: at + 1, error: reasonOf(error) })
        }
      }
      if (!added.length) {
        return { output: { ok: false, error: failed.map((one) => `Shot ${one.index}: ${one.error}`).join(' '), fix: `Fix what the error names and send the shots again: ${example}`, not_added: failed, ...notes.length ? { notes } : {} } }
      }
      const order = shotsInOrder(current)
      const shots = added.map((id) => {
        const answer = after(current, id, '')
        const entry = order.find((one) => one.shot.id === id)!
        return {
          shot: answer.shot, seconds: answer.seconds, fills: answer.fills, events: entry.shot.events.length,
          ends: stateSentences(current, scriptStates(current).get(id)!.end), done: answer.done, ...answer.problems ? { problems: answer.problems } : {},
        }
      })
      const numbers = shots.map((one) => one.shot)
      // a shot with no events has nothing for its picture or take to show: it is not done until what happens in it is written
      const empty = shots.filter((one) => one.events === 0).map((one) => one.shot)
      if (empty.length) notes.push(`${empty.length > 1 ? `Shots ${empty.join(', ')} have` : `Shot ${empty[0]} has`} nothing happening yet: write what happens in each with set_events(shot=N, events=[...]) (an action: subject, verb, text; a line: speaker, say, how) before the next shots.`)
      const done = shots.every((one) => one.done) && !empty.length
      record('add_shot', numbers.length > 1 ? `Added shots ${numbers[0]}–${numbers[numbers.length - 1]}` : `Added shot ${numbers[0]}`, data.name ?? null)
      const sceneNumber = current.scenes.findIndex((one) => one.id === scene.id) + 1
      return {
        output: {
          ok: true, added: numbers,
          shots: shots.map(({ done: _done, ...rest }) => rest),
          now: shots[shots.length - 1].ends,
          ...notes.length ? { notes } : {}, ...failed.length ? { not_added: failed } : {},
          done, brief: `Added ${numbers.length > 1 ? `shots ${numbers[0]}–${numbers[numbers.length - 1]}` : `shot ${numbers[0]}`} to scene ${sceneNumber}.`,
        },
      }
    },
  })

  tool({
    name: 'set_shot', input: v.strictObject({ shot: schema.ref, name, seconds: schema.seconds, camera: schema.camera, model: v.optional(v.picklist(['auto', 'references', 'frames'])), continues: schema.flag, fresh: schema.flag, sound: schema.text, picture_loras: loras, video_loras: loras }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'set_shot(shot=2, seconds=8)'
      const card = await withinCard(data.seconds)
      const { session } = await load()
      const entry = shotNamed(session, data.shot, example)
      const lorasExample = 'set_shot(shot=2, picture_loras=[{name:"B!G BODY", strength:0.9}], video_loras=[{name:"Blowjob"}])'
      const patch = given({
        name: data.name, seconds: card.seconds, model: data.model, continues: data.continues, fresh: data.fresh, sound: data.sound,
        pictureLoras: data.picture_loras ? loraChoices(await installedPictureLoras(pictureLoraEngine(session)), data.picture_loras, 'picture', lorasExample) : undefined,
        videoLoras: data.video_loras ? loraChoices(await installedVideoLoras(), data.video_loras, 'video', lorasExample) : undefined,
        camera: data.camera ? cameraOf(worldOf(session), entry.shot.camera, data.camera, example) : undefined,
      })
      if (!Object.keys(patch).length) {
        return { output: { ok: true, changed: [], note: 'Nothing to change: set_shot takes name, seconds, camera, model, continues, fresh, sound, picture_loras or video_loras. What happens in the shot is set_events(shot, events); how a scene starts is set_start.' } }
      }
      const next = await apply([{ type: 'shot.update', id: entry.shot.id, patch }], example)
      record('set_shot', `Changed shot ${entry.number}`, Object.keys(patch).join(', '))
      const answer = after(next, entry.shot.id, `Changed shot ${entry.number}'s ${Object.keys(patch).join(', ')}.`)
      return { output: card.note ? { ...answer, notes: [card.note] } : answer }
    },
  })

  tool({
    name: 'set_events', input: v.strictObject({ shot: schema.ref, events: schema.events, append: schema.flag }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'set_events(shot=2, events=[{subject:"June", verb:"stand"}])'
      const { session } = await load()
      const entry = shotNamed(session, data.shot, example)
      const world = worldOf(session, { create: true })
      const made = eventsOf(world, entry.scene.place, data.events as EventInput[], example)
      const events = data.append ? [...entry.shot.events, ...made] : made
      const next = await apply([...world.creations(), { type: 'shot.update', id: entry.shot.id, patch: { events } }], example)
      const ends = stateSentences(next, scriptStates(next).get(entry.shot.id)?.end ?? {})
      const notes = world.notes()
      record('set_events', data.append ? `Added events to shot ${entry.number}` : `Set the events of shot ${entry.number}`, `${made.length} events`)
      return { output: { ...after(next, entry.shot.id, `Shot ${entry.number} has ${events.length} events.`), ends, ...notes.length ? { notes } : {} } }
    },
  })

  tool({
    name: 'remove_shot', input: v.strictObject({ shot: schema.ref, merge: schema.flag }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'remove_shot(shot=4)'
      const { session, items } = await load()
      const entry = shotNamed(session, data.shot, example)
      const takes = items.filter((item) => item.kind === 'take' && item.for.shot === entry.shot.id).length
      if (data.merge) {
        // packing: its events go on after the shot before it, one take as long as both take in real time, the sounds joined
        const into = shotsInOrder(session).find((one) => one.scene.id === entry.scene.id && one.inScene === entry.inScene - 1)
        if (!into) throw new Teach(`Shot ${entry.number} opens its scene: there is no shot before it to fold it into.`, `remove_shot(shot=${entry.number + 1}, merge=true)`)
        const events = [...into.shot.events, ...entry.shot.events]
        const sound = [into.shot.sound?.trim(), entry.shot.sound?.trim()].filter(Boolean).join(' ')
        const card = await withinCard(fitSeconds(events))
        const next = await apply([
          { type: 'shot.update', id: into.shot.id, patch: { events, seconds: card.seconds, ...sound ? { sound } : {} } },
          { type: 'shot.remove', id: entry.shot.id },
        ], example)
        record('remove_shot', `Folded shot ${entry.number} into shot ${into.number}`, entry.shot.name || null)
        const answer = after(next, into.shot.id, `Folded shot ${entry.number} into shot ${into.number}, one take of ${card.seconds} s; the shots after it move up one.`)
        const ends = stateSentences(next, scriptStates(next).get(into.shot.id)?.end ?? {})
        return { output: { ...answer, merged: entry.number, into: into.number, ends, takes_left_behind: takes, ...card.note ? { notes: [card.note] } : {} } }
      }
      await apply([{ type: 'shot.remove', id: entry.shot.id }], example)
      record('remove_shot', `Removed shot ${entry.number}`, entry.shot.name || null)
      return { output: { ok: true, removed: entry.number, takes_left_behind: takes, brief: `Removed shot ${entry.number}; the shots after it move up one.` } }
    },
  })

  tool({
    name: 'set_prop',
    input: v.strictObject({ scene: schema.ref, entity: schema.reqName, wetness: schema.wetness, prop: schema.prop }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'set_prop(scene=1, entity="Theo\'s paper coffee cup", prop={contents:"half", hot:true})'
      const { session } = await load()
      const found = sceneNamed(session, data.scene, example)
      const world = worldOf(session, { create: true })
      const who = world.entity(data.entity, undefined, example)
      if (who.kind === 'character' && data.prop !== undefined) throw new Teach('A character has wetness, not a prop state. Set prop on an object.', example)
      if (who.kind !== 'character' && who.kind !== 'outfit' && data.wetness !== undefined) throw new Teach(`Only a character or an outfit is wet: ${who.name} is a ${who.kind}.`, example)
      const start = startOf(world, found.scene.place, found.scene.start, [{ entity: who.name, ...data.wetness !== undefined ? { wetness: data.wetness } : {}, ...data.prop !== undefined ? { prop: data.prop } : {} }], example)
      const next = await apply([...world.creations(), { type: 'scene.update', id: found.scene.id, patch: { start } }], example)
      const notes = world.notes()
      const problems = problemsOf(next, (problem) => problem.scene === found.scene.id, 12, plausibilityProblems(next))
      record('set_prop', `Set ${who.name}'s physical state`, data.wetness ?? JSON.stringify(data.prop ?? {}))
      return {
        output: {
          ok: true, entity: who.name, brief: `Set how ${who.name} is at the start of scene ${found.number}.`,
          ...notes.length ? { notes } : {}, ...problems.list.length ? { problems: problems.list } : {},
          next: 'The state carries through the scene until an event changes it; keep wetness and props consistent with the weather.',
        },
      }
    },
  })

  tool({
    name: 'set_start', input: v.strictObject({ scene: schema.ref, ...schema.start.entries }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'set_start(scene=1, entity="June", zone="The window seat", posture="sitting")'
      const { session } = await load()
      const found = sceneNamed(session, data.scene, example)
      const world = worldOf(session, { create: true })
      const who = world.entity(data.entity, undefined, example)
      const joins = !found.scene.present.includes(who.id) && found.scene.place !== who.id
      const { scene: _scene, ...fields } = data
      const start = startOf(world, found.scene.place, found.scene.start, [fields as StartInput], example)
      if (joins) world.note(`${who.name} was not in scene ${found.number}: added to who is present.`)
      const next = await apply([...world.creations(), { type: 'scene.update', id: found.scene.id, patch: { start, ...joins ? { present: [...found.scene.present, who.id] } : {} } }], example)
      const notes = world.notes()
      const first = next.shots.find((shot) => shot.scene === found.scene.id)
      const states = first ? scriptStates(next).get(first.id) : null
      const problems = problemsOf(next, (problem) => problem.scene === found.scene.id, 12, plausibilityProblems(next))
      record('set_start', `Set where ${who.name} starts scene ${found.number}`)
      return {
        output: {
          ok: true, done: problems.errors === 0, brief: `Set where ${who.name} starts scene ${found.number}.`,
          ...states ? { starts: stateSentences(next, states.start, [who.id]) } : {}, ...problems.list.length ? { problems: problems.list } : {}, ...notes.length ? { notes } : {},
        },
      }
    },
  })
}
