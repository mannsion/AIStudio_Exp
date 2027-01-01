import * as v from 'valibot'
import { uuidv7 } from '~/lib/ids'
import type { AgentToolResult } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import type { MemoryNote, PlanStep, Scene, SceneConditions, SceneStart, ScriptMemory, ScriptsChange, ShotEvent } from '../../contracts/types'
import { clothesProblems, fitSeconds, pacingProblems, shotTime } from '../../domain/derive'
import { DEFAULT_CONDITIONS, conditionsOf, withConditions } from '../../domain/conditions'
import { plausibilityProblems } from '../../domain/plausibility'
import { scriptStates, stateSentences } from '../../domain/state'
import {
  given, isClothing, key, problemsOf, sceneNamed, shotChangeOf, shotsInOrder, startOf, Teach, worldOf, type ShotInput, type StartInput, type World, type WorldEntity,
} from './handles'
import { kit, lookPairs, withinCard } from './kit'
import { askedFrom, askedWords, outlineEntries, outlineProblem } from '../../domain/outline'

/**
 * The story toolset (agent doc toolsets/video-scripts-story): Bit's plan and notes (his memory of the script), and the story and its
 * scenes one at a time (the logline, a scene with its first shots, a change to a scene): there is no whole-script call.
 */

const DEFAULT_LOOK = 'as written'

/** The scene fields a call gave, resolved against the World: ids for names, a start state for plain fields. */
function sceneFields(world: World, input: {
  place?: string; time?: string; prose?: string; sound?: string; present?: string[]; looks?: Parameters<typeof lookPairs>[0]; start?: StartInput[]; time_passed?: boolean | string
  conditions?: Omit<Partial<SceneConditions>, 'weather'> & { weather?: Partial<SceneConditions['weather']> }
}, base: { place: string | null; start: SceneStart; conditions?: SceneConditions }, example: string, wear?: Parameters<typeof startOf>[5]): Partial<Omit<Scene, 'id' | 'createdAt' | 'updatedAt'>> {
  const place: WorldEntity | null = input.place !== undefined ? world.entity(input.place, ['place'], example) : base.place ? world.byId(base.place) : null
  const present = input.present?.map((name) => world.entity(name, undefined, example)).filter((one) => one.id !== place?.id)
  const appearances = input.looks === undefined ? undefined : Object.fromEntries(lookPairs(input.looks).flatMap(({ entity, label }) => {
    const owner = world.entity(entity, undefined, example)
    // a new entity's first look ("As written") is made with it: it needs no pairing
    if (key(label) === DEFAULT_LOOK && !owner.looks.has(DEFAULT_LOOK)) return []
    return [[owner.id, world.look(owner, label, example)] as const]
  }))
  return given({
    place: input.place === undefined ? undefined : place?.id ?? null, time: input.time, prose: input.prose, sound: input.sound, present: present?.map((one) => one.id), appearances,
    start: input.start === undefined ? undefined : startOf(world, place?.id ?? null, base.start, input.start, example, wear),
    conditions: input.conditions === undefined ? undefined : withConditions(base.conditions ?? DEFAULT_CONDITIONS, input.conditions),
    timePassed: input.time_passed === undefined ? undefined : input.time_passed === true || (typeof input.time_passed === 'string' && input.time_passed.trim() !== '' && key(input.time_passed) !== 'false'),
  })
}

/** Bit's memory as it is now (an older script has none); the outline and the size asked ride along with every change of it. */
const memoryOf = (memory: ScriptMemory | undefined): ScriptMemory => ({
  plan: [...memory?.plan ?? []], notes: [...memory?.notes ?? []], ...memory?.outline ? { outline: [...memory.outline] } : {}, ...memory?.asked ? { asked: memory.asked } : {},
})

/** The plan as Bit reads it: done steps, the first open step as next, the others open. */
function planLines(plan: readonly PlanStep[]): { lines: string[]; next: string | null } {
  const at = plan.findIndex((step) => !step.done)
  return {
    lines: plan.map((step, index) => `${index + 1}. [${step.done ? 'done' : index === at ? 'next' : ' '}] ${step.text}`),
    next: at < 0 ? null : `Step ${at + 1}: ${plan[at]!.text}`,
  }
}

const numbered = (notes: readonly MemoryNote[]) => notes.map((one, index) => `${index + 1}. ${one.text}`)

/** Steps or notes as a list: a list as it is, or one text split at its lines and its numbers ("1. … 2. …"), never at its commas. */
const itemsOf = (value: string | readonly string[] | undefined): string[] | undefined =>
  value === undefined ? undefined : typeof value === 'string' ? value.split(/\n+|(?:^|\s)\d{1,2}[.)]\s+/).map((one) => one.replace(/^[-*•]\s*/, '').trim()).filter(Boolean) : [...value]

export function registerStory(context: ToolsetContext) {
  const { tool, record, apply, load, schema } = kit(context, 'video-scripts-story')
  const { name, reqName, text } = schema
  const numbers = v.optional(v.array(v.number()))
  const shot = v.strictObject({ name, seconds: schema.seconds, camera: schema.camera, continues: schema.flag, fresh: schema.flag, sound: text, events: schema.optEvents })

  tool({
    name: 'plan',
    input: v.strictObject({
      steps: v.optional(v.union([v.string(), v.array(v.string())])), add: v.optional(v.union([v.string(), v.array(v.string())])), done: numbers, undone: numbers, remove: numbers,
      scenes: v.optional(v.array(v.strictObject({ title: schema.reqName, what: schema.reqText }))),
    }),
    run: async ({ data: given }): Promise<AgentToolResult> => {
      const data = { ...given, steps: itemsOf(given.steps), add: itemsOf(given.add) }
      const { session } = await load()
      const memory = memoryOf(session.memory)
      const notes: string[] = []
      let plan = memory.plan
      // the size the user asked for, read in code from their words: the request of this turn, then the drive's goal
      const asked = askedFrom([context.request, session.drive?.goal], memory.asked)
      const outline = data.scenes ? data.scenes.map((one, at) => ({ id: memory.outline?.[at]?.id ?? uuidv7(), title: one.title.trim(), what: one.what.trim() })) : memory.outline ?? []
      const outlineExample = 'plan(steps=[...], scenes=[{title:"The door", what:"Lena comes home late; Marco waits up"}, {title:"...", what:"..."}])'
      if (data.scenes) {
        const problem = outlineProblem(outline, asked)
        if (problem) throw new Teach(problem, outlineExample)
      }
      // a drive over the whole script plans every scene of the story before it writes the first
      const whole = session.drive && !session.drive.scenes && !session.drive.shots && !session.drive.shotNumbers?.length
      if (whole && data.steps && !outline.length) throw new Teach('A plan for the whole script carries its outline: `scenes`, every scene of the whole story the user asked for, in order, one line each.', outlineExample)
      const touched = data.steps !== undefined || data.add !== undefined || data.done !== undefined || data.undone !== undefined || data.remove !== undefined || data.scenes !== undefined
        || JSON.stringify(asked ?? null) !== JSON.stringify(memory.asked ?? null)
      const texts = (list: readonly string[]) => list.map((one) => one.trim()).filter(Boolean)
      if (data.steps) {
        const finished = new Set(plan.filter((step) => step.done).map((step) => key(step.text)))
        plan = texts(data.steps).map((one) => ({ id: uuidv7(), text: one, done: finished.has(key(one)) }))
      }
      if (data.add) plan = [...plan, ...texts(data.add).map((one) => ({ id: uuidv7(), text: one, done: false }))]
      const mark = (list: readonly number[] | undefined, done: boolean) => {
        for (const number of list ?? []) {
          const step = plan[Math.round(number) - 1]
          if (!step) { notes.push(`There is no step ${number}: the plan has ${plan.length}.`); continue }
          plan = plan.map((one) => one.id === step.id ? { ...one, done } : one)
        }
      }
      mark(data.done, true)
      mark(data.undone, false)
      if (data.remove) {
        const gone = new Set<string>()
        for (const number of data.remove) {
          const step = plan[Math.round(number) - 1]
          if (step) gone.add(step.id)
          else notes.push(`There is no step ${number} to remove: the plan has ${plan.length}.`)
        }
        plan = plan.filter((one) => !gone.has(one.id))
      }
      const saved = { ...memory, plan, ...outline.length ? { outline } : {}, ...asked ? { asked } : {} }
      const after = touched ? (await apply([{ type: 'memory', memory: saved }], 'plan(add=["Write scene 2"], done=[1])')) : session
      const { lines, next } = planLines(plan)
      const entries = outlineEntries(after)
      const askedLine = askedWords(asked)
      const brief = `The plan has ${plan.length} steps, ${plan.filter((one) => one.done).length} done${entries.length ? `; the outline ${entries.length} scenes, ${entries.filter((one) => one.written).length} written` : ''}.`
      record('plan', touched ? 'Changed the plan' : 'Read the plan', brief)
      return {
        output: {
          ok: true, plan: lines, next, brief,
          ...entries.length ? { outline: entries.map((one) => `${one.number}. [${one.written ? 'written' : 'to write'}] ${one.title}: ${one.what}`) } : {},
          ...askedLine ? { asked: `The user asked for ${askedLine}.` } : {},
          ...notes.length ? { notes } : {},
        },
      }
    },
  })

  tool({
    name: 'note',
    input: v.strictObject({
      text: schema.text, notes: v.optional(v.union([v.string(), v.array(v.string())])), remove: numbers, replace: v.optional(v.array(v.strictObject({ number: v.number(), text: v.string() }))),
    }),
    run: async ({ data: given }): Promise<AgentToolResult> => {
      const data = { ...given, notes: itemsOf(given.notes) }
      const { session } = await load()
      const memory = memoryOf(session.memory)
      const problems: string[] = []
      let notes = memory.notes
      const touched = data.text !== undefined || data.notes !== undefined || data.remove !== undefined || data.replace !== undefined
      for (const one of data.replace ?? []) {
        const found = notes[Math.round(one.number) - 1]
        if (!found) { problems.push(`There is no note ${one.number}: there are ${notes.length}.`); continue }
        notes = notes.map((old) => old.id === found.id ? { ...old, text: one.text.trim() } : old)
      }
      const gone = new Set<string>()
      for (const number of data.remove ?? []) {
        const found = notes[Math.round(number) - 1]
        if (found) gone.add(found.id)
        else problems.push(`There is no note ${number} to remove: there are ${notes.length}.`)
      }
      notes = notes.filter((one) => !gone.has(one.id))
      const added = [...data.text !== undefined ? [data.text] : [], ...data.notes ?? []].map((one) => one.trim()).filter(Boolean)
      notes = [...notes, ...added.map((one) => ({ id: uuidv7(), text: one }))]
      if (touched) await apply([{ type: 'memory', memory: { ...memory, notes } }], 'note(text="June is the woman in the green coat.")')
      const brief = `${notes.length} notes.`
      record('note', touched ? 'Changed the notes' : 'Read the notes', brief)
      return { output: { ok: true, notes: numbered(notes), brief, ...problems.length ? { notes_problems: problems } : {} } }
    },
  })

  tool({
    name: 'set_story', input: v.strictObject({ logline: schema.text, premise: schema.text, medium: schema.text, style: schema.text, style_tags: schema.tags }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const patch = given({ logline: data.logline, premise: data.premise, medium: data.medium, style: data.style, styleTags: data.style_tags })
      if (!Object.keys(patch).length) {
        const { session } = await load()
        return { output: { ok: true, changed: [], story: { logline: session.story.logline, premise: session.story.premise, medium: session.story.medium ?? '', style: session.story.style }, note: 'Nothing to change: set_story takes a logline, a premise, a medium, a style or style_tags.' } }
      }
      await apply([{ type: 'story', patch }], 'set_story(logline="...")')
      record('set_story', 'Changed the story', Object.keys(patch).join(', '))
      return { output: { ok: true, changed: Object.keys(patch), brief: `Changed the ${Object.keys(patch).join(', ')}.` } }
    },
  })

  const sceneInput = { place: name, time: text, prose: schema.text, sound: text, present: schema.names, appearances: schema.looks, conditions: v.optional(schema.conditions), time_passed: v.optional(v.union([v.boolean(), v.string()])) }

  tool({
    name: 'add_scene', input: v.strictObject({ title: reqName, ...sceneInput, start: v.optional(v.array(schema.start)), after: schema.optRef, shots: v.optional(v.array(shot)) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'add_scene(title="The call", place="Booth", prose="June waits.", present=["June"])'
      const { session } = await load()
      const world = worldOf(session, { create: true })
      const notes: string[] = []
      const id = uuidv7()
      // put right where the meaning is clear: a zone among who is present is left out, clothes named as a look are the outfit worn at the start,
      // and someone the start states is in the scene
      const place = data.place !== undefined ? world.entity(data.place, ['place'], example) : null
      let present = data.present
      if (present) {
        present = present.filter((one) => {
          if (world.find(one) || !world.zoneNamed(place, one)) return true
          notes.push(`"${one}" is a zone of the place, so it is not listed as present.`)
          return false
        })
      }
      let start = data.start ? [...data.start] : undefined
      let looks = data.appearances
      if (looks) {
        const keep: { entity: string; label: string }[] = []
        const wear = new Map<string, string[]>()
        for (const pair of lookPairs(looks)) {
          const owner = world.find(pair.entity)
          if (!owner || owner.looks.has(key(pair.label)) || key(pair.label) === DEFAULT_LOOK) { keep.push(pair); continue }
          if (isClothing(pair.label)) {
            const outfit = world.ensure(pair.label, 'outfit')
            wear.set(owner.name, [...wear.get(owner.name) ?? [], outfit.name])
            notes.push(`${owner.name} wears the outfit "${outfit.name}" at the start (clothes are outfits, not looks).`)
          } else notes.push(`${owner.name} has no look "${pair.label}", so it was left out.`)
        }
        looks = keep
        if (wear.size) {
          start ??= []
          for (const [owner, outfits] of wear) {
            const at = start.findIndex((one) => key(one.entity) === key(owner))
            if (at >= 0) start[at] = { ...start[at]!, wearing: [...new Set([...start[at]!.wearing ?? [], ...outfits])] }
            else start.push({ entity: owner, wearing: outfits })
          }
        }
      }
      if (start) {
        present ??= []
        const listed = new Set(present.map((one) => world.find(one)?.id).filter(Boolean))
        for (const one of start) {
          const who = world.entity(one.entity, undefined, example)
          if (who.id === place?.id || listed.has(who.id)) continue
          if (who.kind !== 'character' && who.kind !== 'object') continue
          present = [...present, who.name]
          listed.add(who.id)
          notes.push(`${who.name} is in the scene's start, so it is listed as present.`)
        }
      }
      const fields = sceneFields(world, { ...data, present, looks, start }, { place: null, start: {}, conditions: DEFAULT_CONDITIONS }, example)
      const index = data.after === undefined ? undefined : sceneNamed(session, data.after, example).number
      let next = await apply([...world.creations(), { type: 'scene.add', scene: { id, title: data.title, ...fields }, ...index === undefined ? {} : { index } }], example)
      notes.push(...world.notes())
      const added = world.created().map((one) => one.name)
      const number = next.scenes.findIndex((one) => one.id === id) + 1
      const done: { shot: number; seconds: number; fills: number; events: number; ends: string[] }[] = []
      const notAdded: { index: number; error: string }[] = []
      for (const [at, input] of (data.shots ?? []).entries()) {
        try {
          const within = await withinCard(input.seconds)
          if (within.note) notes.push(`Shot ${at + 1}: ${within.note}`)
          const shotWorld = worldOf(next, { create: true })
          let change = shotChangeOf(shotWorld, { id, place: next.scenes.find((one) => one.id === id)?.place ?? null }, { ...input, seconds: within.seconds } satisfies ShotInput, example)
          // a shot given no length runs what its events take in real time
          if (input.seconds === undefined && change.type === 'shot.add' && change.shot.events?.length) {
            change = { ...change, shot: { ...change.shot, seconds: (await withinCard(fitSeconds(change.shot.events as ShotEvent[]))).seconds } }
          }
          next = await apply([...shotWorld.creations(), change], example)
          notes.push(...shotWorld.notes())
          added.push(...shotWorld.created().map((one) => one.name))
          const shotId = change.type === 'shot.add' ? change.shot.id ?? '' : ''
          const entry = shotsInOrder(next).find((one) => one.shot.id === shotId)
          done.push({
            shot: entry?.number ?? 0, seconds: entry?.shot.seconds ?? 0, fills: shotTime(entry?.shot.events ?? []).seconds, events: change.type === 'shot.add' ? change.shot.events?.length ?? 0 : 0,
            ends: stateSentences(next, scriptStates(next).get(shotId)?.end ?? {}),
          })
        } catch (error) {
          if (!(error instanceof Teach) && !(error instanceof Error)) throw error
          notAdded.push({ index: at + 1, error: error instanceof Teach ? `${error.message}${error.fix ? ` Example: ${error.fix}` : ''}` : error.message })
        }
      }
      const first = next.shots.find((one) => one.scene === id)
      const states = first ? scriptStates(next).get(first.id) : null
      // a shot with no events has nothing for its picture or take to show
      const empty = done.filter((one) => one.events === 0).map((one) => one.shot)
      const problems = problemsOf(next, (problem) => problem.scene === id, 12, [...pacingProblems(next), ...clothesProblems(next), ...plausibilityProblems(next)])
      record('add_scene', `Added scene ${number}`, data.title)
      return {
        output: {
          ok: true, scene: number, title: data.title, brief: `Added scene ${number}${done.length ? ` with ${done.length} shots` : ''}.`,
          ...states ? { starts: stateSentences(next, states.start) } : {},
          ...done.length ? { shots: done.map((one) => ({ shot: one.shot, seconds: one.seconds, fills: one.fills, events: one.events, ends: one.ends })) } : {},
          ...notAdded.length ? { not_added: notAdded } : {},
          ...added.length ? { added: [...new Set(added)] } : {}, ...notes.length ? { notes } : {},
          ...problems.list.length ? { problems: problems.list } : {},
          next: empty.length ? `${empty.length > 1 ? `Shots ${empty.join(', ')} have` : `Shot ${empty[0]} has`} nothing happening yet: write what happens in each with set_events(shot=N, events=[...]) before the next shots.`
            : done.length ? `Write its next shots with add_shot(scene=${number}, shots=[...]), each starting where the last ends and packed full at natural speed.` : `Write its shots in order: add_shot(scene=${number}, shots=[{...}, {...}]), a few per call, each starting where the last ends and packed full at natural speed.`,
        },
      }
    },
  })

  tool({
    name: 'set_scene', input: v.strictObject({ scene: schema.ref, title: schema.name, ...sceneInput, start: v.optional(v.array(schema.start)), position: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'set_scene(scene=1, time="dawn")'
      const { session } = await load()
      const found = sceneNamed(session, data.scene, example)
      const world = worldOf(session, { create: true })
      const fields = sceneFields(world, { ...data, looks: data.appearances }, { place: found.scene.place, start: found.scene.start, conditions: conditionsOf(found.scene) }, example)
      const patch = given({ ...fields, title: data.title })
      const changes: ScriptsChange[] = Object.keys(patch).length ? [{ type: 'scene.update', id: found.scene.id, patch }] : []
      if (data.position !== undefined) changes.push({ type: 'scene.move', id: found.scene.id, index: data.position - 1 })
      if (!changes.length) return { output: { ok: true, changed: [], note: 'Nothing to change: set_scene takes title, place, time, prose, sound, present, appearances, start, time_passed or position.' } }
      const next = await apply([...world.creations(), ...changes], example)
      const number = next.scenes.findIndex((one) => one.id === found.scene.id) + 1
      const problems = problemsOf(next, (problem) => problem.scene === found.scene.id, 12, plausibilityProblems(next))
      const notes = world.notes()
      record('set_scene', `Changed scene ${number}`, found.scene.title)
      return { output: { ok: true, done: problems.errors === 0, scene: number, brief: `Changed scene ${number}.`, ...notes.length ? { notes } : {}, ...problems.list.length ? { problems: problems.list } : {} } }
    },
  })

  tool({
    name: 'set_conditions',
    input: v.strictObject({ scene: schema.ref, ...schema.conditions.entries }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'set_conditions(scene=1, space="outdoor", weather={rain:"downpour", wind:"light", temperature:"cold"}, cover="none", surface="wet")'
      const { session } = await load()
      const found = sceneNamed(session, data.scene, example)
      const { scene: _scene, ...patch } = data
      const current = conditionsOf(found.scene)
      const next = withConditions(current, patch as Partial<SceneConditions>)
      const answer = await apply([{ type: 'scene.update', id: found.scene.id, patch: { conditions: next } }], example)
      const problems = problemsOf(answer, (problem) => problem.scene === found.scene.id, 12, plausibilityProblems(answer))
      record('set_conditions', `Set scene ${found.number}'s conditions`, `${next.space}, ${next.weather.rain}, ${next.cover}`)
      return {
        output: {
          ok: true, scene: found.number, conditions: next, brief: `Set the physical conditions of scene ${found.number}.`,
          ...problems.list.length ? { problems: problems.list } : {},
          next: 'Fix any physical problems before drawing or rendering: set the props and wetness with set_start, or rewrite the events.',
        },
      }
    },
  })

  tool({
    name: 'remove_scene', input: v.strictObject({ scene: schema.ref }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const { session } = await load()
      const found = sceneNamed(session, data.scene, 'remove_scene(scene=3)')
      const count = session.shots.filter((one) => one.scene === found.scene.id).length
      await apply([{ type: 'scene.remove', id: found.scene.id }], 'remove_scene(scene=3)')
      record('remove_scene', `Removed scene ${found.number}`, found.scene.title)
      return { output: { ok: true, removed: found.scene.title, shots_removed: count, brief: `Removed scene ${found.number} with ${count} shots.` } }
    },
  })
}
