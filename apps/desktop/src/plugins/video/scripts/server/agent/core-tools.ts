import * as v from 'valibot'
import { pictureForModel } from '~/server/agents/model-picture'
import type { AgentToolResult } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import { scriptsTarget } from '../../contracts/targets'
import type { EntityState, ScriptsItem, ScriptsView } from '../../contracts/types'
import { continuesOf, deriveScript, deriveShot, drawingStale, frameStale, isStale, shotStatus, subjectNotes, takeChanges } from '../../domain/derive'
import { expectationsOf } from '../../domain/check'
import { conditionsOf, conditionsWords, environmentWords, propWords, wetnessWords } from '../../domain/conditions'
import { plausibilityProblems } from '../../domain/plausibility'
import { flowOf } from '../../domain/defaults'
import { eventSentence, nameOf, scriptStates, stateSentences } from '../../domain/state'
import { clip, drawingsWords, entityNamed, firstFrameOf, problemsOf, sceneNamed, seenItem, shotNamed, shotsInOrder, Teach } from './handles'
import { kit } from './kit'
import { loraWords } from './loras'

/**
 * The core toolset (agent doc toolsets/video-scripts-core; always on): reading the script and one shot, pointing the user at
 * something on the page, and seeing, waiting for or stopping the running work. Answers are small: names and numbers, never ids.
 */

const VIEWS = ['script', 'shots', 'world', 'timeline', 'focus'] as const
const busy = (item: ScriptsItem, running: (id: string) => boolean) => item.state === 'queued' || item.state === 'running' || running(item.id)

/** What to check in a take or a scene drawing, against the World and the shot. */
const LOOK_CHECKS = [
  'the right number of people', 'each person is who the World says (sex, hair, build, face)', 'the positions the words say (who lies, sits, kneels, is on top)',
  'clothes as the shot has them', 'no second copy of anyone', 'nothing melted or extra',
  'the weather, the cover and the ground as the scene says (rain, shelter, wet ground)',
  'each prop as the scene says (umbrella open or closed, cup full or empty, hot or cold)',
  'wetness as the scene says (dry, damp or soaked), with no instant drying',
]

/** A running job as one line: what it makes and where it is. */
function workLines(view: ScriptsView, ids: ReadonlySet<string>, jobs: ScriptsView['jobs']): string[] {
  const label = new Map(view.items.map((item) => [item.id, item.label]))
  return jobs.filter((job) => ids.has(job.ownerId)).map((job) => {
    const percent = job.progress && job.progress.max > 0 ? ` ${Math.round(job.progress.value / job.progress.max * 100)}%` : ''
    return `${label.get(job.ownerId) ?? 'work'}: ${job.stage}${percent}`
  })
}

export function registerCore(context: ToolsetContext) {
  const { tool, record, load, backend, service, sessionId, schema, apply } = kit(context, 'video-scripts-core')

  tool({
    name: 'set_flow', input: v.strictObject({ flow: v.picklist(['shots', 'continuous']) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      await apply([{ type: 'settings', patch: { flow: data.flow } }], 'set_flow(flow="continuous")')
      record('set_flow', `Set the flow to ${data.flow}`)
      return {
        output: {
          ok: true, flow: data.flow,
          brief: data.flow === 'continuous'
            ? 'The script is continuous: every shot after a scene\'s first carries on from the take before it (its last frames, sound and references); takes render in story order one at a time and no scene drawing is composed for a continued shot. A cut is a shot set fresh (set_shot(fresh=true)).'
            : 'Each shot starts from its own scene drawing.',
        },
      }
    },
  })

  tool({
    name: 'read_script', input: v.strictObject({ scene: schema.optRef }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const { session, items, adultContent } = await load()
      const running = (id: string) => backend().jobs.running(id)
      const derived = deriveScript(session, items, { adult: adultContent === true })
      const byItem = new Map(items.map((item) => [item.id, item]))
      const staleDrawings = (look: { drawings: readonly { item?: string | null }[] }) => look.drawings.some((drawing) => { const item = drawing.item ? byItem.get(drawing.item) : undefined; return !!item && drawingStale(session, items, item) !== null })
      const world = session.entities.map((entity) => ({
        name: entity.name, kind: entity.kind, card: clip(entity.card, 160), ...entity.age != null ? { age: entity.age } : {},
        ...entity.voice ? { voice: clip(entity.voice, 80) } : {},
        looks: entity.appearances.map((look) => ({
          label: look.label, ...look.scenes.length ? { scenes: look.scenes.map((id) => session.scenes.find((scene) => scene.id === id)?.title ?? id) } : {},
          drawings: drawingsWords(entity.kind, look, (id) => { const item = byItem.get(id); return !!item && busy(item, running) }),
          ...staleDrawings(look) ? { out_of_date: true } : {},
        })),
        ...entity.zones.length ? { zones: entity.zones.map((zone) => zone.name) } : {},
      }))
      const shotLine = (id: string) => {
        const one = derived.get(id)!
        const events = one.shot.events.map((event) => event.kind === 'line' ? `${nameOf(session, event.speaker)}: "${clip(event.text, 80)}"` : event.text || eventSentence(session, event))
        return {
          shot: one.number, name: one.shot.name, seconds: one.shot.seconds, status: shotStatus(one, items, running),
          ...one.shot.pictureLoras?.length ? { picture_loras: loraWords(one.shot.pictureLoras) } : {}, ...one.shot.videoLoras?.length ? { video_loras: loraWords(one.shot.videoLoras) } : {},
          ...shotStatus(one, items, running) === 'stale' ? { take_out_of_date: true } : {},
          ...one.problems.length ? { problems: one.problems.length } : {},
          ...data.scene !== undefined ? { events, sound: one.shot.sound?.trim() || null } : {},
        }
      }
      const states = scriptStates(session)
      const only = data.scene === undefined ? null : sceneNamed(session, data.scene, 'read_script(scene=1)')
      const scenes = session.scenes.flatMap((scene, at) => {
        if (only && only.scene.id !== scene.id) return []
        const shots = session.shots.filter((shot) => shot.scene === scene.id)
        const first = shots[0] ? states.get(shots[0].id) : null
        return [{
          scene: at + 1, title: scene.title, ...scene.place ? { place: nameOf(session, scene.place) } : {}, ...scene.time ? { time: scene.time } : {},
          conditions: conditionsWords(scene),
          present: scene.present.map((id) => nameOf(session, id)),
          ...only ? { prose: scene.prose, sound: scene.sound?.trim() || null, starts: first ? stateSentences(session, first.start) : [] } : {},
          shots: shots.map((shot) => shotLine(shot.id)),
        }]
      })
      const problems = problemsOf(session, (problem) => !only || problem.scene === only.scene.id, 12, plausibilityProblems(session))
      return {
        output: {
          ok: true, story: { ...session.story.logline ? { logline: session.story.logline } : {}, ...session.story.premise ? { premise: session.story.premise } : {}, ...session.story.style ? { style: session.story.style } : {} },
          flow: flowOf(session), world, scenes, ...problems.list.length ? { problems: problems.list, ...problems.more ? { more_problems: problems.more } : {} } : {},
        },
      }
    },
  })

  tool({
    name: 'read_shot', input: v.strictObject({ shot: schema.ref }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const { session, items, adultContent } = await load()
      const entry = shotNamed(session, data.shot, 'read_shot(shot=1)')
      const derived = deriveShot(session, items, entry.shot.id, undefined, { adult: adultContent === true })
      // the shot before it in its scene
      const before = entry.inScene > 0 ? shotsInOrder(session).find((one) => one.scene.id === entry.scene.id && one.inScene === entry.inScene - 1) : undefined
      const running = (id: string) => backend().jobs.running(id)
      const outOfDate = (one: NonNullable<typeof derived.first>) => {
        const item = one.item ? items.find((candidate) => candidate.id === one.item) : undefined
        return !item ? null : item.kind === 'frame' ? frameStale(session, items, item, derived) : item.kind === 'drawing' ? drawingStale(session, items, item) : null
      }
      const input = (one: NonNullable<typeof derived.first>) => ({
        role: one.role, label: one.label, from: one.source, ...one.pinned ? { pinned: true } : {}, ...one.problem ? { problem: one.problem } : {}, ...outOfDate(one) ? { out_of_date: outOfDate(one) } : {},
      })
      const takes = items.filter((item) => item.kind === 'take' && item.for.shot === entry.shot.id).sort((a, b) => a.createdAt - b.createdAt)
      const camera = entry.shot.camera
      const chosen = takes.find((take) => take.id === entry.shot.chosenTake)
      const changes = chosen ? takeChanges(session, items, chosen, derived) : null
      const asked = (take: ScriptsItem) => (typeof take.recipe?.by === 'string' ? (take.recipe.by === 'agent' ? 'you' : 'the user') : 'not recorded')
      const frame = firstFrameOf(items, entry.shot.id)
      const verdict = (item: ScriptsItem) => item.check ? { by: item.check.by, ok: item.check.ok, ...item.check.problems.length ? { problems: item.check.problems } : {} } : 'not checked'
      const FINISH_WORDS = { fps48: '48 fps', fps60: '60 fps', upscale: 'upscale', sound: 'fix sound', faces: 'refine faces' } as const
      return {
        output: {
          ok: true, shot: entry.number, name: entry.shot.name, scene: entry.scene.title, seconds: entry.shot.seconds, model: entry.shot.model, continues: entry.shot.continues,
          flow: flowOf(session), ...before && continuesOf(session, entry.shot, before.shot) ? { continues_from: before.number } : {},
          ...entry.shot.fresh ? { fresh: true } : {},
          sound: entry.shot.sound?.trim() || null, soundscape: entry.scene.sound?.trim() || null,
          environment: environmentWords(entry.scene, nameOf(session, entry.scene.place)), conditions: conditionsOf(entry.scene),
          ...entry.shot.pictureLoras?.length ? { picture_loras: loraWords(entry.shot.pictureLoras) } : {}, ...entry.shot.videoLoras?.length ? { video_loras: loraWords(entry.shot.videoLoras) } : {},
          status: shotStatus(derived, items, running), ready: derived.ready,
          camera: { angle: camera.angle, height: camera.height, framing: camera.framing, move: camera.move, ...camera.side ? { side: camera.side } : {}, ...camera.subject ? { subject: nameOf(session, camera.subject) } : {} },
          events: entry.shot.events.map((event) => event.kind === 'line' ? `${nameOf(session, event.speaker)}${event.how ? ` (${event.how})` : ''}: "${event.text}"` : event.text || eventSentence(session, event)),
          starts: stateSentences(session, derived.states.start), ends: stateSentences(session, derived.states.end),
          inputs: [...derived.references, ...derived.first ? [derived.first] : [], ...derived.last ? [derived.last] : [], ...derived.voices].map(input),
          prompt: derived.prompt,
          ...derived.problems.length ? { problems: problemsOf(session, (problem) => problem.shot === entry.shot.id).list } : {},
          ...chosen ? {
            chosen_take: {
              take: takes.indexOf(chosen) + 1, of: takes.length, asked_by: asked(chosen),
              ...takes.some((take) => take.finish?.from === chosen.id) ? { finished: takes.filter((take) => take.finish?.from === chosen.id).map((take) => `${FINISH_WORDS[take.finish!.op]} (take ${takes.indexOf(take) + 1}, ${take.state})`) } : {},
              ...chosen.finish ? { is_finish_of: `${FINISH_WORDS[chosen.finish.op]} of take ${takes.findIndex((take) => take.id === chosen.finish!.from) + 1}` } : {},
              made_from: chosen.basis ? chosen.basis.inputs.map((one) => one.label) : 'not recorded',
              'Changed since the take': changes === null ? 'not recorded' : changes.length ? changes : 'nothing',
            },
          } : {},
          ...chosen || frame ? { checked: { ...chosen ? { take: verdict(chosen) } : {}, ...frame ? { frame: verdict(frame) } : {} } } : {},
          takes: takes.map((take, at) => ({
            take: at + 1, state: take.state, ...take.id === entry.shot.chosenTake ? { chosen: true } : {}, ...isStale(take, derived) && take.state === 'ready' ? { stale: true } : {},
            ...take.error ? { error: clip(take.error, 200) } : {},
          })),
        },
      }
    },
  })

  tool({
    name: 'look', input: v.strictObject({ shot: schema.optRef, item: schema.optRef, what: schema.text, role: v.optional(v.picklist(['first', 'last'])) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'look(shot=3)'
      const { session, items } = await load()
      const seen = seenItem(session, items, { ...data, ...data.role ? { role: data.role } : {} }, example)
      // what="frame" with role="last": the shot's newest ready last frame instead of its first
      const lastOf = data.role === 'last' && seen.shot && data.item === undefined && data.what?.trim().toLowerCase() === 'frame'
        ? items.filter((one) => one.kind === 'frame' && one.for.shot === seen.shot!.shot.id && one.for.role === 'last' && one.state === 'ready').sort((a, b) => b.createdAt - a.createdAt)[0]
        : undefined
      if (data.role === 'last' && data.item === undefined && data.what?.trim().toLowerCase() === 'frame' && !lastOf) throw new Teach(`Shot ${seen.shot?.number} has no finished last frame to see yet.`, `read_shot(shot=${seen.shot?.number})`)
      const { item } = lastOf ? { item: lastOf } : seen
      const states = seen.shot ? scriptStates(session).get(seen.shot.shot.id) : undefined
      // everyone on screen at the shot's start or end: who they are in the World and what they wear
      const ids = [...new Set([...Object.keys(states?.start ?? {}), ...Object.keys(states?.end ?? {})])]
      const people = ids.flatMap((id) => {
        const entity = session.entities.find((one) => one.id === id)
        const seenAt = (state: EntityState | undefined) => !!state?.present && !state.offscreen
        if (entity?.kind !== 'character' || !(seenAt(states?.start[id]) || seenAt(states?.end[id]))) return []
        const wears = (state?: { wearing?: string[] }) => (state?.wearing ?? []).map((one) => nameOf(session, one))
        const start = wears(states?.start[id])
        const end = wears(states?.end[id])
        const dress = (list: string[]) => list.length ? list.join(', ') : 'nothing'
        return [`${entity.name}: ${subjectNotes(entity)}. Wears ${dress(start)}${end.join('|') !== start.join('|') ? ` at the start, ${dress(end)} at the end` : ''}.`]
      })
      const actions = seen.shot ? seen.shot.shot.events.flatMap((event) => event.kind === 'action' ? [event.text || eventSentence(session, event)] : []) : []
      const scene = seen.shot?.scene
      const environment = scene ? environmentWords(scene, nameOf(session, scene.place)) : null
      const conditions = scene ? conditionsWords(scene) : null
      const propLines = states ? [...new Set([...Object.values(states.start), ...Object.values(states.end)])].flatMap((one) => {
        const entity = session.entities.find((candidate) => candidate.id === one.entity)
        if (!entity || !one.present) return []
        const parts = [wetnessWords(one.wetness), propWords(one.prop)].filter(Boolean)
        return parts.length ? [`${entity.name}: ${parts.join(', ')}`] : []
      }) : []
      const expected = seen.shot && states ? expectationsOf(session, states.start, states.end, seen.shot.shot.camera.framing) : null
      const countWords = expected ? (expected.min === expected.max
        ? `exactly ${expected.max} ${expected.max === 1 ? 'person' : 'people'} on screen`
        : `between ${expected.min} and ${expected.max} people on screen${expected.partial ? ' (a close-up or insert may show only part of one)' : ''}`) : null
      const rules = item.check?.rules
      const words = {
        ok: true, what: `${lastOf ? 'last frame' : seen.what} "${item.label}"`,
        ...lastOf ? { role: 'last' } : {},
        ...seen.shot ? { shot: seen.shot.number, ...seen.shot.shot.name ? { name: seen.shot.shot.name } : {} } : {},
        ...actions.length ? { actions } : {},
        ...environment ? { environment } : {},
        ...conditions ? { conditions } : {},
        ...propLines.length ? { props: propLines } : {},
        ...people.length ? { people: people.length, who: people } : {},
        ...expected ? { expected: { min: expected.min, max: expected.max, partial: expected.partial } } : {},
        ...item.check ? { checked: { by: item.check.by, ok: item.check.ok, ...item.check.problems.length ? { problems: item.check.problems } : {}, ...rules ? { rules } : {}, ...item.check.signals ? { signals: item.check.signals } : {} } } : {},
        check: people.length ? [...countWords ? [countWords] : [], ...LOOK_CHECKS.slice(1)] : LOOK_CHECKS,
        brief: rules && !rules.ok
          ? `The rules check already fails: ${rules.problems.join('; ')}. It cannot be judged as passed: fix the cause and remake it (${seen.what === 'take' ? 'render a new take' : 'compose the frame again'}), or judge it failed with those problems.`
          : 'Judge it against the World and the words above, every frame of it (clothes that came off back on, a second copy of someone, people swapped), then call judge(ok=..., problems=[...]); anything wrong fails it.',
      }
      const shown: string[] = []
      const images: NonNullable<AgentToolResult['images']> = []
      if (context.images) {
        if (item.media?.type === 'video' || item.kind === 'take') {
          // the whole take on its contact sheet and its last frame large (the next shot opens on it); a take cut before sheets were
          // kept shows its first, middle and last frames
          const sheet = await backend().store.readItemSide(sessionId, item.id, item.rev, 'sheet.png')
          const sides = sheet
            ? [['sheet.png', 'the whole take: nine frames in order, left to right, top to bottom, each with its time'], ['end.png', 'last frame']] as const
            : [['poster.jpg', 'first frame'], ['middle.png', 'middle frame'], ['end.png', 'last frame']] as const
          for (const [side, label] of sides) {
            const bytes = side === 'sheet.png' ? sheet : await backend().store.readItemSide(sessionId, item.id, item.rev, side)
            if (bytes) { images.push(pictureForModel(bytes, context.policies.agents.modelPictures, side === 'poster.jpg' ? 'image/jpeg' : 'image/png')); shown.push(label) }
          }
          if (!images.length) {
            const poster = await backend().store.readItemSide(sessionId, item.id, item.rev, 'poster.jpg')
            if (poster) { images.push(pictureForModel(poster, context.policies.agents.modelPictures, 'image/jpeg')); shown.push('poster frame') }
          }
        } else {
          const bytes = await backend().store.readItemMedia(sessionId, item.id, item.rev)
          if (bytes) { images.push(pictureForModel(bytes, context.policies.agents.modelPictures, 'image/png')); shown.push('the picture') }
        }
      }
      record('look', `Looked at ${seen.what} "${item.label}"`, shown.join(', ') || null)
      if (!context.images) return { output: { ...words, not_shown: 'the model in use cannot see pictures: the words above are what it gets' } }
      if (!images.length) return { output: { ...words, not_shown: 'it has no picture to show yet' } }
      return { output: { ...words, shown }, images }
    },
  })

  tool({
    name: 'show', input: v.strictObject({ view: v.optional(v.picklist(VIEWS)), shot: schema.optRef, entity: schema.name }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const { session } = await load()
      if (data.shot !== undefined && data.entity !== undefined) throw new Teach('Name one thing to show: a shot or an entity.', 'show(view="focus", shot=3)')
      let target: string
      let shown: string
      if (data.shot !== undefined) {
        const entry = shotNamed(session, data.shot, 'show(shot=3)')
        target = scriptsTarget.shot(entry.shot.id); shown = `shot ${entry.number}`
      } else if (data.entity !== undefined) {
        const entity = entityNamed(session, data.entity, undefined, 'show(view="world", entity="June")')
        target = scriptsTarget.entity(entity.id); shown = entity.name
      } else if (data.view) {
        target = scriptsTarget.view(data.view); shown = `the ${data.view} view`
      } else throw new Teach('Say what to show: a view, a shot or an entity.', 'show(view="world")')
      record('show', `Showing ${shown}`, null, { targetId: `show:${target}` })
      return { output: { ok: true, shown } }
    },
  })

  tool({
    name: 'queue', input: v.strictObject({ action: v.optional(v.picklist(['status', 'list', 'stop'])) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const running = (id: string) => backend().jobs.running(id)
      const first = await load()
      const busyIds = (view: ScriptsView) => new Set(view.items.filter((item) => busy(item, running)).map((item) => item.id))
      const lines = (view: ScriptsView) => workLines(view, new Set(view.items.map((item) => item.id)), backend().jobs.list())
      const action = data.action ?? 'status'
      if (action === 'stop') {
        const ids = [...busyIds(first)]
        if (!ids.length) throw new Teach('Nothing to stop: no work is waiting or running.', 'queue(action="status")')
        for (const id of ids) await service().cancel(sessionId, id)
        record('queue', ids.length === 1 ? 'Stopped one piece of work' : `Stopped ${ids.length} pieces of work`)
        return { output: { ok: true, stopped: ids.length, brief: `Stopped ${ids.length}.` } }
      }
      const open = busyIds(first).size
      return { output: { ok: true, done: open === 0, running_or_waiting: open, work: lines(first), brief: open ? `${open} still running.` : 'Nothing is running.' } }
    },
  })

}
