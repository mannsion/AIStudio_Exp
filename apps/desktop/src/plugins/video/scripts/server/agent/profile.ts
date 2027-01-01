import { focusLine } from '~/lib/agents/focus'
import type { AgentDocs } from '~/lib/agent-docs/docs'
import type { ActiveImageInference } from '~/lib/image-inference/config'
import type { AgentSessionOverrides } from '~/lib/agents/overrides'
import type { ImageJob } from '~/lib/image-runs/types'
import { DEFAULT_VIDEO_LIMITS, secondsLabel, type VideoLimits } from '~/lib/video/h3-limits'
import { agentFocus } from '~/server/agents/focus'
import { videoLimits } from '~/server/video/limits'
import type { AgentProfileAdapter } from '~/server/agents/profiles/types'
import { currentAgentTurn } from '~/server/agents/turn-context'
import { SCRIPTS_SUBJECT } from '../../contracts/targets'
import type { DriveScope, ScriptsView } from '../../contracts/types'
import { checksOf, driveLine, driveNext } from '../../domain/drive'
import { deriveScript, drawingStale, shotStatus, shotTime } from '../../domain/derive'
import { bareOn, drawOn, editOn, flowOf } from '../../domain/defaults'
import { entitySetups, hasOwnPictures } from '../../domain/pictures'
import { drawPromptStyle, jobChoice, scriptsInferenceConfig } from '../pictures'
import { eventSentence, nameOf, scriptStates, stateSentences } from '../../domain/state'
import { conditionsWords } from '../../domain/conditions'
import { scriptsBackend } from '../context'
import { askedWords, outlineEntries } from '../../domain/outline'
import { checkMark, clip, firstFrameOf, needsLook } from './handles'
import { BRACES } from './kit'

/**
 * The Scripts agent (agent doc profiles/video-scripts): sees one script, starting with where the user is on the page (the focus
 * the page publishes), then the story, the World, the scenes with their shots, and the running work, in numbered lines. Numbers
 * and names only, never ids.
 */

const VIEW_LABELS: Record<string, string> = { script: 'Script', shots: 'Shots', world: 'World', timeline: 'Timeline', focus: 'Shot focus' }
const SCOPE_WORDS: Record<DriveScope, string> = { story: 'the story', world: 'the World', drawings: 'the drawings and frames', takes: 'the takes and the film' }
const PLURAL = { character: 'Characters', outfit: 'Outfits', object: 'Objects', place: 'Places' } as const
/** The most characters of scenes the State carries before the earliest scenes are made compact. */
const SCENES_BUDGET = 24000

const lines = (list: readonly string[]) => list.length ? list.join('\n') : null

/** The adult LoRAs as lines: everyone's pictures, each character's own, the takes'; null when none is set. */
function adultLoraLines(session: ScriptsView['session']): string | null {
  const short = (loras: readonly { name: string; strength: number }[] | undefined) => (loras ?? []).map((one) => `${one.name.split('/').pop()?.replace(/\.safetensors$/, '')} ${one.strength}`).join(', ')
  const out = [
    session.settings.adultLoras?.picture.length ? `pictures of anyone bare: ${short(session.settings.adultLoras.picture)}` : '',
    ...session.entities.filter((one) => one.kind === 'character' && one.adultLoras?.length).map((one) => `pictures of ${one.name} bare: ${short(one.adultLoras)}`),
    session.settings.adultLoras?.video.length ? `takes showing anyone bare: ${short(session.settings.adultLoras.video)}` : '',
  ].filter(Boolean)
  return out.length ? out.join('; ') : null
}

/** The engine, model and LoRA count each job runs on, one line per job, then the entities with engines of their own. */
function engineLines(session: ScriptsView['session'], adult: boolean): string {
  const one = (choice: ReturnType<typeof drawOn>) => `${choice.engine}${choice.model ? ` · ${choice.model}` : ''}, ${choice.loras.length} LoRA${choice.loras.length === 1 ? '' : 's'}`
  const own = session.entities.filter((entity) => hasOwnPictures(entity)).map((entity) => {
    const jobs = (['draw', 'edit', 'bare'] as const).filter((job) => entitySetups(entity)[job]).map((job) => `${job} ${one((job === 'draw' ? drawOn : job === 'edit' ? editOn : bareOn)(session, entity))}`)
    return `${entity.name}: ${jobs.join('; ')}`
  })
  return [`drawing: ${one(drawOn(session))}`, `editing: ${one(editOn(session))}`, ...adult ? [`bare references: ${one(bareOn(session))}`] : [], ...own].join('\n')
}

/** One job's choice as a line: engine · model · LoRAs with their strengths. */
const jobLine = (choice: ReturnType<typeof drawOn>) => [choice.engine, choice.model || 'its default model', choice.loras.length ? choice.loras.map((one) => `${one.name.split('/').pop()?.replace(/\.safetensors$/, '')} ${one.strength}`).join(', ') : 'no LoRAs'].join(' · ')

/**
 * The preset takes render at, in words: its name, its steps and about how long a take runs, measured on the video card (2026-11-20:
 * 8 steps about 70 s a take, the 40 dense steps of Master 17 to 50 minutes).
 */
function presetWords(presets: ScriptsView['presets'], id: string, steps: number | null): string {
  const preset = presets.find((one) => one.id === id)
  const count = steps ?? preset?.steps ?? null
  const time = count === null ? '' : count <= 12 ? ', about a minute a take' : count <= 24 ? ', several minutes a take' : ', 15 minutes to most of an hour a take'
  return `${preset?.label ?? id}${count === null ? '' : `: ${count} steps`}${time}`
}

/** The values the profile's Instructions and State read (agent doc profiles/video-scripts); empty ones are null. */
export function profileValues(view: ScriptsView, jobs: readonly ImageJob[], running: (itemId: string) => boolean, focus = agentFocus(SCRIPTS_SUBJECT, view.session.id), limits: VideoLimits = DEFAULT_VIDEO_LIMITS, drawTags = false) {
  const { session, items } = view
  const adult = view.adultContent === true
  const derived = deriveScript(session, items, { adult })
  const story = session.story
  const byItem = new Map(items.map((item) => [item.id, item]))
  const drawingOld = (entity: ScriptsView['session']['entities'][number]) => entity.appearances.some((look) => look.drawings.some((drawing) => {
    const item = drawing.item ? byItem.get(drawing.item) : undefined
    return !!item && drawingStale(session, items, item) !== null
  }))
  // the World in full: a heading per kind, one line per entity with its card, voice, zones and the views drawn
  const drawn = (entity: ScriptsView['session']['entities'][number]) => {
    const views = [...new Set(entity.appearances.flatMap((look) => look.drawings.filter((drawing) => drawing.item).map((drawing) => `${drawing.view}${drawing.side ? ` (${drawing.side})` : ''}`)))]
    return `drawn: ${views.length ? views.join(', ') : 'not yet'}`
  }
  const entityLine = (entity: ScriptsView['session']['entities'][number]) => {
    const card = (length: number) => clip(entity.card, length) || '(no card yet)'
    if (entity.kind === 'character') {
      const looks = entity.appearances.slice(1).map((look) => look.label).filter(Boolean)
      return `- ${entity.name}, ${entity.age != null ? entity.age : '(no age)'}: ${card(180)} | voice: ${clip(entity.voice, 80) || '(no voice)'} | ${drawn(entity)}${drawingOld(entity) ? ' [drawing out of date]' : ''}${looks.length ? ` | looks: ${looks.join(', ')}` : ''}`
    }
    const drawingNote = `${drawn(entity)}${drawingOld(entity) ? ' [drawing out of date]' : ''}`
    if (entity.kind === 'place') return `- ${entity.name}: ${card(160)}${entity.zones.length ? ` | zones: ${entity.zones.map((zone) => zone.name).join(', ')}` : ''} | ${drawingNote}`
    return `- ${entity.name}: ${card(entity.kind === 'outfit' ? 120 : 100)} | ${drawingNote}`
  }
  const world = (Object.keys(PLURAL) as (keyof typeof PLURAL)[]).flatMap((kind) => {
    const own = session.entities.filter((entity) => entity.kind === kind)
    return own.length ? [`${PLURAL[kind]} (${own.length}):`, ...own.map(entityLine)] : []
  })
  // Bit's plan (done, the next open step, the rest) and notes, numbered
  const steps = session.memory?.plan ?? []
  const nextAt = steps.findIndex((step) => !step.done)
  const plan = steps.map((step, at) => `${at + 1}. ${step.done ? '[done]' : at === nextAt ? '[next]' : '[ ]'} ${step.text}`)
  const notes = (session.memory?.notes ?? []).map((note, at) => `${at + 1}. ${note.text}`)
  // the outline of the whole story with what is written of it, and the size the user asked for
  const outline = outlineEntries(session).map((one) => `${one.number}. [${one.written ? 'written' : 'to write'}] ${one.title}: ${clip(one.what, 200)}`)
  // the take a shot has chosen and its newest first frame, when finished: what Bit has to look at
  const seenOf = (shotId: string) => {
    const take = items.find((item) => item.kind === 'take' && item.state === 'ready' && item.id === session.shots.find((shot) => shot.id === shotId)?.chosenTake)
    return [['take', take], ['frame', firstFrameOf(items, shotId)]] as const
  }
  // every scene in full (who is there, where everyone starts and ends, each shot with its events); the earliest are made compact when over budget
  const states = scriptStates(session)
  const eventText = (event: ScriptsView['session']['shots'][number]['events'][number]) =>
    event.kind === 'line' ? `${nameOf(session, event.speaker)}${event.how.trim() ? ` (${event.how.trim()})` : ''}: "${event.text}"` : event.text.trim() || eventSentence(session, event)
  const sceneBlocks = session.scenes.map((scene, at) => {
    const own = session.shots.filter((shot) => shot.scene === scene.id)
    const place = scene.place ? nameOf(session, scene.place) : ''
    const present = scene.present.map((id) => nameOf(session, id)).filter(Boolean)
    const head = `Scene ${at + 1} "${scene.title}"${[place, scene.time].filter(Boolean).length ? ` — ${[place, scene.time].filter(Boolean).join(', ')}` : ''}${present.length ? ` · present: ${present.join(', ')}` : ''} · ${conditionsWords(scene)} · ${scene.sound?.trim() ? `sound: ${clip(scene.sound, 90)}` : '[no soundscape]'}`
    const ends = own.length ? [`  Ends: ${clip(stateSentences(session, states.get(own[own.length - 1].id)!.end).join(' '), 600)}`] : []
    const full = [head, own.length ? `  Starts: ${clip(stateSentences(session, states.get(own[0].id)!.start).join(' '), 600)}` : '  No shots yet.', ...own.flatMap((shot) => {
      const one = derived.get(shot.id)!
      const status = shotStatus(one, items, running)
      const problems = one.problems.slice(0, 3).map((problem) => `${problem.level}: ${problem.message} Fix: ${problem.fix}${problem.call ? `: ${problem.call}` : ''}`)
      // verdicts only while the script checks its work
      const marks = checksOf(session) ? seenOf(shot.id).flatMap(([what, item]) => item && checkMark(item) ? [`${what} ${checkMark(item)}`] : []).join('; ') : ''
      const camera = `${shot.camera.framing} · ${shot.camera.angle} · ${shot.camera.move}${shot.fresh ? ', fresh' : ''}${shot.continues ? ', continues' : ''}`
      const silent = !shot.sound?.trim() && !shot.events.some((event) => event.kind === 'line')
      const heard = shot.sound?.trim() ? ` · heard: ${clip(shot.sound, 100)}` : ''
      return [`  Shot ${one.number}${shot.name ? ` "${shot.name}"` : ''}, ${shot.seconds} s (its events take ${shotTime(shot.events).seconds} s), ${camera}, ${status}${status === 'stale' ? ' (take out of date)' : ''}${silent ? ' [no sound]' : ''}${marks ? ` [${marks}]` : ''}: ${shot.events.length ? clip(shot.events.map(eventText).join(' '), 400) : '[nothing happens yet: write its events with set_events]'}${heard}`, ...problems.map((text) => `    ${text}`)]
    }), ...ends].join('\n')
    const compact = [head, ...ends, ...own.map((shot) => `  Shot ${derived.get(shot.id)!.number}, ${shot.seconds} s, ${shotStatus(derived.get(shot.id)!, items, running)}`)].join('\n')
    return { full, compact }
  })
  // the earliest full scene (never the last two) turns compact while the scenes are over the budget
  const shown = sceneBlocks.map((block) => block.full)
  const total = () => shown.reduce((sum, text) => sum + text.length + 1, 0)
  for (let at = 0; at < sceneBlocks.length - 2 && total() > SCENES_BUDGET; at++) shown[at] = sceneBlocks[at].compact
  const scenes = shown
  const itemIds = new Set(items.map((item) => item.id))
  const label = new Map(items.map((item) => [item.id, item.label]))
  const work = jobs.filter((job) => itemIds.has(job.ownerId)).map((job) => {
    const percent = job.progress && job.progress.max > 0 ? ` ${Math.round(job.progress.value / job.progress.max * 100)}%` : ''
    return `${label.get(job.ownerId) ?? 'work'}: ${job.stage}${percent}`
  })
  // the newest work that failed, with the engine's own reason, so Bit says what really went wrong instead of guessing
  const failed = items.filter((item) => item.state === 'failed').sort((a, b) => b.createdAt - a.createdAt).slice(0, 6)
    .map((item) => `FAILED ${item.label}: ${clip(item.error ?? 'the engine gave no reason', 200)}`)
  // shots whose chosen take or first frame has no verdict from the model yet: Bit looks at them (look) and judges them (judge)
  const unchecked = session.shots.flatMap((shot) => {
    const waiting = checksOf(session) ? seenOf(shot.id).flatMap(([what, item]) => item && needsLook(item) ? [what] : []) : []
    const at = derived.get(shot.id)
    return waiting.length && at ? [`Shot ${at.number}${shot.name ? ` "${shot.name}"` : ''}: ${waiting.join(' and ')}`] : []
  })
  const drive = session.drive
  const next = drive ? driveNext(session, items, running, { adult }) : null
  const logline = [story.logline, story.style ? `Style: ${story.style}` : '', story.premise ? `Premise: ${clip(story.premise, 300)}` : ''].filter(Boolean).join(' ')
  return {
    session_name: session.name,
    // whether the workspace allows adult content (its NSFW setting): a flag the State words
    adult: adult ? 'on' : null,
    // the adult LoRAs set (for everyone, each character's own, the takes'), so Bit sees who gets which
    adult_loras: adult ? adultLoraLines(session) : null,
    focus: focusLine(focus, (area) => VIEW_LABELS[area] ?? area),
    flow: flowOf(session) === 'continuous'
      ? 'The script is continuous: every shot after a scene\'s first carries on from the take before it (its last frames, its sound and its references); takes render in story order one at a time, and no scene drawing is composed for a continued shot. A cut is a shot set fresh.'
      : 'Each shot starts from its own scene drawing.',
    engines: engineLines(session, adult),
    // set when the draw job's prompt style is tags: Bit writes Danbooru tags for every entity and look
    draw_tags: drawTags ? 'on' : null,
    draw_setup: jobLine(drawOn(session)),
    bare_setup: adult ? jobLine(bareOn(session)) : null,
    canvas: `${session.settings.canvas.width}×${session.settings.canvas.height}`,
    take_preset: presetWords(view.presets, session.settings.preset, session.settings.video?.steps ?? null),
    max_seconds: `${secondsLabel(limits.maxSeconds)} (${limits.maxFrames} frames)`,
    logline: logline || null,
    medium: session.story.medium?.trim() || null,
    plan: lines(plan),
    notes: lines(notes),
    outline: lines(outline),
    asked: askedWords(session.memory?.asked),
    world: lines(world),
    scenes: lines(scenes),
    voices: lines(session.entities.filter((one) => one.kind === 'character').map((one) => `${one.name}: ${one.voice?.trim() || '(no voice)'}`)),
    work: lines([...failed, ...work]),
    unchecked: lines(unchecked),
    // whether the script checks its work: Bit looks and judges only then
    checks: checksOf(session) ? 'on' : null,
    // who drives: how far Bit was asked to go and the user's words, then the next step and its call (`domain/drive.ts`)
    driving: drive ? `the drive runs, as far as ${SCOPE_WORDS[drive.until]}${drive.endless ? ' and then scene after scene until the user stops it' : ''}${drive.goal.trim() ? ` (the user's words: "${drive.goal.trim()}")` : ''}` : null,
    drive_next: drive ? (drive.halted ? `HALTED. ${drive.halted}` : driveLine(next)) : null,
    ...BRACES,
  }
}

/** The session's own overrides (`/sysprompt`, `/tools`), read fresh each turn. */
const overridesOf = async (services: Parameters<typeof scriptsBackend>[0], subjectId: string): Promise<AgentSessionOverrides> =>
  (await scriptsBackend(services).store.session(subjectId).catch(() => null))?.overrides ?? {}

export const scriptsAgent: AgentProfileAdapter = {
  sessionOverrides: overridesOf,
  // through the session's own write queue and change events (the page's caches refresh)
  saveSessionOverrides: async (services, subjectId, next) => { await scriptsBackend(services).service.change(subjectId, { type: 'overrides', overrides: next }, { by: 'agent', turn: currentAgentTurn() }) },
  // the script's edit job: Bit reads that engine's guide, rules, model page and LoRA pages
  imageInference: async (services, subjectId, docs: AgentDocs): Promise<ActiveImageInference> => {
    const session = await scriptsBackend(services).store.session(subjectId)
    if (!session) throw new Error('This script no longer exists.')
    const config = await scriptsInferenceConfig(session)
    if (services.resolveImageInference) return await services.resolveImageInference(config, docs)
    return (await import('~/server/image-inference/active')).resolveActiveImageInference(config, docs)
  },
  values: async (subject, services) => {
    const backend = scriptsBackend(services)
    const view = await backend.service.view(subject.id)
    if (!view) throw new Error('This script no longer exists.')
    return profileValues(view, backend.jobs.list(), (id) => backend.jobs.running(id), agentFocus(SCRIPTS_SUBJECT, subject.id), await videoLimits(), await jobChoice(view.session, 'draw').then((choice) => drawPromptStyle(choice)).then((style) => style === 'tags', () => false))
  },
}
