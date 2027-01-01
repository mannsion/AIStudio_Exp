import type { AgentFocus } from '~/lib/agents/focus'
import { focusLine } from '~/lib/agents/focus'
import type { JsonValue } from '~/lib/json'
import { FOCUS_HOME, FOCUS_STUDIO } from '../../contracts/targets'
import {
  STAGE_LABELS, STAGES, pickedRun, stageBadge,
  type Character, type CharacterSummary, type Gate, type LiveState, type Metric, type Run, type RunFile, type StageId,
} from '../../contracts/types'
import { stageParams, type ParamSpec } from '../../domain/params'
// the design, views and sculpt settings register themselves with domain/params
import '../gen/params'
import { BADGE_LABELS, currentStep, formatNumber, formatParam, RUN_STATUS_LABELS, runProgress, staleReason, viewPictures } from '../../domain/view'

/**
 * What Bit reads about a character, in words and plain values: his State each turn and his tools' answers. Pure (the character and
 * its live state in, text and JSON out), so the State, the tools and tests/characters/agent-words.test.ts agree. Nothing here judges:
 * the numbers and checks are the ops' own, said as they are.
 */

/** Key numbers a stage line in the State carries, at most. */
export const STATE_NUMBERS = 6

const percent = (value: number | null) => value === null ? null : `${Math.round(value * 100)}%`
const unit = (value: string) => value ? ` ${value}` : ''

export const metricWords = (metric: Metric) => `${metric.label} ${formatNumber(metric.value)}${unit(metric.unit)}`
export const gateWords = (gate: Gate) =>
  `${gate.label} ${gate.ok ? 'held' : 'missed'} (${formatNumber(gate.value)}${unit(gate.unit)}, ${gate.comparison === '<=' ? 'at most' : 'at least'} ${formatNumber(gate.limit)}${unit(gate.unit)})${!gate.ok && gate.hint ? `: ${gate.hint}` : ''}`

/** A run's number in its stage: 1 for the oldest. */
export const runNumber = (character: Character, run: Run) => character.stages[run.stage].runs.findIndex((item) => item.id === run.id) + 1

/** A stage's line in the State: its state, its runs, and the picked run's key numbers and the checks that missed. */
export function stageLine(character: Character, stage: StageId): string {
  const runs = character.stages[stage].runs
  const picked = pickedRun(character, stage)
  const parts = [`${STAGE_LABELS[stage]} (${stage}): ${BADGE_LABELS[stageBadge(character, stage)].toLowerCase()}`]
  if (runs.length) parts.push(`${runs.length} run${runs.length === 1 ? '' : 's'}${picked ? `, run ${runNumber(character, picked)} picked` : ''}`)
  if (picked?.metrics.length) parts.push(picked.metrics.slice(0, STATE_NUMBERS).map(metricWords).join(', '))
  const failed = picked?.gates.filter((gate) => !gate.ok) ?? []
  if (failed.length) parts.push(`checks missed: ${failed.map((gate) => gate.label).join(', ')}`)
  return `- ${parts.join(' · ')}`
}

/** What runs now, in one line, or null. */
export function workingWords(live: LiveState | null): string | null {
  const run = live?.run
  const waiting = live?.queued.length ? `waiting: ${live.queued.map((item) => STAGE_LABELS[item.stage]).join(', ')}` : null
  if (!run) return waiting
  const step = currentStep(run)
  const total = percent(runProgress(run))
  const parts = [`${STAGE_LABELS[run.stage]} is ${RUN_STATUS_LABELS[run.status].toLowerCase()}${total ? ` (${total} of the run)` : ''}`]
  if (step) parts.push(`step ${run.steps.indexOf(step) + 1} of ${run.steps.length}: ${step.label}${step.progress !== null ? ` ${percent(step.progress)}` : ''}${step.note ? `, ${step.note}` : ''}`)
  if (waiting) parts.push(waiting)
  return parts.join(' · ')
}

/** The motions still waiting or working, by their words, in the order they were queued, or null (a Pending note names them so Bit follows to the last). */
export function motionsWaiting(character: Character): string | null {
  const left = character.stages.motion.runs.filter((run) => run.status === 'queued' || run.status === 'running')
  if (!left.length) return null
  return `motions to make: ${left.map((run) => `"${typeof run.params.words === 'string' ? run.params.words : 'a video'}" (${RUN_STATUS_LABELS[run.status].toLowerCase()})`).join(', ')}`
}

/** The stages whose picked run is out of date, with why. */
export function outOfDate(character: Character): string[] {
  return STAGES.flatMap((stage) => {
    const picked = pickedRun(character, stage)
    const why = picked ? staleReason(character, picked) : null
    return why ? [`- ${STAGE_LABELS[stage]}: ${why.replace(/^Out of date: /, '')}`] : []
  })
}

/** The checks that missed in the picked runs (measurements, not failures), and each stage's newest run when an error stopped it. */
export function failures(character: Character): string[] {
  return STAGES.flatMap((stage) => {
    const lines: string[] = []
    const picked = pickedRun(character, stage)
    for (const gate of picked?.gates ?? []) if (!gate.ok) lines.push(`- ${STAGE_LABELS[stage]}, picked run: ${gateWords(gate)}`)
    const newest = character.stages[stage].runs.at(-1)
    if (newest && newest.status === 'failed' && newest.id !== picked?.id) lines.push(`- ${STAGE_LABELS[stage]}, run ${runNumber(character, newest)} failed: ${newest.error ?? 'no reason given'}`)
    return lines
  })
}

/** The values the profile's Instructions and State read (agent doc profiles/characters); empty ones are null. */
export function characterValues(character: Character, live: LiveState | null) {
  const brief = character.brief
  const stale = outOfDate(character), failed = failures(character)
  return {
    name: character.name,
    description: brief.description.trim() || null,
    style: brief.style.trim() || null,
    height: `${formatNumber(brief.heightCm)} cm`,
    engine: brief.engine || null,
    stages: STAGES.map((stage) => stageLine(character, stage)).join('\n'),
    working: workingWords(live),
    out_of_date: stale.length ? stale.join('\n') : null,
    failed: failed.length ? failed.join('\n') : null,
  }
}

/** One character in Bit's list of the library: its name, how many stages are done, and the stage that works or stopped on an error. */
export function summaryLine(item: CharacterSummary): string {
  const done = STAGES.filter((stage) => item.stages[stage] === 'done').length
  const state = (badge: string) => STAGES.filter((stage) => item.stages[stage] === badge).map((stage) => STAGE_LABELS[stage])
  const parts = [`${item.name}: ${done} of ${STAGES.length} stages done`]
  if (state('running').length) parts.push(`working: ${state('running').join(', ')}`)
  if (state('queued').length) parts.push(`waiting: ${state('queued').join(', ')}`)
  if (state('failed').length) parts.push(`failed: ${state('failed').join(', ')}`)
  if (state('stale').length) parts.push(`out of date: ${state('stale').join(', ')}`)
  return `- ${parts.join(' · ')}`
}

/** What Bit is told of the whole library and of the character in front: the values his Instructions and State read (agent doc profiles/characters); empty ones are null. */
export interface LibraryInput {
  list: readonly CharacterSummary[]
  engines: readonly { id: string; label: string }[]
  /** The character in front, with its live state, and whether the user has its studio open. */
  front: { character: Character; live: LiveState | null; open: boolean } | null
  /** Every character that has work waiting or working, with its live state. */
  busy: readonly { name: string; live: LiveState | null }[]
  focus: AgentFocus | null
}

export function libraryValues(input: LibraryInput) {
  const { list, front } = input
  const line = (item: CharacterSummary) => `${summaryLine(item)}${front?.character.id === item.id ? ' · in front' : ''}`
  const busy = input.busy.flatMap((item) => workingWords(item.live) ? [`- ${item.name}: ${workingWords(item.live)}`] : [])
  const own = front ? characterValues(front.character, front.live) : { name: null, description: null, style: null, height: null, engine: null, stages: null, working: null, out_of_date: null, failed: null }
  return {
    count: String(list.length),
    characters: list.length ? [...list].sort((a, b) => b.updatedAt - a.updatedAt).map(line).join('\n') : null,
    engines: input.engines.length ? input.engines.map((engine) => `- ${engine.id} · ${engine.label}`).join('\n') : null,
    page: focusLine(input.focus, (area) => area === FOCUS_STUDIO ? 'a character\'s studio' : area === FOCUS_HOME ? 'the Characters page' : area),
    busy: busy.length ? busy.join('\n') : null,
    front: front?.character.name ?? null,
    front_open: front?.open ? 'yes' : null,
    ...own,
  }
}

// ---- Tool answers ---------------------------------------------------------------------------------------------------------------

/** A run in a tool's answer: its number, state, who made it, its settings, numbers, checks and error. */
export function runRecord(character: Character, run: Run, full = true): { [key: string]: JsonValue } {
  const stale = run.status === 'done' ? staleReason(character, run) : null
  return {
    run: runNumber(character, run), id: run.id, state: RUN_STATUS_LABELS[run.status].toLowerCase(), by: run.by === 'bit' ? 'Bit' : 'the user',
    ...character.stages[run.stage].picked === run.id ? { picked: true } : {},
    ...stale ? { out_of_date: stale } : {},
    settings: Object.fromEntries(Object.entries(run.params).map(([name, value]) => [name, formatParam(value)])),
    ...full ? {
      numbers: run.metrics.map(metricWords),
      checks: run.gates.map(gateWords),
    } : {
      missed_checks: run.gates.filter((gate) => !gate.ok).map((gate) => gate.label),
    },
    ...run.status === 'running' ? { step: workingWords({ characterId: character.id, run, queued: [], preview: null }) } : {},
    ...run.error ? { error: run.error } : {},
  }
}

/** The whole character for `read_character`: the brief, each stage with its picked run in full, and what runs now. */
export function characterRecord(character: Character, live: LiveState | null): { [key: string]: JsonValue } {
  return {
    name: character.name,
    brief: { description: character.brief.description, style: character.brief.style, height_cm: character.brief.heightCm, engine: character.brief.engine || 'the workspace default', adult: true },
    stages: STAGES.map((stage) => {
      const picked = pickedRun(character, stage)
      const newest = character.stages[stage].runs.at(-1)
      return {
        stage, label: STAGE_LABELS[stage], state: BADGE_LABELS[stageBadge(character, stage)].toLowerCase(), runs: character.stages[stage].runs.length,
        ...picked ? { picked: runRecord(character, picked) } : {},
        ...newest && newest.id !== picked?.id && newest.status !== 'done' ? { newest: runRecord(character, newest, false) } : {},
      }
    }),
    working: workingWords(live) ?? 'nothing runs',
  }
}

/**
 * A run of a stage named the ways Bit names one: its number (1 is the oldest), `picked`, `newest` (or `latest`, `last`), or its id.
 * Throws in words, naming the runs there are.
 */
export function runNamed(character: Character, stage: StageId, ref: string | number): Run {
  const runs = character.stages[stage].runs
  const there = runs.length ? `The ${STAGE_LABELS[stage].toLowerCase()} stage has runs 1 to ${runs.length}.` : `The ${STAGE_LABELS[stage].toLowerCase()} stage has no runs yet.`
  const text = String(ref).trim().toLowerCase().replace(/^run\s*/, '').replace(/^#/, '')
  let found: Run | null | undefined
  if (text === 'picked') found = pickedRun(character, stage)
  else if (['newest', 'latest', 'last'].includes(text)) found = runs.at(-1)
  else if (/^\d+$/.test(text)) found = runs[Number(text) - 1]
  else found = runs.find((run) => run.id.toLowerCase() === text)
  if (!found) throw new Error(`There is no run "${ref}" of the ${STAGE_LABELS[stage].toLowerCase()} stage. ${there}`)
  return found
}

/** A stage named by its id or its label ("Muscle and fat" is flesh). */
export function stageNamed(value: string): StageId {
  const text = value.trim().toLowerCase()
  const found = STAGES.find((stage) => stage === text || STAGE_LABELS[stage].toLowerCase() === text)
  if (!found) throw new Error(`There is no stage "${value}". The stages are ${STAGES.join(', ')}.`)
  return found
}

/** The design's pictures by the name `look` takes (`view=`), with the file role each is kept under. */
const DESIGN_PICTURES: Record<string, string> = { body: 'concept', portrait: 'portrait', hair: 'hair-picture' }

/**
 * The picture `look` shows for a run: the design's body picture (`view=` body, portrait or hair for its other two), the views' sheet of all ten (or one view by its camera id or label), a
 * grow stage's contact sheet (`look.png`); the hair stage's contact sheet once it has one, else what the hair model saw and drew
 * (`hair-preview`). Throws in words when the run has none.
 */
export function lookFile(run: Run, view?: string): RunFile {
  const images = run.files.filter((file) => file.kind === 'image')
  // the design makes up to three pictures: the body, the portrait (the head with the hair tied back) and the hair picture (the hair worn down)
  if (view && run.stage === 'design') {
    const wanted = view.trim().toLowerCase()
    const role = DESIGN_PICTURES[wanted]
    if (!role) throw new Error(`There is no design picture "${view}". The pictures are ${Object.keys(DESIGN_PICTURES).join(', ')}.`)
    const found = images.find((file) => file.role === role)
    if (!found) throw new Error(`This design run made no ${wanted} picture${wanted === 'hair' ? ' (a brief with a bald head, a close cut or no hair said draws none)' : wanted === 'portrait' ? ' (the engine cannot edit from a reference picture, or the run is not made yet)' : ''}.`)
    return found
  }
  if (view) {
    const wanted = view.trim().toLowerCase()
    // each view in the character's own colours, never the copy lifted for the sculptor
    const views = viewPictures(run.files, 'views').shown
    const found = views.find((item) => item.view.view?.toLowerCase() === wanted || item.view.label.toLowerCase() === wanted)
    if (!found) throw new Error(views.length ? `There is no view "${view}". The views are ${views.map((item) => item.view.view ?? item.view.label).join(', ')}.` : 'Only the views stage has views to look at one by one.')
    return found.file
  }
  const order = run.stage === 'design' ? ['concept'] : run.stage === 'views' ? ['sheet', 'view'] : run.stage === 'hair' ? ['look', 'hair-preview'] : ['look']
  for (const role of order) {
    const found = images.find((file) => file.role === role)
    if (found) return found
  }
  throw new Error(run.status === 'done' ? `This ${STAGE_LABELS[run.stage].toLowerCase()} run kept no picture to look at.` : `This run is ${RUN_STATUS_LABELS[run.status].toLowerCase()}: its picture shows once it is made.`)
}

/** A setting as the run_stage description lists it. */
const settingWords = (stage: StageId, spec: ParamSpec) => {
  const kind = spec.type === 'number' ? `number ${spec.min} to ${spec.max}` : spec.type === 'choice' ? `one of ${spec.choices.map((choice) => choice.value).join(', ')}`
    : spec.type === 'boolean' ? 'true or false' : spec.type === 'color' ? 'a colour like #a1b2c3' : `text up to ${spec.maxLength} characters`
  return `- ${stage}.${spec.name}: ${kind}, default ${formatParam(spec.default)}. ${spec.help}`
}

/** Every stage's settings, one per line (the run_stage tool's `settings` value). */
export function settingsWords(): string {
  return STAGES.flatMap((stage) => stageParams(stage).map((spec) => settingWords(stage, spec))).join('\n')
}

/**
 * A stage's settings from Bit's plain values: each name as the stage declares it, numbers and on/off as text taken as what they
 * are. Unknown names and wrong values are left to the runner's own check (domain/params `checkParams`), which says what is wrong.
 */
export function settingsOf(stage: StageId, input: Record<string, unknown> | undefined): Record<string, JsonValue> {
  const out: Record<string, JsonValue> = {}
  for (const [name, value] of Object.entries(input ?? {})) {
    const spec = stageParams(stage).find((item) => item.name === name)
    if (spec?.type === 'number' && typeof value === 'string' && value.trim() !== '' && Number.isFinite(Number(value))) out[name] = Number(value)
    else if (spec?.type === 'boolean' && typeof value === 'string' && /^(true|false|on|off)$/i.test(value.trim())) out[name] = /^(true|on)$/i.test(value.trim())
    else if (spec?.type === 'text' && typeof value === 'number') out[name] = String(value)
    else out[name] = value as JsonValue
  }
  return out
}

/** What a wait watches: the working run, its status, its step and the step's status, and the queue. A change of any ends a wait. */
export function waitKey(live: LiveState | null): string {
  const run = live?.run
  const step = run ? currentStep(run) : null
  return JSON.stringify([run?.id ?? null, run?.status ?? null, step?.id ?? null, step?.status ?? null, live?.queued.map((item) => item.runId) ?? []])
}

/** Whether the character has work waiting or working. */
export const isWorking = (live: LiveState | null) => Boolean(live?.run || live?.queued.length)
