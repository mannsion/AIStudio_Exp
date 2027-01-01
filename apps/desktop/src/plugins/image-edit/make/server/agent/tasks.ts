import * as v from 'valibot'
import { defineTool, once, useConfiguredTool, type JsonValue } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import type { ImageModelOption } from '~/lib/image-inference/catalog'
import { engineRegistry } from '~/lib/engines'
import { lorasOfParameters, loraNames, stepsFromEntries } from '~/lib/image-inference/loras'
import { makeBackend } from '../context'
import { rateImage, verdictText, wantsContinue, wantsLearning, wantsRating, wantsSetupKept } from './rate'
import { clearLoraTree, turnInference } from './engine-tools'
import { loraPolicyOf, loraPolicyProblem } from '~/lib/image-inference/agent-use'
import { engineSummary } from '~/lib/image-inference/instructions'
import { changesBetween, configLabel, goalKey, materialChanges, setupLabel, type GoalHistoryEntry } from './judge'
import { attribute, bounded, emptyKnowledge, mergedPhrases, setupKey, upsertLesson, type Attribution, type Lesson } from './knowledge'
import { describeLoraSearch, endLoraSearch } from './lora-search'
import type {
  KnowledgeEntry, KnowledgeScope, LearnFeedback, ScratchImageMetadata, SessionTask, TaskAttempt, TaskSetupScore,
} from '~/plugins/image-edit/make/contracts/types'

/**
 * The task engine: `loop` (make N, or keep going until the user stops it; rated when the user asked for scores or for
 * learning, and a learning loop folds what moved each score into session knowledge) and `learn` (attempts at one skill
 * toward a target score, auto-rated or waiting for the user's feedback card) run entirely in code — the model only writes
 * prompts and calls the generating tools. `afterImage` advances the session's task after every finished image (called by
 * `generate`/`edit`) and returns what the model reads next: the score, the rater's problems and fixes, what moved the
 * score, the best so far, and — when one setup's scores stall — the models of the session's line not tried yet, so the
 * agent decides when to switch. `pending` is the note Conductor injects when the model stops with the task unfinished.
 * A task that ends (finished, stopped, or the turn ended under it) stays as the session's last task, so a loop or learn
 * toward the same goal or skill carries on from it.
 */

const DOC = 'toolsets/image-session'

type LoopTask = Extract<SessionTask, { kind: 'loop' }>
type LearnTask = Extract<SessionTask, { kind: 'learn' }>
type TaskStore = ReturnType<typeof makeBackend>['images']

type FeedbackWaiter = { resolve: (feedback: LearnFeedback) => void; reject: (reason: unknown) => void }
const waiters = new Map<string, FeedbackWaiter>()
const waitKey = (ownerId: string, imageId: string) => `${ownerId}:${imageId}`

/** Resolves a waiting manual-learn attempt with the user's feedback card; false when nothing waits on this image. */
export function submitFeedback(ownerId: string, imageId: string, feedback: LearnFeedback): boolean {
  const key = waitKey(ownerId, imageId)
  const waiter = waiters.get(key)
  if (!waiter) return false
  waiters.delete(key)
  waiter.resolve(feedback)
  return true
}

/** Ends a waiting manual-learn attempt without feedback (the task was stopped): the attempt fails with `reason`. */
function cancelFeedback(ownerId: string, imageId: string, reason: string) {
  const key = waitKey(ownerId, imageId)
  const waiter = waiters.get(key)
  if (!waiter) return
  waiters.delete(key)
  waiter.reject(new Error(reason))
}

function awaitFeedback(ownerId: string, imageId: string, signal: AbortSignal): Promise<LearnFeedback> {
  return new Promise((resolve, reject) => {
    const key = waitKey(ownerId, imageId)
    const onAbort = () => { waiters.delete(key); reject(new Error('The turn stopped while waiting for feedback.')) }
    waiters.set(key, {
      resolve: (feedback) => { signal.removeEventListener('abort', onAbort); resolve(feedback) },
      reject: (reason) => { signal.removeEventListener('abort', onAbort); reject(reason) },
    })
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

const listOf = (text: string | undefined) => (text ?? '').split(',').map((item) => item.trim()).filter(Boolean)
const round = (value: number) => Math.round(value * 10) / 10

/** A task as it ends: a learn task no longer waits for the user's score. */
const ended = (task: SessionTask): SessionTask => task.kind === 'learn' ? { ...task, awaiting: null } : task

/** The loop a new loop toward `goal` carries on from: the last task, when it is a loop toward the same goal. */
const resumedLoop = (last: SessionTask | null | undefined, goal: string): LoopTask | null =>
  last?.kind === 'loop' && goalKey(last.goal) === goalKey(goal) ? last : null

/** The learn task a new learn of `skill` carries on from: the last task, when it learned the same skill. */
const resumedLearn = (last: SessionTask | null | undefined, skill: string): LearnTask | null =>
  last?.kind === 'learn' && goalKey(last.skill) === goalKey(skill) ? last : null

/**
 * Ends the running task a new one replaces (a manual learn waiting for a score is cancelled). The running task becomes the
 * session's last task, unless the new one carries on from the last task (`prior`), which then stays. Returns what the
 * agent is told, or null when nothing ran.
 */
async function replaceRunning(context: ToolsetContext, store: TaskStore, running: SessionTask | null | undefined, prior: SessionTask | null): Promise<string | null> {
  if (!running) return null
  if (running.kind === 'learn' && running.awaiting) cancelFeedback(context.ownerId, running.awaiting, 'Another task replaced this one.')
  await store.finishTask(context.ownerId, prior ?? ended(running))
  return running.kind === 'loop' ? `the loop toward "${running.goal}"` : running.kind === 'learn' ? `learning "${running.skill}"` : `the LoRA search toward "${running.goal}"`
}

/** Registers `loop`, `learn` and `stop_task` for this turn (core, always offered: a task is how the agent gets repeat work done). */
export function registerTaskTools(context: ToolsetContext): void {
  const store = makeBackend(context.services).images
  const describe = (tool: string) => context.docs.render(DOC, `Tool: ${tool}`, {})

  useConfiguredTool(context, 'image-session', defineTool({
    name: 'loop',
    description: describe('loop'),
    input: v.strictObject({
      count: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))),
      // a long goal is cut to its start, never refused (a refused loop call stopped loops before)
      goal: v.optional(v.pipe(v.string(), v.trim(), v.transform((text) => text.slice(0, context.policies.images.judge.goalChars)))),
      rate: v.optional(v.boolean()),
      learn: v.optional(v.boolean()),
      subjects: v.optional(v.pipe(v.string(), v.maxLength(context.policies.validation.labelChars))),
      loras: v.optional(v.picklist(['keep', 'clear'])),
    }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const session = await store.get(context.ownerId)
      // the goal is what the user wants now: the agent's words for it, else (left out) the last loop's goal carried on, else
      // this request's own words; what the session started with never decides it
      const lastGoal = session?.lastTask?.kind === 'loop' ? session.lastTask.goal : ''
      const goal = (data.goal || lastGoal || context.request.trim()).slice(0, context.policies.images.judge.goalChars)
      if (!goal) return { output: { ok: false, error: 'Say what the loop works toward.' } }
      // a loop toward the goal the last task had carries on from it (its images, best and scoreboard)
      const prior = resumedLoop(session?.lastTask, goal)
      // The user's words decide whether images are scored (asked for scores, or to learn from each image); the model's
      // flags only narrow it (rate false) or add learning to a scored loop. Scoring needs a model that sees pictures. A
      // loop carrying on from a scored (learning) loop is scored (learned from) as that one was: the user started it so.
      const asked = wantsRating(context.request) || wantsLearning(context.request) || Boolean(prior && (prior.rate || prior.learn))
      const rate = asked && Boolean(context.images) && data.rate !== false
      const learn = rate && (wantsLearning(context.request) || data.learn === true || Boolean(prior?.learn))
      // the user said to keep the model, LoRAs and engine: they stay for the whole loop, learning included
      const keepSetup = wantsSetupKept(context.request)
      // LoRAs left from earlier work shape every image (their trigger words go into every prompt) and would teach the
      // loop about their style: a learning loop starts only once the agent has said whether they suit this goal
      const inUse = turnInference(context).get().loras.map((lora) => `${lora.title ?? lora.name.split('/').pop()} at ${lora.strength}${lora.triggerWords.length ? ` (puts "${lora.triggerWords.join(', ')}" in every prompt)` : ''}`)
      // the list is shown once per turn before an answer counts, so a "keep" written before seeing it never skips the question;
      // a LoRA policy other than free has already decided them (the user fixed them, or none is used)
      const agent = turnInference(context).get().agent
      const listed = inUse.join('\n')
      if (learn && inUse.length && !keepSetup && loraPolicyOf(agent) === 'free' && (shownLoras.get(context) !== listed || !data.loras)) {
        shownLoras.set(context, listed)
        return { output: { ok: false, loras_in_use: inUse, error: `Not started: these LoRAs shape every image of the loop. Do they suit "${goal}"? Call loop again with loras "keep" if they do, or "clear" to start without them (add suitable ones with add_base_lora).` } }
      }
      let cleared = false
      if (data.loras === 'clear' && inUse.length && !keepSetup) {
        const refused = loraPolicyProblem(agent, 'clearing the LoRAs')
        if (refused) return { output: { ok: false, error: refused } }
        if (!await clearLoraTree(context)) return { output: { ok: false, error: 'The LoRAs could not be cleared: the image settings cannot be changed here.' } }
        cleared = true
      }
      const replaced = await replaceRunning(context, store, session?.task, prior)
      // a loop is endless unless the user's own words give a number: the model never picks a count by itself
      const given = data.count !== undefined && USER_COUNT.test(context.request) ? data.count : undefined
      // a count given to a resumed loop is that many more images
      const count = prior && given !== undefined ? prior.done + given : given ?? null
      const task: SessionTask = {
        kind: 'loop', count, done: prior?.done ?? 0, goal, rate, learn, subjects: listOf(data.subjects),
        best: prior?.best ?? null, last: prior?.last ?? null, stale: prior?.stale ?? 0, setups: prior?.setups ?? [],
        ...(keepSetup ? { keepSetup: true } : {}), startedAt: Date.now(),
      }
      await store.setTask(context.ownerId, task)
      const mode = learn ? ', rated and learned from' : rate ? ', rated' : ''
      context.record({ kind: 'task', label: count !== null ? `Loop: ${count} × "${goal}"${mode}` : `Endless loop: "${goal}"${mode}`, status: 'done', detail: null, imageId: null })
      const note = asked && !context.images
        ? 'The model in use cannot see pictures, so these images are not rated: tell the user rating and learning need a model that takes images.'
        : !asked && (data.rate || data.learn) ? 'Not rated: the user did not ask for scores or for learning this time.' : null
      const resumed = prior
        ? `Carried on from the loop toward "${goal}": ${prior.done} made${prior.best ? `, best ${prior.best.score}/10 (${prior.best.image})` : ''}${data.count !== undefined ? `, ${data.count} more to make` : ''}.`
        : null
      const nextOne = prior ? 'next' : 'first'
      const first = rate ? `Generate the ${nextOne} image; every result then carries its score, the rater's problems and fixes, and the best so far.` : `Generate the ${nextOne} image.`
      // a loop that is not learning names the LoRAs in use too, where the agent decides whether they suit the goal
      const named = !cleared && !learn && !keepSetup && inUse.length
      return { output: {
        ok: true, task: 'loop', count: count ?? 'endless, until the user stops it', goal, rated: rate, learning: learn,
        ...(replaced ? { replaced } : {}), ...(resumed ? { resumed } : {}), ...(note ? { note } : {}),
        ...(keepSetup ? { setup: `kept as the user asked: ${engineSummary(turnInference(context).get())} stays for the whole loop; improve through the prompt (use_model and the LoRA tools refuse)` } : {}),
        ...(cleared ? { loras: 'cleared: the loop starts without LoRAs' } : named ? { loras_in_use: inUse } : {}),
        next: named ? `If a LoRA in use does not suit this goal, remove it first (remove_lora, clear_loras); then: ${first[0]!.toLowerCase()}${first.slice(1)}` : first,
      } }
    }),
  }))

  useConfiguredTool(context, 'image-session', defineTool({
    name: 'learn',
    description: describe('learn'),
    input: v.strictObject({
      skill: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(context.policies.validation.labelChars)),
      target: v.pipe(v.number(), v.minValue(0), v.maxValue(10)),
      mode: v.picklist(['auto', 'manual']),
      subjects: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(context.policies.validation.labelChars))),
    }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      if (data.mode === 'auto' && !context.images) return { output: { ok: false, error: 'Auto learning rates every attempt, and the model in use cannot see pictures: use mode "manual" (the user scores each attempt).' } }
      const session = await store.get(context.ownerId)
      const pin = { engine: turnInference(context).get().engine }
      // learning the same skill again carries on from where it stopped (its attempts, best and scoreboard)
      const prior = resumedLearn(session?.lastTask, data.skill)
      const scope: KnowledgeScope = { engine: pin.engine, families: [], subjects: listOf(data.subjects) }
      const replaced = await replaceRunning(context, store, session?.task, prior)
      const keepSetup = wantsSetupKept(context.request)
      const task: SessionTask = {
        kind: 'learn', skill: data.skill, target: data.target, mode: data.mode, scope,
        attempts: prior?.attempts ?? 0, best: prior?.best ?? null, last: prior?.last ?? null, awaiting: null,
        stale: prior?.stale ?? 0, setups: prior?.setups ?? [], ...(keepSetup ? { keepSetup: true } : {}), startedAt: Date.now(),
      }
      await store.setTask(context.ownerId, task)
      context.record({ kind: 'task', label: `Learning "${data.skill}" (target ${data.target}, ${data.mode})`, status: 'done', detail: null, imageId: null })
      const resumed = prior
        ? `Carried on from learning "${data.skill}": ${prior.attempts} attempts, ${prior.best ? `best ${prior.best.score}/10` : 'no score yet'}.`
        : null
      return { output: {
        ok: true, task: 'learn', skill: data.skill, target: data.target, mode: data.mode,
        ...(replaced ? { replaced } : {}), ...(resumed ? { resumed } : {}),
        next: prior ? `Generate attempt ${prior.attempts + 1}.` : 'Generate the first attempt.',
      } }
    }),
  }))

  useConfiguredTool(context, 'image-session', defineTool({
    name: 'stop_task',
    description: describe('stop_task'),
    input: v.strictObject({}),
    run: ({ toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const session = await store.get(context.ownerId)
      const task = session?.task
      if (!task) return { output: { ok: true, stopped: false } }
      // a LoRA search stops with its winner applied
      if (task.kind === 'loras') return { output: { stopped: true, ...await endLoraSearch(context, task, 'stopped') } }
      if (task.kind === 'learn' && task.awaiting) cancelFeedback(context.ownerId, task.awaiting, 'The task was stopped.')
      await store.finishTask(context.ownerId, ended(task))
      const best = task.best ? ` Best: ${task.best.score}/10 (${task.best.image}).` : ''
      context.record({ kind: 'task', label: `Task stopped${task.best ? ` · best ${task.best.score}/10` : ''}`, status: 'done', detail: null, imageId: task.best?.image ?? null })
      return { output: { ok: true, stopped: true, summary: `${task.kind === 'loop' ? `Loop stopped after ${task.done} images.` : `Learning "${task.skill}" stopped after ${task.attempts} attempts.`}${best}` } }
    }),
  }))
}

function goalEntry(meta: ScratchImageMetadata, score: number): GoalHistoryEntry {
  return { image: meta.id, label: meta.label, score, at: meta.finishedAt ?? Date.now(), prompt: meta.prompt, meta }
}

/** The setup an image was made with, from its own record: its model and LoRA tree. */
function setupOf(meta: ScratchImageMetadata): NonNullable<KnowledgeEntry['setup']> {
  const model = typeof meta.parameters.model === 'string' && meta.parameters.model ? meta.parameters.model : typeof meta.parameters.model_gguf === 'string' && meta.parameters.model_gguf ? meta.parameters.model_gguf : null
  return { model, loras: meta.loraTree ?? stepsFromEntries(lorasOfParameters(meta.parameters)) }
}

/** The setup an image was made with as the task's scoreboard names it: engine, model and LoRA tree. */
function setupScoreKey(context: ToolsetContext, meta: ScratchImageMetadata): Pick<TaskSetupScore, 'key' | 'label' | 'engine' | 'model'> {
  const engine = engineRegistry(context.catalog).forWorkflow(meta.workflow)
  const setup = setupOf(meta)
  const engineId = engine?.id ?? meta.workflow
  return { key: [engineId, setup.model ?? '', ...loraNames(setup.loras)].join('|'), engine: engineId, model: setup.model, label: setupLabel(meta, context.catalog) }
}

/** The LoRA list a learning loop asked about this turn (`loop`'s keep-or-clear question). */
const shownLoras = new WeakMap<ToolsetContext, string>()

/** Newest first, no repeats (case-insensitive). */
function merged(newer: readonly string[], older: readonly string[]): string[] {
  const seen = new Set<string>()
  return [...newer, ...older].filter((item) => { const key = item.toLowerCase().trim(); if (!key || seen.has(key)) return false; seen.add(key); return true })
}

type Progress = { best: TaskAttempt; last: TaskAttempt; stale: number; setups: TaskSetupScore[]; current: TaskSetupScore; newBest: boolean }

/**
 * A rated image's effect on the task's scoreboard: the best (a higher score replaces it), images since it improved by at
 * least `improvement`, and the per-setup tally (images, best, mean, last, images since that setup's best improved).
 */
function progressed(task: { best?: TaskAttempt | null; stale?: number; setups?: TaskSetupScore[] }, score: number, imageId: string, setup: Pick<TaskSetupScore, 'key' | 'label' | 'engine' | 'model'>, improvement: number): Progress {
  const best = task.best ?? null
  const improved = !best || score >= best.score + improvement
  const newBest = !best || score > best.score
  const setups = [...(task.setups ?? [])]
  const index = setups.findIndex((item) => item.key === setup.key)
  const before = index >= 0 ? setups[index] : null
  const images = (before?.images ?? 0) + 1
  const current: TaskSetupScore = {
    ...setup, images, best: Math.max(before?.best ?? 0, score), mean: round(((before?.mean ?? 0) * (images - 1) + score) / images), last: score,
    stale: !before || score >= before.best + improvement ? 0 : before.stale + 1,
  }
  if (index >= 0) setups[index] = current
  else setups.push(current)
  return { best: newBest ? { score, image: imageId } : best!, last: { score, image: imageId }, stale: improved ? 0 : (task.stale ?? 0) + 1, setups, current, newBest }
}

/** Words of a goal worth matching against model titles and tags. */
const goalWords = (goal: string) => [...new Set(goal.toLowerCase().split(/[^a-z0-9]+/).filter((word) => word.length > 3))]

/**
 * What the scoreboard says when a setup's scores stall: every `plateau` images without beating its own best. The model, LoRAs and
 * engine are the user's (/config) and never switch: a stall is worked through the prompt.
 */
async function switchAdvice(context: ToolsetContext, progress: Progress): Promise<string[]> {
  const { plateau } = context.policies.images.knowledge
  const { current } = progress
  if (current.stale >= plateau && current.stale % plateau === 0) {
    return [`The scores stalled: no image has beaten the best (${current.best}) in the last ${current.stale}. The model, LoRAs and engine are the user's and stay: change the prompt (what the best image got right, the fixes, one or two things at a time) and keep going.`]
  }
  return []
}

/** The score an attempt got: the rater's (auto) or the user's feedback card (manual), with what it said. */
async function scoreAttempt(context: ToolsetContext, task: LearnTask, imageId: string, attempts: number): Promise<{ score: number; said: string }> {
  const store = makeBackend(context.services).images
  if (task.mode === 'auto') {
    const verdict = await rateImage(context, imageId, task.skill, `Rating attempt ${attempts}`)
    return { score: verdict.score, said: verdictText(verdict) }
  }
  await store.setTask(context.ownerId, { ...task, attempts, awaiting: imageId })
  const waiting = context.record({ kind: 'feedback', label: `Attempt ${attempts}: waiting for your score`, status: 'running', detail: null, imageId, attempt: { index: attempts, best: task.best?.score ?? null, target: task.target } })
  try {
    const feedback = await awaitFeedback(context.ownerId, imageId, context.signal)
    await store.addJudgement(context.ownerId, imageId, {
      goal: task.skill, score: feedback.score, verdict: [feedback.right, feedback.wrong].filter(Boolean).join(' / '),
      strengths: feedback.right ? [feedback.right] : [], problems: feedback.wrong ? [feedback.wrong] : [], fixes: [], model: 'user', at: Date.now(),
    })
    context.update(waiting, { status: 'done', label: `Attempt ${attempts}: you scored it ${feedback.score}/10`, detail: [feedback.right, feedback.wrong].filter(Boolean).join(' / ') || null })
    return { score: feedback.score, said: [feedback.right && `Right: ${feedback.right}.`, feedback.wrong && `Wrong: ${feedback.wrong}.`].filter(Boolean).join(' ') }
  } catch (error) {
    context.update(waiting, { status: context.signal.aborted ? 'cancelled' : 'failed', detail: error instanceof Error ? error.message : String(error) })
    throw error
  } finally {
    const current = await store.get(context.ownerId)
    if (current?.task?.kind === 'learn' && current.task.awaiting === imageId) await store.setTask(context.ownerId, { ...current.task, awaiting: null })
  }
}

/**
 * Learning from one rated image: what moved the score since the previous one (attribution, only when the score moved by
 * at least `improvement` and something besides the seed changed, or for the first image), folded into the lesson's own
 * knowledge entry in code (the best image's setup, the phrases that helped or hurt, the newest evidence winning a phrase,
 * the causes). No other lesson is rewritten. Returns the lines for the tool result.
 */
async function learnFrom(context: ToolsetContext, input: {
  skill: string; scope: KnowledgeScope; target: number | null; attempts: number; score: number; said: string
  meta: ScratchImageMetadata; previous: TaskAttempt | null; best: TaskAttempt; reached: boolean
}): Promise<string[]> {
  const store = makeBackend(context.services).images
  const { improvement } = context.policies.images.knowledge
  const lines: string[] = []
  const concept = (await store.get(context.ownerId))?.concept ?? ''
  let found: Attribution = { causes: [], use: [], avoid: [] }
  const previousMeta = input.previous ? await store.metadata(context.ownerId, input.previous.image) : null
  const changes = input.previous && previousMeta?.status === 'complete'
    ? changesBetween(goalEntry(previousMeta, input.previous.score), input.meta, input.score, context.catalog)
    : { prompt: input.meta.prompt, made_with: configLabel(input.meta, context.catalog) }
  const first = !input.previous || previousMeta?.status !== 'complete'
  const moved = first || Math.abs(input.score - input.previous!.score) >= improvement
  if (!first && !materialChanges(changes)) lines.push('Same prompt and setup as the previous image (only the seed changed): the score difference is the seed, not a change.')
  else if (moved) {
    try {
      found = await attribute(context, { skill: input.skill, concept, score: input.score, previous: first ? null : input.previous!.score, verdict: input.said, changes })
      if (found.causes.length) lines.push(`What moved it: ${found.causes.join(' ')}`)
    } catch (error) {
      context.signal.throwIfAborted()
      const message = error instanceof Error ? error.message : String(error)
      context.record({ kind: 'knowledge', label: 'Attribution failed', status: 'failed', detail: message, imageId: input.meta.id })
      lines.push(`Attribution failed: ${message}`)
    }
  }

  // the lesson for this skill: the best image's setup, the phrases and causes gathered so far, newest first
  const session = await store.get(context.ownerId)
  const knowledge = session?.knowledge ?? emptyKnowledge()
  const existing = knowledge.entries.find((entry) => entry.skill.toLowerCase() === input.skill.toLowerCase() && JSON.stringify(entry.scope) === JSON.stringify(input.scope))
  const stored = input.best.image === input.meta.id ? input.meta : await store.metadata(context.ownerId, input.best.image)
  // the best image may be gone (the user yeeted it while the loop ran): the lesson then takes this image's setup
  const bestMeta = stored?.status === 'complete' ? stored : input.meta
  const lesson: Lesson = bounded({
    skill: input.skill, scope: input.scope, setup: setupOf(bestMeta),
    prompt: mergedPhrases(found, existing?.prompt ?? { use: [], avoid: [] }),
    causes: merged(found.causes, existing?.causes ?? []),
    evidence: { score: bestMeta === stored ? input.best.score : input.score, target: input.target, attempts: input.attempts, image: bestMeta.id, note: input.said ? input.said.slice(0, context.policies.validation.longTextChars) : null },
    status: input.reached ? 'learned' : 'learning',
  }, context.policies.images.knowledge)
  const changed = !existing || found.causes.length > 0 || found.use.length > 0 || found.avoid.length > 0 || setupKey(existing.setup ?? { model: null, loras: [] }) !== setupKey(lesson.setup!) || existing.status !== lesson.status
  // the lesson is its own entry, folded in by code; other lessons are untouched (the better one leads when applied)
  const { knowledge: next } = upsertLesson(knowledge, lesson)
  await store.updateKnowledge(context.ownerId, () => next)
  if (changed) context.record({ kind: 'knowledge', label: `Knowledge: ${input.skill}${lesson.status === 'learned' ? ' (learned)' : ''}`, status: 'done', detail: found.causes.join(' ') || null, imageId: null })
  return lines
}

/** What a finished image did to the running task: the lines the model reads, and the marker the chat groups the image by. */
export type TaskStep = {
  note: string
  loop?: { index: number; count: number | null }
  attempt?: { index: number; best: number | null; target: number }
  score?: number
  /** The task ended with this image (its count or its target reached). */
  ended: boolean
}

/**
 * Advances the session's task after a finished image; null when no task runs. Throws when scoring fails (the generating
 * tool reports it with the image it made).
 */
export async function afterImage(context: ToolsetContext, imageId: string): Promise<TaskStep | null> {
  const store = makeBackend(context.services).images
  const session = await store.get(context.ownerId)
  const task = session?.task
  // a LoRA search makes and rates its own images (try_loras); other images do not advance it
  if (!session || !task || task.kind === 'loras') return null
  const pin = { engine: turnInference(context).get().engine }
  const meta = await store.metadata(context.ownerId, imageId)
  if (!meta || meta.status !== 'complete') return null
  const { improvement } = context.policies.images.knowledge

  if (task.kind === 'loop') {
    const index = task.done + 1
    const loop = { index, count: task.count }
    const position = task.count === null ? `Image ${index}` : `Image ${index} of ${task.count}`
    const last = task.count !== null && index >= task.count
    if (!task.rate) {
      context.record({ kind: 'loop', label: position, status: 'done', detail: null, imageId, loop })
      if (last) { await store.finishTask(context.ownerId, { ...task, done: index }); return { note: `Loop done: ${index} of ${task.count}.`, loop, ended: true } }
      await store.setTask(context.ownerId, { ...task, done: index })
      return { note: `${position} done. Write prompt ${index + 1} and generate${task.count === null ? ' (the loop is endless: keep going until the user stops it, following any steering)' : ''}.`, loop, ended: false }
    }
    const verdict = await rateImage(context, imageId, task.goal, `Rating image ${index}`)
    const progress = progressed(task, verdict.score, imageId, setupScoreKey(context, meta), improvement)
    context.record({ kind: 'loop', label: `${position}: ${verdict.score}/10${progress.newBest ? ' · new best' : ''}`, status: 'done', detail: verdict.verdict || null, imageId, loop })
    const lines = [`${position}: ${verdict.score}/10${progress.newBest && index > 1 ? ' — a new best' : ''} (best ${progress.best.score}${progress.best.image === imageId ? '' : `, image ${progress.best.image}`}).`, verdictText(verdict)]
    if (task.learn) {
      lines.push(...await learnFrom(context, {
        skill: task.goal.slice(0, context.policies.validation.labelChars), scope: { engine: pin.engine, families: [], subjects: task.subjects ?? [] },
        target: null, attempts: index, score: verdict.score, said: verdictText(verdict), meta, previous: task.last ?? null, best: progress.best, reached: false,
      }))
    }
    lines.push(...await switchAdvice(context, progress))
    if (last) {
      await store.finishTask(context.ownerId, { ...task, done: index, best: progress.best, last: progress.last, stale: progress.stale, setups: progress.setups })
      lines.push(`Loop done: ${index} of ${task.count}. The best was ${progress.best.score}/10 (${progress.best.image}); tell the user which one and why.`)
      return { note: lines.filter(Boolean).join('\n'), loop, score: verdict.score, ended: true }
    }
    await store.setTask(context.ownerId, { ...task, done: index, best: progress.best, last: progress.last, stale: progress.stale, setups: progress.setups })
    lines.push(`Write prompt ${index + 1}: keep what the best image got right, apply the fixes, and change one or two things so the next score shows what helped${task.count === null ? '; the loop runs until the user stops it' : ''}.`)
    return { note: lines.filter(Boolean).join('\n'), loop, score: verdict.score, ended: false }
  }

  // learn: score the attempt, work out what moved the score, fold it into knowledge, and say what comes next
  const attempts = task.attempts + 1
  const { score, said } = await scoreAttempt(context, task, imageId, attempts)
  const progress = progressed(task, score, imageId, setupScoreKey(context, meta), improvement)
  const reached = progress.best.score >= task.target
  const attempt = { index: attempts, best: progress.best.score, target: task.target }
  context.record({ kind: 'attempt', label: `Attempt ${attempts}: ${score}/10 · best ${progress.best.score} · target ${task.target}`, status: 'done', detail: said || null, imageId, attempt })
  const lines = [`Attempt ${attempts}: ${score}/10 (best ${progress.best.score}, target ${task.target}).`, said]
  lines.push(...await learnFrom(context, { skill: task.skill, scope: task.scope, target: task.target, attempts, score, said, meta, previous: task.last, best: progress.best, reached }))
  if (reached) {
    await store.finishTask(context.ownerId, { ...task, attempts, best: progress.best, last: progress.last, awaiting: null, stale: progress.stale, setups: progress.setups })
    lines.push(`Learned "${task.skill}": ${progress.best.score} ≥ ${task.target}. The task is done; tell the user what made the difference.`)
    return { note: lines.filter(Boolean).join('\n'), attempt, score, ended: true }
  }
  lines.push(...await switchAdvice(context, progress))
  await store.setTask(context.ownerId, { ...task, attempts, best: progress.best, last: progress.last, awaiting: null, stale: progress.stale, setups: progress.setups })
  lines.push('Write the next attempt: keep what the best attempt got right, apply the fixes, and change one thing (a phrase, one LoRA, one strength, or the model when the scores stalled) so the score shows what helped.')
  return { note: lines.filter(Boolean).join('\n'), attempt, score, ended: false }
}

/** The turn ended: a loop or learn task belongs to the turn that started it, so it ends too (it stays as the last task). */
/** Turns started in a row to carry a loop on, by session, with the images it had then: a loop that makes nothing stops after a few. */
const carried = new Map<string, { tries: number; done: number }>()

export async function endTask(context: ToolsetContext): Promise<void> {
  const store = makeBackend(context.services).images
  const session = await store.get(context.ownerId)
  const task = session?.task
  if (!task) return
  // A loop only the user ends: the turn ended under it (the model answered, the model server crashed, a tool failed) without
  // the user's Stop. It stays running and a new turn carries it on, said in the chat with why; three turns in a row that make
  // no image stop it, with the reason.
  if (task.kind === 'loop' && !context.signal.aborted && (task.count === null || task.done < task.count)) {
    const last = carried.get(context.ownerId)
    const tries = last && last.done === task.done ? last.tries + 1 : 1
    if (tries <= 3) {
      carried.set(context.ownerId, { tries, done: task.done })
      const why = tries === 1 ? 'the turn ended while the loop was still running' : `the last ${tries - 1} turn${tries > 2 ? 's' : ''} made no image`
      setTimeout(() => {
        void import('~/server/agents/sessions').then(({ agentSessions }) => agentSessions.send({
          profileId: 'image-scratchpad', subjectId: context.ownerId,
          message: `(auto) Continue the loop toward "${task.goal.slice(0, 160)}": ${task.done} made so far. Carried on because ${why}.`,
        })).catch((error) => console.warn('[image loop] could not carry the loop on:', error instanceof Error ? error.message : error))
      }, 1500)
      return
    }
    carried.delete(context.ownerId)
  } else carried.delete(context.ownerId)
  if (task.kind === 'loras') { await endLoraSearch(context, task, 'ended with the turn'); return }
  if (task.kind === 'learn' && task.awaiting) cancelFeedback(context.ownerId, task.awaiting, 'The turn ended.')
  await store.finishTask(context.ownerId, ended(task))
}

/**
 * A task for the agent's State: what it is, how far, the best so far and how each setup tried has scored. `ended`: the task
 * a previous request ended with (a loop or learn call toward the same goal or skill carries on from it).
 */
export function describeTask(task: SessionTask, ended = false): string {
  if (task.kind === 'loras') return describeLoraSearch(task, ended)
  const lines = task.kind === 'loop'
    ? ended
      ? [`A loop toward "${task.goal}": ${task.done}${task.count === null ? '' : ` of ${task.count}`} made${task.learn ? ', rated and learned from' : task.rate ? ', rated' : ''}.`]
      : [`${task.count === null ? `Endless loop running (${task.done} made, until the user stops it)` : `Loop running: ${task.done} of ${task.count} made`} toward "${task.goal}"${task.learn ? '; every image is rated and learned from' : task.rate ? '; every image is rated' : ''}.`]
    : ended
      ? [`Learning "${task.skill}" (${task.mode}): ${task.attempts} attempts, target ${task.target}.`]
      : [`Learning "${task.skill}" (${task.mode}): ${task.attempts} attempts so far, target ${task.target}${task.awaiting ? ', waiting for the user\'s score' : ''}.`]
  if (task.best) lines.push(`Best so far: ${task.best.score}/10 (${task.best.image})${task.last && task.last.image !== task.best.image ? `; last ${task.last.score}/10` : ''}${task.stale ? `; ${task.stale} rated since the best improved` : ''}.`)
  if (task.setups?.length) lines.push(`Setups tried: ${task.setups.map((item) => `${item.label}: best ${item.best}, mean ${item.mean} over ${item.images}`).join(' | ')}.`)
  if (task.keepSetup) lines.push('The model, LoRAs and engine stay as the user asked: improve through the prompt only.')
  return lines.join('\n')
}

/**
 * The loop left from before, carried on in code when the request asks for it ("continue loop", "keep going", "loop until I
 * stop you") and no task runs: it becomes the running task again before the first image of the turn, so every image counts
 * toward it and its step notes keep the agent going, whether or not the agent called loop itself. A counted loop that had
 * finished goes on without a count. Returns the note for the tool result, or null when nothing was carried on.
 */
export async function resumeLastLoop(context: ToolsetContext): Promise<string | null> {
  if (!wantsContinue(context.request)) return null
  const store = makeBackend(context.services).images
  const session = await store.get(context.ownerId)
  const last = session?.lastTask
  if (!session || session.task || last?.kind !== 'loop') return null
  const finished = last.count !== null && last.done >= last.count
  const task: SessionTask = { ...last, count: finished ? null : last.count, startedAt: Date.now() }
  await store.setTask(context.ownerId, task)
  context.record({ kind: 'task', label: `${task.count === null ? 'Endless loop' : `Loop: ${task.count} ×`} carried on: "${task.goal}"`, status: 'done', detail: `${task.done} made so far`, imageId: null })
  return `Carried on the loop toward "${task.goal}" (${task.done} made so far${task.count === null ? ', endless until the user stops it' : `, ${task.count - task.done} more to make`}): every image counts toward it. Keep generating; only the user ends it.`
}

/** Words that give a count ("make 10", "five more", "a dozen"): only then does a loop stop by itself. */
const USER_COUNT = /\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|fifty|hundred|dozen|couple|few)\b/i

/** The note Conductor injects (the live window's `op: 'state'`) when the model stops while a task is unfinished. */
export async function pending(context: ToolsetContext): Promise<string | null> {
  const session = await makeBackend(context.services).images.get(context.ownerId)
  const task = session?.task
  if (!task) return null
  if (task.kind === 'loras') return `The LoRA search toward "${task.goal}" is not finished (${task.done} combinations tried${task.best ? `, best image ${task.best.score}/10` : ''}). Do not answer yet: call try_loras now for the next combination. Only the user ends it (stop_task when they ask).`
  if (task.kind === 'loop') {
    const next = task.done + 1
    const how = task.rate ? `write image ${next} from the last score's fixes and call generate now` : `write image ${next} and call generate now`
    return task.count === null
      ? `The endless loop is not finished (${task.done} made${task.best ? `, best ${task.best.score}/10` : ''}). Do not answer yet: ${how}. Only the user ends it.`
      : `The loop is not finished: ${task.done} of ${task.count} made. Do not answer yet: ${how}. Only the user ends it (stop_task when they ask).`
  }
  if (task.awaiting) return 'Waiting for the user\'s feedback card on the last attempt.'
  return `Learning "${task.skill}" is not finished: attempt ${task.attempts} scored ${task.last?.score ?? 'nothing yet'}, best ${task.best?.score ?? 'none yet'}, target ${task.target}. Do not answer yet: write attempt ${task.attempts + 1} from the last score's fixes and call generate now. Only the user ends it (stop_task when they ask).`
}
