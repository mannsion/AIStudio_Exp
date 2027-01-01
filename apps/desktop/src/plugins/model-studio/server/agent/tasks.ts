import { excerpt, type AgentToolResult, type JsonValue } from '~/server/agents/tools'
import type { AgentServices } from '~/server/agents/services'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import { verdictText } from '~/server/agents/judging'
import { matching } from '~/server/model-scout'
import type { ComponentRef, ExploreBest, ExploreForged, ExploreTrial, Feature, ForgeHunt, ForgeRender, ForgeSession, ForgeTask, RackLora, Signature } from '../../contracts/types'
import { EPSILON, pickCoverage, rankWhole } from '../../domain/attribution'
import { exploreLeaders, keepBest, nextExploreTrial, phaseOf } from '../../domain/explore'
import { causalDelta, huntComponents, seededRng, spearman, type HuntSample } from '../../domain/hunt'
import { componentKey, inside, moduleKey, outside, push, type Trace } from '../../domain/trace'
import { uuidv7 } from '~/lib/ids'
import { createDraftWithPreviews, previewSources, queuePreviews, retakeDraft } from '../drafts'
import {
  askTrait, backendOf, bySha, cancelOnAbort, finishedRenders, findLora, freshSeed, keepOnlyRack, mean, namesOf, rackEntry, rackWords, rateWhole, readRenders, readTrace,
  recordConcept, recordFingerprint, segmentMany, sessionOf, settle, sha256Of, shelf, traceRender, traceRenders, traitPicture, queueRenders, type ShelfEntry, type Trait,
} from './work'

/**
 * The forge agent's tasks: the explore search (the LoRA combinations toward the concept, one trial per call) and the trait
 * hunt (renders of a trait across prompts and sampled strengths, each rated on its mask crop and traced, then the
 * components whose push tracks the score and a causal check). Both are carried on by Conductor's pending note, like the
 * image agent's `try_loras`: one step per call, progress kept in the session (`task`, the hunt document), so a stopped turn
 * or a restart loses nothing. A task ends when the user stops it, its count is reached, nothing is left, or its turn ends.
 */

type ExploreTask = Extract<ForgeTask, { kind: 'explore' }>

/** Seeds per explore trial (the same for every trial, so only the rack differs), and renders per hunt batch. */
const EXPLORE_SEEDS = 2
const HUNT_BATCH = 6
/** The id of a hunt's trait feature on every one of its renders (a fixed UUID: the store names mask files by feature id). */
export const TRAIT_ID = '00000000-0000-7000-8000-000000000000'
/** A hunt analyzes only with this many rated, traced renders. */
const MIN_SAMPLES = 8
/** The components a hunt keeps the best of before the permutation test, and the negatives it reports. */
const CANDIDATES = 1500
const NEGATIVES = 8
/** Held-out pairs of a causal check when the hunt kept no prompts back. */
const CAUSAL_PAIRS = 4

const round2 = (value: number) => Math.round(value * 100) / 100

async function setTask(context: ToolsetContext, task: ForgeTask | null, last?: ForgeTask | null): Promise<void> {
  await backendOf(context).store.updateSession(context.ownerId, (session) => ({ ...session, task, ...(last !== undefined ? { lastTask: last } : {}) }))
}

/** The task a session is running now, if any. */
export async function runningTask(context: ToolsetContext): Promise<ForgeTask | null> {
  return (await backendOf(context).store.session(context.ownerId))?.task ?? null
}

const titleOf = (entries: readonly ShelfEntry[], sha256: string) => bySha(entries, sha256)?.option.title ?? sha256.slice(0, 8)
const trialWords = (trial: ExploreTrial, entries: readonly ShelfEntry[]) => trial.rack.map((item) => `${titleOf(entries, item.sha256)} ${item.strength}`).join(' + ') || 'no LoRAs'

/** The explored racks best first, as the agent and the user read them. */
export function exploreBoard(task: Pick<ExploreTask, 'trials'>, entries: readonly ShelfEntry[], size = 5): string[] {
  return exploreLeaders(task.trials, size).map((trial, index) => `${index + 1}. ${trialWords(trial, entries)}: ${trial.score}/10 (renders ${trial.renders.join(', ')})`)
}

// ---- Explore ----

const goalWords = (goal: string) => [...new Set(goal.toLowerCase().split(/[^\p{L}\p{N}]+/u).filter((word) => word.length > 2))]

/** The LoRAs an exploration tries: the installed ones whose titles, tags and trigger words speak most for the concept, up to the policy's candidates. */
function explorePool(context: ToolsetContext, concept: string, entries: readonly ShelfEntry[]): string[] {
  const words = goalWords(concept)
  const relevance = (entry: ShelfEntry) => words.filter((word) => `${entry.option.title} ${(entry.option.tags ?? []).join(' ')} ${entry.option.triggerWords.join(' ')}`.toLowerCase().includes(word)).length
  return entries.filter((entry) => entry.sha256).map((entry, index) => ({ entry, index }))
    .sort((a, b) => relevance(b.entry) - relevance(a.entry) || a.index - b.index)
    .slice(0, context.policies.images.loraSearch.candidates).map((item) => item.entry.sha256!)
}

export type ExploreInput = { budget?: number; loras?: string[]; query?: string; all?: boolean; forge?: boolean; seeds?: number }

/** A mining run's pool: the LoRAs named (a name, hash or prefix, else as search words), the shelf search, or every one; bounded by `studio.explore.poolMax`. */
function minePool(context: ToolsetContext, entries: readonly ShelfEntry[], input: ExploreInput): { shas: string[]; source: string; missing: string[]; capped: boolean } {
  const usable = entries.filter((entry) => entry.sha256)
  const picked: ShelfEntry[] = []
  const add = (list: readonly ShelfEntry[]) => { for (const entry of list) if (!picked.includes(entry)) picked.push(entry) }
  const asEntries = (query: string) => matching(usable.map((entry) => entry.option), query).map((option) => usable.find((entry) => entry.option === option)!)
  const missing: string[] = []
  const sources: string[] = []
  if (input.loras?.length) {
    for (const text of input.loras) {
      let found: ShelfEntry[]
      try { found = [findLora(usable, text)] } catch { found = asEntries(text) }
      if (found.length) add(found); else missing.push(text)
    }
    sources.push(`${input.loras.length} named LoRAs`)
  }
  if (input.query?.trim()) { add(asEntries(input.query)); sources.push(`shelf matching "${input.query.trim()}"`) }
  if (input.all) { add(usable); sources.push(`all ${usable.length} shelf LoRAs`) }
  const max = context.policies.studio.explore.poolMax
  return { shas: picked.slice(0, max).map((entry) => entry.sha256!), source: sources.join(' + '), missing, capped: picked.length > max }
}

const loraList = (items: readonly { sha256: string; strength: number }[], entries: readonly ShelfEntry[]) => items.map((item) => ({ sha256: item.sha256, lora: titleOf(entries, item.sha256), strength: item.strength }))

/** Sets the session's rack (what the user watches swap), within the rack's limit. */
async function swapRack(context: ToolsetContext, rack: RackLora[]): Promise<RackLora[]> {
  let previous: RackLora[] = []
  await backendOf(context).store.updateSession(context.ownerId, (session) => { previous = session.rack; return { ...session, rack: rack.slice(0, context.policies.studio.rackMax) } })
  return previous
}

/** Changes the explore task of the given start wherever the session keeps it (running or last). */
async function patchExplore(context: ToolsetContext, startedAt: number, change: (task: ExploreTask) => ExploreTask): Promise<void> {
  const patch = <T extends ForgeTask | null | undefined>(task: T): T => task?.kind === 'explore' && task.startedAt === startedAt ? change(task) as unknown as T : task
  await backendOf(context).store.updateSession(context.ownerId, (session) => ({ ...session, task: patch(session.task), lastTask: patch(session.lastTask) }))
}

/** A task that has no kept best (an older one) gets its best trial's top-rated render as its best. */
async function withBest(context: ToolsetContext, task: ExploreTask, entries: readonly ShelfEntry[]): Promise<ExploreTask> {
  if (task.best) return task
  const winner = exploreLeaders(task.trials, 1)[0]
  if (!winner?.renders.length) return task
  const renders = (await readRenders(context, winner.renders)).filter((render) => render.status === 'complete' && render.scores.concept !== null)
  const top = renders.sort((a, b) => b.scores.concept! - a.scores.concept!)[0]
  if (!top) return task
  return { ...task, best: { render: top.id, score: top.scores.concept!, trial: winner.key, rack: winner.rack.map((item) => ({ sha256: item.sha256, name: titleOf(entries, item.sha256), strength: item.strength })), seed: top.recipe.seed, at: Date.now() } }
}

/** The explore search ends: the best rack becomes the session's rack, the search stays as the last task; a mining run forges its best rack when it ran to the end (`mine`). */
export async function endExplore(context: ToolsetContext, task: ExploreTask, why: string, mine = false): Promise<Record<string, JsonValue>> {
  const entries = await shelf(context).catch(() => [] as ShelfEntry[])
  task = await withBest(context, task, entries)
  const winner = exploreLeaders(task.trials, 1)[0]
  // the rack it ends on is the best render's, not the best trial's mean
  const target = task.best?.rack ?? winner?.rack.map((item) => ({ sha256: item.sha256, name: titleOf(entries, item.sha256), strength: item.strength })) ?? []
  let applied: string | null = null
  if (target.length) {
    const rack: RackLora[] = target.flatMap((item) => { const entry = bySha(entries, item.sha256); return entry ? [rackEntry(entry, item.strength)] : [] })
    if (rack.length) {
      await swapRack(context, rack)
      applied = rackWords(rack.slice(0, context.policies.studio.rackMax))
    }
  } else if (!task.best && !winner && task.startRack) {
    // nothing was rated: the rack goes back to how the search found it
    await swapRack(context, task.startRack)
    applied = task.startRack.length ? rackWords(task.startRack.slice(0, context.policies.studio.rackMax)) : 'empty again'
  }
  await setTask(context, null, task)
  const none = task.trials.find((trial) => !trial.rack.length && trial.score !== null)
  const bestWords = task.best ? `${task.best.rack.map((item) => `${item.name} ${item.strength}`).join(' + ') || 'no LoRAs'}: ${task.best.score}/10` : null
  context.record({
    kind: 'explore', label: `Explore ${why}${bestWords ? ` · best ${bestWords}` : winner ? ` · best ${trialWords(winner, entries)}, ${winner.score}/10` : ''}`, status: 'done',
    detail: applied ? `The rack is now ${applied}.` : null, imageId: task.best?.render ?? winner?.renders[0] ?? null,
  })
  let mined: Record<string, JsonValue> | null = null
  let mineFailed: string | null = null
  // the base model alone scored best: no LoRA beat it, so there is nothing to forge (a result, not a failure)
  const baseWon = Boolean(task.best && !task.best.rack.length)
  if (mine && task.mine?.forge && !baseWon) {
    if (task.best) {
      const forged = await mineBest(context, task, entries)
      if ('error' in forged) mineFailed = forged.error; else mined = forged.mined
    } else mineFailed = 'No trial was rated, so there is no best render to mine.'
  }
  return {
    ok: true, done: why, trial: task.trials.length, budget: task.budget, leaderboard: exploreBoard(task, entries),
    ...(winner ? { winner: `${trialWords(winner, entries)}: ${winner.score}/10${none && winner !== none ? ` (no LoRAs: ${none.score}/10)` : ''}` } : {}),
    best: task.best ? { render: task.best.render, score: task.best.score, seed: task.best.seed, trial: task.best.trial, rack: loraList(task.best.rack, entries) } : null,
    rack: loraList(target, entries),
    ...(mined ? { mined } : {}), ...(mineFailed ? { mine_failed: mineFailed } : {}),
    ...(baseWon && task.mine?.forge ? { nothing_to_mine: `No LoRA beat the base model (${task.best!.score}/10), so there is nothing to forge.` } : {}),
    tell: mined
      ? 'Tell the user the best render (its score and recipe), that a draft LoRA was mined from it with its Save form filled and how its preview scored; they save it themselves.'
      : baseWon
        ? 'Tell the user no LoRA beat the base model on this concept (its score, and the best LoRA rack\'s), so there was nothing to forge.'
        : 'Tell the user the best render and its recipe (the LoRAs and strengths), how far it beat no LoRAs and the runner-up.',
  }
}

/** Whether any module of the trace's LoRAs pushed at all (in any step). */
const pushes = (trace: Trace): boolean => trace.push !== null && trace.header.loras.some((lora, l) => lora.modules.some((_, m) => {
  for (let step = 0; step < trace.header.steps; step++) if (push(trace, l, m, step) > 0) return true
  return false
}))

const rankFor = (context: ToolsetContext, extra: readonly { ref: ComponentRef }[]): number | null => {
  const counts = new Map<string, number>()
  for (const { ref } of extra) { const key = moduleKey(ref.block, ref.module); counts.set(key, (counts.get(key) ?? 0) + 1) }
  const exact = Math.max(0, ...counts.values())
  return exact > context.policies.studio.forge.rankMax ? context.policies.studio.forge.rankMax : null
}

const conceptName = (goal: string, chars: number) => {
  const words = goal.split(/[^\p{L}\p{N}]+/u).filter(Boolean).slice(0, 4).join(' ')
  return (words.charAt(0).toUpperCase() + words.slice(1)).slice(0, Math.max(1, chars - 8)).trim()
}

/**
 * Mines the best render into a LoRA: its trace ranks every component of its LoRAs by whole-image push, the top ones up to
 * a share of the total (`studio.explore.mine.coverage`, the next share when the preview falls short) become a draft taking
 * them at their LoRA's strength, previewed on the best render's seed and rated; the draft's Save form is filled for the user.
 */
type Mined = { mined: Record<string, JsonValue> } | { error: string }

async function mineBest(context: ToolsetContext, task: ExploreTask, entries: readonly ShelfEntry[]): Promise<Mined> {
  const backend = backendOf(context)
  const mine = context.policies.studio.explore.mine
  const validation = context.policies.validation
  const best = task.best!
  const activity = context.record({ kind: 'forge', label: 'Mining the best rack into a LoRA', status: 'running', detail: null, imageId: best.render })
  let forged: ExploreForged = { state: 'running', draft: null, coverage: 0, preview: null, previewScore: null, error: null }
  const mark = (next: ExploreForged) => { forged = next; return patchExplore(context, task.startedAt, (current) => ({ ...current, mine: { source: current.mine?.source ?? task.mine?.source ?? '', forge: true, forged: next } })) }
  try {
    await mark(forged)
    const render = (await readRenders(context, [best.render]))[0]
    if (!render || render.status !== 'complete') throw new Error('The best render is gone.')
    context.update(activity, { detail: render.trace ? 'Reading its trace' : 'Tracing the best render' })
    let trace = await readTrace(context, (render.trace ? render : await traceRender(context, render.id)).id)
    let ranked = rankWhole(trace)
    // A trace made before the tracer recorded the global layers' components shows a LoRA whose effect lives there (the time
    // embedding, the modulation, the input and output layers) pushing with no component to pick: the render is traced again.
    if (!ranked.length && render.trace && pushes(trace)) {
      context.update(activity, { detail: 'Tracing the best render again' })
      trace = await readTrace(context, (await traceRender(context, render.id)).id)
      ranked = rankWhole(trace)
    }
    if (!ranked.length) throw new Error('No component of the best rack pushed in the best render, so there is nothing to mine.')
    const strengths = new Map([...trace.header.loras.map((lora) => [lora.sha256, lora.strength] as const), ...best.rack.map((item) => [item.sha256, item.strength] as const)])
    let draftId: string | null = null
    let covered = 0
    let picked: ReturnType<typeof pickCoverage> = []
    for (const [at, coverage] of mine.coverage.entries()) {
      picked = pickCoverage(ranked, coverage, mine.componentsMax)
      covered = picked.reduce((sum, item) => sum + item.share, 0)
      const extra = picked.map((item) => ({ ref: item.ref, scale: strengths.get(item.ref.sha256) ?? 1 }))
      const sources = [...new Set(picked.map((item) => item.ref.sha256))].map((sha256) => {
        const entry = bySha(entries, sha256)
        if (!entry) throw new Error('A LoRA of the best rack is not installed any more.')
        return rackEntry(entry, 1)
      })
      context.update(activity, { detail: `${picked.length} components carrying ${Math.round(covered * 100)}% of the push` })
      const session = await sessionOf(context)
      let previews: string[]
      if (!draftId) {
        const made = await createDraftWithPreviews(backend, session, { parts: [], extra, rank: rankFor(context, extra), form: { name: `${conceptName(task.goal, validation.nameChars)} (mined)` }, sources, seeds: [best.seed] })
        draftId = made.draft
        previews = made.previews
      } else {
        await retakeDraft(backend, session.id, draftId, extra, rankFor(context, extra))
        previews = await queuePreviews(backend, session, draftId, previewSources(sources), [best.seed])
      }
      if (!previews.length) throw new Error('No preview could be queued: the session has no concept.')
      cancelOnAbort(context, previews)
      await settle(context)
      const { complete, failed: failures } = await finishedRenders(context, previews)
      if (!complete.length) throw new Error(`The draft's preview did not finish: ${failures[0]?.error ?? 'unknown'}.`)
      const verdict = await rateWhole(context, complete[0], task.goal, 'Rating the mined LoRA')
      await recordConcept(context, complete[0].id, verdict)
      await mark({ state: 'running', draft: draftId, coverage: round2(covered), preview: complete[0].id, previewScore: verdict.score, error: null })
      if (verdict.score >= best.score - mine.tolerance || at === mine.coverage.length - 1) break
    }
    // the Save form, filled for the user
    const parents = best.rack.filter((item) => picked.some((component) => component.ref.sha256 === item.sha256))
    const parentEntries = parents.flatMap((item) => { const entry = bySha(entries, item.sha256); return entry ? [entry] : [] })
    const triggers = [...new Set(parentEntries.flatMap((entry) => entry.option.triggerWords))].filter((word) => word.length <= validation.tagChars).slice(0, validation.tagCount)
    const tags = [...new Set([...parentEntries.flatMap((entry) => entry.option.tags ?? []), 'mined'])].filter((tag) => tag.length <= validation.tagChars).slice(0, validation.tagCount)
    const description = `Mined from ${parents.map((item) => `${item.name} ${item.strength}`).join(', ')}. Concept: ${excerpt(task.goal, 200)} Best render ${best.score}/10 on seed ${best.seed}; the draft keeps ${Math.round(covered * 100)}% of their push${forged.previewScore !== null ? ` (its preview scored ${forged.previewScore}/10)` : ''}.`.slice(0, validation.descriptionChars)
    const draft = (await sessionOf(context)).drafts.find((item) => item.id === draftId)!
    const examples = (await readRenders(context, [forged.preview, best.render].filter((id): id is string => id !== null))).filter((item) => item.status === 'complete').map((item) => item.id)
    const form = { name: draft.form.name, description, triggers, tags, strength: 1, examples }
    await backend.store.updateSession(context.ownerId, (current) => ({ ...current, drafts: current.drafts.map((item) => item.id === draftId ? { ...item, form, updatedAt: Date.now() } : item) }))
    await mark({ ...forged, state: 'done', coverage: round2(covered) })
    context.update(activity, { status: 'done', label: `Mined a LoRA from the best render (${forged.previewScore}/10 against ${best.score}/10)`, detail: `${picked.length} components`, imageId: forged.preview })
    return { mined: { draft: draftId!, preview: forged.preview, preview_score: forged.previewScore, best_score: best.score, coverage: forged.coverage, form: 'filled' } }
  } catch (error) {
    context.signal.throwIfAborted()
    const message = error instanceof Error ? error.message : String(error)
    await mark({ ...forged, state: 'failed', error: message }).catch(() => {})
    context.update(activity, { status: 'failed', detail: message })
    return { error: message }
  }
}

/** One explore trial: starts the search or carries it on, renders and rates the next rack, and says what to call next. */
export async function exploreStep(context: ToolsetContext, input: ExploreInput): Promise<AgentToolResult> {
  const failed = (error: string): AgentToolResult => ({ output: { ok: false, error } })
  if (!context.images) return failed('Exploring rates every render by sight, and the model in use does not see pictures. Tell the user it needs a model that takes images (a model that takes pictures, chosen in Settings › AI Providers); do not explore by hand.')
  const { store } = backendOf(context)
  const policy = context.policies.studio.explore
  const session = await sessionOf(context)
  const entries = await shelf(context)
  const mining = !!(input.loras?.length || input.query?.trim() || input.all)
  const budgetOf = (wanted: number | undefined, fallback: number) => Math.max(1, Math.min(policy.budgetMax, wanted ?? fallback))
  let task = session.task?.kind === 'explore' ? session.task : null
  let started: string | null = null

  // forge asked of a search that is over: its best rack becomes the draft
  if (!task && input.forge && !mining && session.lastTask?.kind === 'explore') {
    const last = await withBest(context, session.lastTask, entries)
    if (!last.best) return failed('That search has no rated render to mine: explore first.')
    if (!last.best.rack.length) return { output: { ok: true, done: 'nothing to mine', nothing_to_mine: `No LoRA beat the base model (${last.best.score}/10), so there is nothing to forge.`, tell: 'Tell the user no LoRA beat the base model on this concept, so there is nothing to forge.' } }
    if (last.mine?.forged?.state === 'done') return { output: { ok: true, done: 'already mined', mined: { draft: last.mine.forged.draft, preview: last.mine.forged.preview, preview_score: last.mine.forged.previewScore, best_score: last.best.score, coverage: last.mine.forged.coverage, form: 'filled' }, tell: 'Tell the user the draft is ready and its Save form is filled.' } }
    const marked: ExploreTask = { ...last, mine: { source: last.mine?.source ?? 'the earlier search', forge: true } }
    await patchExplore(context, last.startedAt, () => marked)
    const forged = await mineBest(context, marked, entries)
    return { output: 'error' in forged ? { ok: true, best: { render: last.best.render, score: last.best.score, rack: loraList(last.best.rack, entries) }, mine_failed: forged.error } : { ok: true, done: 'mined', best: { render: last.best.render, score: last.best.score, rack: loraList(last.best.rack, entries) }, mined: forged.mined, tell: 'Tell the user the best render and recipe, that the draft LoRA was mined from it with its Save form filled; they save it themselves.' } }
  }

  if (task && input.forge !== undefined && (task.mine?.forge ?? false) !== input.forge) {
    task = { ...task, mine: { source: task.mine?.source ?? 'concept-relevant LoRAs', forge: input.forge } }
    await setTask(context, task)
  }
  if (!task) {
    if (!session.concept.prompt.trim()) return failed('Set the concept first (concept): every trial renders it.')
    const pool = mining ? minePool(context, entries, input) : null
    if (pool && !pool.shas.length) return failed(`None of those LoRAs is on the shelf${pool.missing.length ? ` (${pool.missing.join(', ')})` : ''}: shelf lists what is installed, and scout_models can find more.`)
    // the same goal carries on; a mining run only when its pool is the very same LoRAs (another rack of three is another search)
    const samePool = (shas: readonly string[]) => !pool || (shas.length === pool.shas.length && pool.shas.every((sha) => shas.includes(sha)))
    const last = session.lastTask?.kind === 'explore' && session.lastTask.goal === session.concept.prompt && samePool(session.lastTask.pool) ? session.lastTask : null
    if (last) {
      task = { ...last, budget: last.trials.length + budgetOf(input.budget, pool || last.mine ? policy.budgetMax : policy.budget), startedAt: Date.now(), best: last.best ?? null, startRack: last.startRack ?? session.rack, mine: input.forge === undefined ? (last.mine ? { source: last.mine.source, forge: last.mine.forge } : undefined) : { source: last.mine?.source ?? 'concept-relevant LoRAs', forge: input.forge } }
      if (!task.mine) delete task.mine
      started = `Carried on from the earlier search: ${last.trials.length} racks tried${last.best ? `, best ${last.best.score}/10 kept` : ''}.`
    } else {
      const shas = pool ? pool.shas : explorePool(context, session.concept.prompt, entries)
      if (!shas.length) return failed('No Qwen-Image LoRA is installed to try; scout_models can find some.')
      task = {
        kind: 'explore', goal: session.concept.prompt, budget: budgetOf(input.budget, pool ? policy.budgetMax : policy.budget), trials: [], pool: shas, startedAt: Date.now(), best: null, startRack: session.rack,
        ...(pool || input.forge ? { mine: { source: pool?.source ?? 'concept-relevant LoRAs', forge: !!input.forge } } : {}),
      }
      started = `Started${pool ? ' mining' : ''}: ${shas.length} LoRAs to try (${shas.slice(0, 6).map((sha) => titleOf(entries, sha)).join(', ')}${shas.length > 6 ? ', …' : ''})${pool?.capped ? `, the most allowed (${policy.poolMax})` : ''}${pool?.missing.length ? `; not on the shelf: ${pool.missing.join(', ')}` : ''}.`
    }
    await setTask(context, task, session.task && session.task.kind !== 'explore' ? session.task : undefined)
  }

  const trial = nextExploreTrial(task, task.pool, { ...policy, budget: task.budget })
  const over = () => task!.trials.length >= task!.budget ? 'reached its budget' : 'tried everything'
  if (!trial) return { output: await endExplore(context, task, over(), true) }

  const phase = phaseOf(trial, policy.strengths)
  const words = trialWords(trial, entries)
  const activity = context.record({ kind: 'explore', label: `Trial ${task.trials.length + 1}: ${words}`, status: 'running', detail: null, imageId: null })
  // every trial shares the first rendered trial's seeds, so only the rack differs
  const first = task.trials.find((item) => item.renders.length)?.renders ?? []
  const seeds = first.length ? (await readRenders(context, first)).map((render) => render.recipe.seed) : Array.from({ length: Math.max(1, Math.min(4, input.seeds ?? EXPLORE_SEEDS)) }, freshSeed)
  const rack: RackLora[] = []
  for (const item of trial.rack) {
    const entry = bySha(entries, item.sha256)
    if (entry) rack.push(rackEntry(entry, item.strength))
  }
  const triedOut = (rackItems: { sha256: string; strength: number }[]) => ({ rack: loraList(rackItems, entries) })
  /** What the trial did to the best so far, as the tool answers it. */
  const bestOut = () => task!.best ? { render: task!.best.render, score: task!.best.score, new: false, rack: loraList(task!.best.rack, entries) } : null
  const leftOut = async (reason: string): Promise<AgentToolResult> => {
    task = { ...task!, trials: [...task!.trials, { ...trial, renders: [], score: null }] }
    await setTask(context, task)
    context.update(activity, { status: 'done', label: `Left out ${words}`, detail: reason })
    const upcoming = nextExploreTrial(task, task.pool, { ...policy, budget: task.budget })
    if (!upcoming) return { output: await endExplore(context, task, over(), true) }
    return {
      output: {
        ok: true, brief: `Left out ${words}: ${reason}`, ...(started ? { started } : {}), left_out: `${words}: ${reason}`, trial: task.trials.length, budget: task.budget, phase,
        tried: { ...triedOut(trial.rack), scores: [], mean: null, renders: [], left_out: reason }, rack_now: [], removed: [], best: bestOut(), leaderboard: exploreBoard(task, entries),
        next: `Call explore again to try ${trialWords(upcoming, entries)}.`,
      },
    }
  }
  if (rack.length < trial.rack.length) return await leftOut('a LoRA of it is not installed any more')
  // the rack swaps visibly: the session's rack is the trial's while it renders
  const previous = await swapRack(context, rack)
  const nowRack = rack.slice(0, context.policies.studio.rackMax)
  const removed = previous.filter((lora) => !nowRack.some((item) => item.sha256 === lora.sha256)).map((lora) => ({ sha256: lora.sha256, lora: lora.name }))
  const rackNow = nowRack.map((lora) => ({ sha256: lora.sha256, lora: lora.name, strength: lora.strength }))

  const ids = await queueRenders(context, session, seeds.map((seed) => ({ rack, seed, tags: ['explore'] })))
  cancelOnAbort(context, ids)
  await settle(context)
  const { complete, failed: failures } = await finishedRenders(context, ids)
  if (!complete.length) return await leftOut(`no render of it finished (${failures[0]?.error ?? 'unknown'})`)
  const scores: number[] = []
  const rated: ForgeRender[] = []
  for (const [index, render] of complete.entries()) {
    try {
      const verdict = await rateWhole(context, render, task.goal, `Rating ${words} (${index + 1}/${complete.length})`)
      await recordConcept(context, render.id, verdict)
      scores.push(verdict.score)
      rated.push(render)
    } catch (error) {
      context.signal.throwIfAborted()
    }
  }
  if (!rated.length) return await leftOut('its renders could not be rated')
  // byte for byte the pictures of no LoRAs on the same seeds: these LoRAs do nothing on this engine
  const none = task.trials.find((item) => !item.rack.length && item.renders.length)
  let inert = false
  if (trial.rack.length && none) {
    const hashes = (renders: readonly string[]) => Promise.all(renders.map(async (id) => { const bytes = await store.readImage(context.ownerId, id); return bytes ? await sha256Of(bytes) : null }))
    const [without, made] = await Promise.all([hashes(none.renders), hashes(complete.map((render) => render.id))])
    inert = without.length === made.length && without.every((hash, index) => hash !== null && hash === made[index])
  }
  const score = round2(mean(scores))
  const done: ExploreTrial = { ...trial, renders: complete.map((render) => render.id), score: inert ? null : score }
  const top = rated[scores.indexOf(Math.max(...scores))]
  // the best render so far is kept through the whole search
  const candidate: ExploreBest | null = inert ? null : { render: top.id, score: Math.max(...scores), trial: trial.key, rack: trial.rack.map((item) => ({ sha256: item.sha256, name: titleOf(entries, item.sha256), strength: item.strength })), seed: top.recipe.seed, at: Date.now() }
  const kept = keepBest(task.best, candidate)
  task = { ...task, trials: [...task.trials, done], best: kept.best }
  await setTask(context, task)
  context.update(activity, { status: 'done', label: `${words}: ${inert ? 'does nothing on this engine' : `${score}/10`}`, detail: scores.join(' · '), imageId: top.id })
  const tried = { ...triedOut(trial.rack), scores, mean: score, renders: done.renders, ...(inert ? { inert: 'its pictures are exactly the ones without it: it does nothing on this engine' } : {}) }
  const upcoming = nextExploreTrial(task, task.pool, { ...policy, budget: task.budget })
  if (!upcoming) return { output: { tried, ...await endExplore(context, task, over(), true) } }
  const best = kept.best ? { render: kept.best.render, score: kept.best.score, new: kept.isNew, rack: loraList(kept.best.rack, entries) } : null
  return {
    output: {
      ok: true, brief: `Tried ${words}: ${inert ? 'does nothing here' : `${score}/10`}${kept.isNew ? ' · new best' : ''}`, ...(started ? { started } : {}), trial: task.trials.length, budget: task.budget, phase,
      tried, rack_now: rackNow, removed, best, leaderboard: exploreBoard(task, entries),
      next: `Call explore again to try ${trialWords(upcoming, entries)}; the search runs until it reports done, the user stops it or ${task.budget} racks are tried.`,
    },
  }
}

// ---- Hunt ----

const hashOf = (text: string) => { let hash = 2166136261; for (let at = 0; at < text.length; at++) hash = Math.imul(hash ^ text.charCodeAt(at), 16777619); return hash >>> 0 }

const traitOf = (hunt: ForgeHunt): Trait => ({ trait: hunt.trait, rubric: hunt.rubric, phrase: hunt.phrase })
const trainingPrompts = (hunt: ForgeHunt) => hunt.prompts.filter((prompt) => !hunt.heldOut.includes(prompt))

/** A hunt render's trait feature, when it has one. */
const traitFeature = (render: ForgeRender): Feature | undefined => render.features.find((feature) => feature.id === TRAIT_ID)

/** The state a hunt's renders are in: waited for, masked, rated and traced; each step does only what is outstanding, so it resumes after a stop. */
async function processHuntRenders(context: ToolsetContext, hunt: ForgeHunt, activity: string): Promise<{ ready: number; skipped: number }> {
  const { store } = backendOf(context)
  await settle(context)
  const usable = (await readRenders(context, hunt.renders)).filter((render) => render.status === 'complete')

  // the trait's mask on every render (SAM 3 by the hunt's phrase)
  const masked = usable.filter((render) => !traitFeature(render))
  if (masked.length) {
    context.update(activity, { detail: `Finding "${hunt.phrase}" in ${masked.length} renders` })
    const found = await segmentMany(context, masked.map((render) => ({ renderId: render.id, features: [{ id: TRAIT_ID, phrase: hunt.phrase }] })))
    for (const render of masked) {
      const ok = found.get(`${render.id}:${TRAIT_ID}`) ?? false
      await store.updateRender(context.ownerId, render.id, (current) => ({
        ...current, features: [...current.features.filter((feature) => feature.id !== TRAIT_ID),
          { id: TRAIT_ID, name: hunt.trait, phrase: hunt.phrase, mask: ok ? TRAIT_ID : null, score: null, note: ok ? '' : `SAM 3 found nothing for "${hunt.phrase}"` }],
      }))
    }
  }

  // the trait's score on the crop around the mask
  let renders = await readRenders(context, hunt.renders)
  for (const render of renders.filter((item) => item.status === 'complete')) {
    const feature = traitFeature(render)
    if (!feature || feature.mask === null || feature.score !== null) continue
    try {
      const picture = await traitPicture(context, render, feature.mask)
      const verdict = await askTrait(context, render, traitOf(hunt), picture, `Rating "${hunt.trait}" (${render.id.slice(-6)})`)
      await store.updateRender(context.ownerId, render.id, (current) => ({
        ...current, verdict: `${hunt.trait}: ${verdictText(verdict)}`, scores: { ...current.scores, features: { ...current.scores.features, [TRAIT_ID]: verdict.score } },
        features: current.features.map((item) => item.id === TRAIT_ID ? { ...item, score: verdict.score } : item),
      }))
    } catch (error) {
      context.signal.throwIfAborted()
      const note = `The rating failed: ${error instanceof Error ? error.message : String(error)}`
      await store.updateRender(context.ownerId, render.id, (current) => ({ ...current, features: current.features.map((item) => item.id === TRAIT_ID ? { ...item, mask: null, note } : item) }))
    }
  }

  // a trace of every rated render
  renders = await readRenders(context, hunt.renders)
  const untraced = renders.filter((render) => render.status === 'complete' && !render.trace && traitFeature(render)?.score != null)
  if (untraced.length) {
    context.update(activity, { detail: `Tracing ${untraced.length} renders` })
    await traceRenders(context, untraced.map((render) => render.id))
    renders = await readRenders(context, hunt.renders)
  }
  const ready = renders.filter((render) => render.trace && traitFeature(render)?.score != null).length
  return { ready, skipped: renders.length - ready }
}

/** Components' push in a trace inside the trait's mask, summed over the step buckets, by component key; and outside every mask. */
function energiesOf(trace: Trace, feature: number): { insides: Map<string, number>; outsides: Map<string, number> } {
  const insides = new Map<string, number>()
  const outsides = new Map<string, number>()
  const { header } = trace
  header.loras.forEach((lora, l) => lora.modules.forEach((module, m) => {
    for (let k = 0; k < module.rank; k++) {
      let ins = 0
      let out = 0
      for (let bucket = 0; bucket < header.buckets.length; bucket++) { ins += inside(trace, l, m, k, bucket, feature); out += outside(trace, l, m, k, bucket) }
      const key = componentKey({ sha256: lora.sha256, block: module.block, module: module.name, k })
      insides.set(key, ins)
      outsides.set(key, out)
    }
  }))
  return { insides, outsides }
}

type Analysis = { signature: Signature | null; positive: number; negative: number; usable: number; header: Trace['header'] | null; components: NonNullable<ForgeHunt['result']>['components'] }

/** The components whose push inside the trait's mask tracks its score, over the hunt's traced renders; the best become a signature. */
async function analyzeHunt(context: ToolsetContext, hunt: ForgeHunt): Promise<Analysis> {
  const { store } = backendOf(context)
  const policy = context.policies.studio
  const renders = (await readRenders(context, hunt.renders)).filter((render) => render.trace && traitFeature(render)?.score != null)
  const scores: number[] = []
  const columns = new Map<string, Float32Array>()
  const outsideSum = new Map<string, number>()
  let header: Trace['header'] | null = null
  let rows = 0
  for (const render of renders) {
    const trace = await readTrace(context, render.id).catch(() => null)
    const feature = trace ? trace.header.features.indexOf(TRAIT_ID) : -1
    if (!trace || feature < 0 || !trace.inside) continue
    header ??= trace.header
    const energies = energiesOf(trace, feature)
    for (const [key, value] of energies.insides) {
      let column = columns.get(key)
      if (!column) columns.set(key, column = new Float32Array(renders.length))
      column[rows] = value
    }
    for (const [key, value] of energies.outsides) outsideSum.set(key, (outsideSum.get(key) ?? 0) + value)
    scores.push(traitFeature(render)!.score!)
    rows++
  }
  if (rows < MIN_SAMPLES) throw new Error(`Only ${rows} renders were rated and traced; a hunt needs at least ${MIN_SAMPLES}. Call hunt again with a larger budget.`)
  // the candidates: the columns that track the score best, so the permutation test runs on a manageable few
  const ranked = [...columns.entries()].map(([key, column]) => ({ key, rho: spearman(Array.from(column.subarray(0, rows)), scores) }))
    .filter((item) => Math.abs(item.rho) >= policy.hunt.minCorrelation).sort((a, b) => Math.abs(b.rho) - Math.abs(a.rho)).slice(0, CANDIDATES)
  const samples: HuntSample[] = scores.map((score, row) => ({ score, energies: new Map(ranked.map((item) => [item.key, columns.get(item.key)![row]] as const)) }))
  const found = huntComponents(samples, { minCorrelation: policy.hunt.minCorrelation, permutations: policy.hunt.permutations, seed: hashOf(hunt.id) })
  const top = found.positive.slice(0, policy.trace.componentsTop)
  const components = [...top, ...found.negative.slice(0, NEGATIVES)].map((item) => ({ ref: item.ref, rho: item.rho, p: item.p, effect: Number.isFinite(item.effect) ? item.effect : 0 }))
  if (!top.length) return { signature: null, positive: found.positive.length, negative: found.negative.length, usable: rows, header, components }
  const signature: Signature = {
    id: uuidv7(), name: hunt.trait, feature: hunt.trait, source: { hunt: hunt.id }, causal: null, createdAt: Date.now(),
    components: top.map((item) => {
      const insideMean = columns.get(item.key)!.subarray(0, rows).reduce((sum, value) => sum + value, 0) / rows
      const outsideMean = (outsideSum.get(item.key) ?? 0) / rows
      const specificity = insideMean / (outsideMean + EPSILON)
      return { ref: item.ref, scale: 1, evidence: { inside: insideMean, outside: outsideMean, specificity, score: insideMean * Math.log(1 + specificity), rho: item.rho, p: item.p } }
    }),
  }
  return { signature, positive: found.positive.length, negative: found.negative.length, usable: rows, header, components }
}

/** The causal check: held-out prompts with only the signature's components against no LoRAs, on the same seeds, the trait judged on its crop. */
async function causalCheck(context: ToolsetContext, hunt: ForgeHunt, signature: Signature, header: Trace['header'], activity: string): Promise<NonNullable<Signature['causal']>> {
  const session = await sessionOf(context)
  const entries = await shelf(context)
  const picked = signature.components.map((item) => item.ref)
  const sources: RackLora[] = []
  for (const sha256 of new Set(picked.map((ref) => ref.sha256))) {
    const entry = bySha(entries, sha256)
    if (!entry) throw new Error('A LoRA of the signature is not installed any more.')
    sources.push(rackEntry(entry, 1))
  }
  const withRack = keepOnlyRack(sources, picked, header)
  const prompts = hunt.heldOut.length ? hunt.heldOut : hunt.prompts
  const count = hunt.heldOut.length || CAUSAL_PAIRS
  const items = Array.from({ length: count }, (_, index) => ({ prompt: prompts[index % prompts.length], seed: freshSeed() }))
  context.update(activity, { detail: `Causal check on ${count} prompts` })
  const ids = await queueRenders(context, session, items.flatMap((item) => [
    { rack: withRack, seed: item.seed, prompt: item.prompt, tags: ['hunt' as const], label: `causal · signature · seed ${item.seed}` },
    { rack: [], seed: item.seed, prompt: item.prompt, tags: ['hunt' as const], label: `causal · no LoRAs · seed ${item.seed}` },
  ]))
  cancelOnAbort(context, ids)
  await settle(context)
  const { complete } = await finishedRenders(context, ids)
  const phrase = { id: TRAIT_ID, phrase: hunt.phrase }
  const found = await segmentMany(context, complete.map((render) => ({ renderId: render.id, features: [phrase] })))
  const score = async (render: ForgeRender): Promise<number | null> => {
    const picture = await traitPicture(context, render, found.get(`${render.id}:${TRAIT_ID}`) ? TRAIT_ID : null)
    const verdict = await askTrait(context, render, traitOf(hunt), picture, `Causal check: "${hunt.trait}" (${render.id.slice(-6)})`)
    return verdict.score
  }
  const pairs: { with: number; without: number }[] = []
  for (let at = 0; at < ids.length; at += 2) {
    const [a, b] = [complete.find((render) => render.id === ids[at]), complete.find((render) => render.id === ids[at + 1])]
    if (!a || !b) continue
    const [withScore, withoutScore] = [await score(a), await score(b)]
    if (withScore !== null && withoutScore !== null) pairs.push({ with: withScore, without: withoutScore })
  }
  if (!pairs.length) throw new Error('No pair of the causal check finished.')
  return causalDelta(pairs)
}

/** What the agent reads of a finished hunt. */
function huntResultOut(hunt: ForgeHunt, signature: Signature | null): Record<string, JsonValue> {
  const result = hunt.result
  return {
    ok: true, hunt: hunt.id, trait: hunt.trait, state: hunt.state, renders: hunt.renders.length,
    ...(signature ? { signature: signature.id, components: signature.components.length } : { signature: null }),
    ...(result ? {
      strongest: result.components.filter((item) => item.rho > 0).slice(0, 5).map((item) => ({ sha256: item.ref.sha256, component: `b${item.ref.block}.${item.ref.module}#${item.ref.k}`, rho: round2(item.rho), p: round2(item.p) })),
      negative: result.components.filter((item) => item.rho < 0).length,
      ...(result.causal ? { causal: `${result.causal.delta >= 0 ? '+' : ''}${round2(result.causal.delta)} ± ${round2(result.causal.spread)} on ${result.causal.prompts} prompts` } : {}),
    } : {}),
    ...(hunt.error ? { error: hunt.error } : {}),
  }
}

/** The hunt ends: its task is cleared (kept as the last task), queued renders of it are stopped unless it finished. */
export async function endHunt(context: ToolsetContext, task: Extract<ForgeTask, { kind: 'hunt' }>, state: 'done' | 'stopped' | 'failed', error: string | null = null): Promise<Record<string, JsonValue>> {
  const { store, jobs } = backendOf(context)
  const hunt = await store.hunt(context.ownerId, task.hunt)
  if (hunt && state !== 'done') {
    for (const render of await readRenders(context, hunt.renders)) if (render.status === 'queued' || render.status === 'running') await jobs.cancel(context.ownerId, { renderId: render.id }).catch(() => 0)
  }
  const ended = hunt ? await store.updateHunt(context.ownerId, hunt.id, (current) => ({ ...current, state, error: error ?? current.error })) : null
  await setTask(context, null, task)
  const signature = ended?.result?.signature ? (await sessionOf(context)).signatures.find((item) => item.id === ended.result!.signature) ?? null : null
  context.record({ kind: 'hunt', label: `Hunt ${state}${hunt ? ` · ${hunt.trait}` : ''}`, status: state === 'failed' ? 'failed' : 'done', detail: error, imageId: null })
  return { ...(ended ? huntResultOut(ended, signature) : { ok: true }), done: state }
}

export type HuntInput = { trait?: string; rubric?: string; phrase?: string; prompts?: string[]; budget?: number; pool?: string[] }

/** One hunt step: starts the hunt or carries it on (a batch of renders through rating and tracing, then the analysis and the causal check). */
export async function huntStep(context: ToolsetContext, input: HuntInput): Promise<AgentToolResult> {
  const failed = (error: string): AgentToolResult => ({ output: { ok: false, error } })
  if (!context.images) return failed('A hunt rates every render by sight, and the model in use does not see pictures. Tell the user it needs a model that takes images (a model that takes pictures, chosen in Settings › AI Providers); do not hunt by hand.')
  const { store } = backendOf(context)
  const policy = context.policies.studio.hunt
  const session = await sessionOf(context)
  let task = session.task?.kind === 'hunt' ? session.task : null
  let hunt = task ? await store.hunt(session.id, task.hunt) : null
  let started: string | null = null
  const entries = await shelf(context)

  if (!task || !hunt) {
    if (!input.trait || !input.rubric || !input.phrase) return failed('Start a hunt with trait (its name), rubric (what counts as right) and phrase (what SAM 3 should find in the picture); then call hunt again for each next step.')
    const prompts = (input.prompts ?? []).map((prompt) => prompt.trim()).filter(Boolean)
    if (!prompts.length && !session.concept.prompt.trim()) return failed('Give prompts that show the trait, or set the concept first.')
    const all = prompts.length ? prompts : [session.concept.prompt]
    const reserve = Math.min(policy.heldOut, Math.floor(all.length / 3))
    const poolShas = (input.pool?.length ? input.pool.map((text) => {
      const entry = findLora(entries.filter((item) => item.sha256), text)
      if (!entry.sha256) throw new Error(`"${text}" is not an installed LoRA with a hash: shelf lists them.`)
      return entry.sha256
    }) : session.rack.filter((lora) => !lora.muted).map((lora) => lora.sha256))
    if (!poolShas.length) return failed('Name the LoRAs to vary (pool), or put them on the rack first.')
    const budget = Math.max(policy.rendersMin, Math.min(policy.rendersMax, input.budget ?? policy.rendersMin))
    const now = Date.now()
    hunt = await store.saveHunt(session.id, {
      schemaVersion: 1, id: uuidv7(), trait: input.trait, rubric: input.rubric, phrase: input.phrase, prompts: all, heldOut: all.slice(all.length - reserve), budget,
      pool: [...new Set(poolShas)], renders: [], state: 'running', result: null, error: null, createdAt: now, updatedAt: now,
    })
    task = { kind: 'hunt', hunt: hunt.id, startedAt: now }
    await setTask(context, task, session.task && session.task.kind !== 'hunt' ? session.task : undefined)
    started = `Started a hunt for "${hunt.trait}": ${budget} renders over ${trainingPrompts(hunt).length} prompts with ${hunt.pool.length} LoRAs varied${hunt.heldOut.length ? `, ${hunt.heldOut.length} prompts held out for the causal check` : ''}.`
  }
  if (hunt.state === 'done' || hunt.state === 'stopped' || hunt.state === 'failed') return { output: await endHunt(context, task, hunt.state === 'done' ? 'done' : hunt.state) }

  const activity = context.record({ kind: 'hunt', label: `Hunt · ${hunt.trait}`, status: 'running', detail: `${hunt.renders.length} of ${hunt.budget} renders`, imageId: null })
  try {
    if (hunt.renders.length < hunt.budget) {
      // a batch of renders: the pool's LoRAs at strengths sampled per render, so the components vary independently
      const pool = hunt.pool.map((sha256) => bySha(entries, sha256))
      if (pool.some((entry) => !entry)) throw new Error('A LoRA of the hunt is not installed any more.')
      const strongest = Math.max(...context.policies.studio.explore.strengths)
      const rng = seededRng(hashOf(hunt.id) + hunt.renders.length)
      const prompts = trainingPrompts(hunt)
      const batch = Math.min(HUNT_BATCH, hunt.budget - hunt.renders.length)
      const items = Array.from({ length: batch }, (_, at) => {
        let rack = pool.flatMap((entry) => { const strength = round2(rng() * strongest); return strength >= 0.05 ? [rackEntry(entry!, strength)] : [] })
        if (!rack.length) rack = [rackEntry(pool[Math.floor(rng() * pool.length)]!, round2(strongest * (0.3 + 0.7 * rng())))]
        return { rack, seed: Math.floor(rng() * 2_147_483_647), prompt: prompts[(hunt!.renders.length + at) % prompts.length], tags: ['hunt' as const] }
      })
      const ids = await queueRenders(context, session, items)
      hunt = await store.updateHunt(session.id, hunt.id, (current) => ({ ...current, renders: [...current.renders, ...ids] }))
    }
    if (hunt.state === 'running') {
      const progress = await processHuntRenders(context, hunt, activity)
      const total = hunt.budget
      context.update(activity, { detail: `${progress.ready} of ${total} rated and traced` })
      if (hunt.renders.length < hunt.budget) {
        context.update(activity, { status: 'done', label: `Hunt · ${hunt.trait}: ${hunt.renders.length} of ${total} renders` })
        return { output: { ok: true, brief: `Hunt step: ${progress.ready} of ${total} renders rated and traced`, ...(started ? { started } : {}), done: progress.ready, total, renders: hunt.renders.length, skipped: progress.skipped, next: 'Call hunt again for the next step; it analyzes after the last batch.' } }
      }
      hunt = await store.updateHunt(session.id, hunt.id, (current) => ({ ...current, state: 'analyzing' }))
      context.update(activity, { status: 'done', label: `Hunt · ${hunt.trait}: all ${total} renders made` })
      return { output: { ok: true, brief: `Hunt: ${progress.ready} of ${total} renders usable`, ...(started ? { started } : {}), done: progress.ready, total, renders: hunt.renders.length, skipped: progress.skipped, next: 'Call hunt again to analyze the traces and run the causal check.' } }
    }

    // analyzing: the correlations, the signature, then the causal check
    const analyzing = await processHuntRenders(context, hunt, activity)
    let signature = hunt.result?.signature ? (await sessionOf(context)).signatures.find((item) => item.id === hunt!.result!.signature) ?? null : null
    let header: Trace['header'] | null = null
    let result = hunt.result
    if (!result) {
      const analysis = await analyzeHunt(context, hunt)
      header = analysis.header
      signature = analysis.signature
      result = { signature: signature?.id ?? null, components: analysis.components, causal: null }
      if (signature) {
        await store.updateSession(session.id, (current) => ({ ...current, signatures: [...current.signatures, signature!] }))
        await recordFingerprint(context, signature, namesOf(analysis.header!)).catch(() => {})
      }
      hunt = await store.updateHunt(session.id, hunt.id, (current) => ({ ...current, result }))
    }
    if (!signature) {
      context.update(activity, { status: 'done', label: `Hunt · ${hunt.trait}: no component tracks it` })
      return { output: { ...await endHunt(context, task, 'done'), note: `No component's push tracks "${hunt.trait}" (none reached a correlation of ${policy.minCorrelation}): the pool does not seem to carry it. Try other LoRAs or more renders.` } }
    }
    if (!result.causal) {
      if (!header) {
        const first = (await readRenders(context, hunt.renders)).find((render) => render.trace)
        header = first ? (await readTrace(context, first.id)).header : null
      }
      if (!header) throw new Error('No trace is left to read the signature\'s modules from.')
      const causal = await causalCheck(context, hunt, signature, header, activity)
      result = { ...result, causal }
      hunt = await store.updateHunt(session.id, hunt.id, (current) => ({ ...current, result }))
      await store.updateSession(session.id, (current) => ({ ...current, signatures: current.signatures.map((item) => item.id === signature!.id ? { ...item, causal } : item) }))
      signature = { ...signature, causal }
    }
    context.update(activity, { status: 'done', label: `Hunt · ${hunt.trait}: ${signature.components.length} components`, detail: analyzing.ready ? `${analyzing.ready} renders` : null })
    return { output: { ...await endHunt(context, task, 'done'), ...(started ? { started } : {}), tell: 'Tell the user what the signature is, its causal check and what to do with it (ablate, or forge it).' } }
  } catch (error) {
    context.signal.throwIfAborted()
    const message = error instanceof Error ? error.message : String(error)
    context.update(activity, { status: 'failed', detail: message })
    return failed(`The hunt stopped: ${message}`)
  }
}

// ---- The task as a whole ----

/** The turn ended, or the user stopped the task: it ends, keeping what it found. */
export async function endTask(context: ToolsetContext, why = 'ended with the turn'): Promise<Record<string, JsonValue> | null> {
  const task = await runningTask(context)
  if (!task) return null
  if (task.kind === 'explore') return await endExplore(context, task, why)
  return await endHunt(context, task, 'stopped')
}

/** The task for the agent's State: what it is, how far, the best so far. `ended`: the one the previous request ended with. */
export async function describeTask(context: { services: AgentServices; signal: AbortSignal }, session: ForgeSession, task: ForgeTask, ended = false): Promise<string> {
  if (task.kind === 'explore') {
    const entries = await shelf(context).catch(() => [] as ShelfEntry[])
    const board = exploreBoard(task, entries, 3)
    return [
      ended ? `An explore search toward the concept: ${task.trials.length} racks tried.` : `Explore search running: ${task.trials.length} of ${task.budget} racks tried, until the user stops it or the budget is spent.`,
      ...(board.length ? [`Best so far: ${board.join(' | ')}`] : []),
      ...(task.best ? [`Best render kept: ${task.best.render} ${task.best.score}/10 with ${task.best.rack.map((item) => `${item.name} ${item.strength}`).join(' + ') || 'no LoRAs'} (seed ${task.best.seed}).`] : []),
      ...(task.mine ? [`Mining ${task.mine.source}${task.mine.forge ? '; the best rack is forged into a draft LoRA at the end' : ''}${task.mine.forged ? ` (forging: ${task.mine.forged.state}${task.mine.forged.draft ? `, draft ${task.mine.forged.draft}` : ''})` : ''}.`] : []),
    ].join('\n')
  }
  const hunt = await backendOf(context).store.hunt(session.id, task.hunt)
  if (!hunt) return `A hunt (${task.hunt}) whose record is gone.`
  const signature = hunt.result?.signature ? session.signatures.find((item) => item.id === hunt.result!.signature) : null
  return [
    ended ? `A hunt for "${hunt.trait}" (${hunt.state}): ${hunt.renders.length} of ${hunt.budget} renders.` : `Hunt for "${hunt.trait}" running (${hunt.state}): ${hunt.renders.length} of ${hunt.budget} renders made.`,
    ...(signature ? [`Signature ${signature.id}: ${signature.components.length} components${signature.causal ? `, causal ${round2(signature.causal.delta)} ± ${round2(signature.causal.spread)} on ${signature.causal.prompts} prompts` : ''}.`] : []),
  ].join('\n')
}

/** The note Conductor injects (the live window's `op: 'state'`) when the model stops while a task is unfinished. */
export async function pending(context: ToolsetContext): Promise<string | null> {
  const session = await backendOf(context).store.session(context.ownerId)
  const task = session?.task
  if (!task) return null
  if (task.kind === 'explore') {
    return `The explore search is not finished (${task.trials.length} of ${task.budget} racks tried). Do not answer yet: call explore now for the next trial${task.mine ? ' (a mining run goes on until it reports done)' : ''}. Only the user ends it (stop_task when they ask).`
  }
  const hunt = await backendOf(context).store.hunt(context.ownerId, task.hunt)
  if (!hunt || hunt.state === 'done' || hunt.state === 'stopped' || hunt.state === 'failed') return null
  return `The hunt for "${hunt.trait}" is not finished (${hunt.renders.length} of ${hunt.budget} renders made, ${hunt.state}). Do not answer yet: call hunt now for the next step. Only the user ends it (stop_task when they ask).`
}
