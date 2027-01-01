import * as v from 'valibot'
import { type AgentToolResult, defineTool, excerpt, type JsonValue, once, runImage, useConfiguredTool } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import { inferenceProblem } from '~/lib/image-inference/config'
import { sortLoras, type ImageModelOption } from '~/lib/image-inference/catalog'
import { loraNames, type LoraStep } from '~/lib/image-inference/loras'
import { leaderboard, nextTrial, ranked, treeKey } from '~/lib/image-inference/lora-search'
import type { ImageOrigin, LoraTrial, SessionTask } from '~/plugins/image-edit/make/contracts/types'
import { decodePng, fitWithin } from '~/server/image-runs/thumbnail'
import { makeBackend } from '../context'
import { sessionInference, setupDepsOf } from '../session-setup'
import { setLoraTree, turnInference } from './engine-tools'
import { loraPolicyProblem } from '~/lib/image-inference/agent-use'
import { goalKey } from './judge'
import { rateImage } from './rate'

/**
 * The LoRA search (`try_loras`): which combination of the session line's installed LoRAs does a goal best, worked out in
 * code. Every combination is made from the same prompt with the same seeds, so only the LoRAs differ, and every image is
 * rated against the goal. It tries no LoRAs first (what every score is read against), each candidate alone, the best ones
 * at other strengths, merged pairs of them, then refinements around the leaders, each combination once (`nextTrial`), one
 * combination per call, until the user stops it, its count is reached or nothing is left. A LoRA whose pictures come out
 * the same as without it (`samePicture`) does nothing on this engine and is left out of every later combination. When the search
 * ends its winner becomes the session's LoRAs, after the ones it kept.
 */

type LoraTask = Extract<SessionTask, { kind: 'loras' }>
const round1 = (value: number) => Math.round(value * 10) / 10
const round2 = (value: number) => Math.round(value * 100) / 100

/** The mean difference per channel (on 0-255) up to which two pictures count as the same: two GPUs round the same seed slightly differently. */
export const INERT_DIFFERENCE = 2

/** Whether two PNGs show the same picture: their 64-pixel shrinks differ by at most `INERT_DIFFERENCE` per channel; different sizes or channel counts are different. */
export function samePicture(a: Uint8Array, b: Uint8Array): boolean {
  const first = decodePng(a)
  const second = decodePng(b)
  // a file that cannot be decoded can only be the same byte for byte
  if (!first || !second) return a.length === b.length && a.every((byte, index) => byte === b[index])
  const left = fitWithin(first, 64)
  const right = fitWithin(second, 64)
  if (left.width !== right.width || left.height !== right.height || left.channels !== right.channels) return false
  let total = 0
  for (let index = 0; index < left.data.length; index++) total += Math.abs(left.data[index] - right.data[index])
  return total / left.data.length <= INERT_DIFFERENCE
}

export { leaderboard, nextTrial, ranked, treeKey }

/** A combination in plain words: "no LoRAs", "Ink 0.8", "Ink + Neon (50/50) at 0.96". */
export function trialLabel(tree: readonly LoraStep[], title: (name: string) => string = (name) => name.split('/').pop()!): string {
  if (!tree.length) return 'no LoRAs'
  return tree.map((step) => step.kind === 'base'
    ? `${title(step.name)} ${step.strength === null ? 'page' : round2(step.strength)}`
    : `${step.members.map((member) => title(member.name)).join(' + ')} (${step.members.map((member) => Math.round(member.share * 100)).join('/')}) at ${step.strength === null ? 'page' : round2(step.strength)}`).join(' + ')
}

/** The words of a goal worth matching against LoRA titles, tags and trigger words. */
const goalWords = (goal: string) => [...new Set(goal.toLowerCase().split(/[^\p{L}\p{N}]+/u).filter((word) => word.length > 2))]

/** The installed LoRA a name, title or file name means, or null. */
function loraOf(options: readonly ImageModelOption[], text: string): ImageModelOption | null {
  const wanted = text.trim().toLowerCase()
  if (!wanted) return null
  return options.find((option) => option.name.toLowerCase() === wanted)
    ?? options.find((option) => option.title.toLowerCase() === wanted)
    ?? options.find((option) => option.name.split('/').pop()!.toLowerCase().replace(/\.[a-z]+$/, '') === wanted.replace(/\.[a-z]+$/, ''))
    ?? null
}

/** The search's winner becomes the session's LoRAs, after the kept ones; null when nothing scored or the setup cannot change. */
async function applyWinner(context: ToolsetContext, task: LoraTask): Promise<string | null> {
  const winner = ranked(task.trials)[0]
  if (!winner) return null
  return await setLoraTree(context, [...task.keep, ...winner.loras]) ? `${winner.label}${task.keep.length ? ` after the kept ${trialLabel(task.keep)}` : ''}` : null
}

/** The search ends (finished, stopped, or its turn ended): it stays as the session's last task and its winner is applied. */
export async function endLoraSearch(context: ToolsetContext, task: LoraTask, why: string): Promise<Record<string, JsonValue>> {
  await makeBackend(context.services).images.finishTask(context.ownerId, task)
  const applied = await applyWinner(context, task).catch(() => null)
  const winner = ranked(task.trials)[0]
  const none = task.trials.find((trial) => !trial.loras.length && trial.mean !== null)
  context.record({ kind: 'task', label: `LoRA search ${why}${winner ? ` · winner ${winner.label}, ${winner.mean}/10` : ''}`, status: 'done', detail: applied ? `The session now uses ${applied}.` : null, imageId: task.best?.image ?? null })
  return {
    ok: true, done: why, tried: task.done, leaderboard: leaderboard(task),
    ...(winner ? { winner: `${winner.label}: ${winner.mean}/10${none && winner !== none ? ` (no LoRAs: ${none.mean}/10)` : ''}` } : {}),
    setup: applied ? `The session now uses ${applied}.` : 'The session\'s LoRAs did not change.',
    tell: 'Tell the user the winner, how far it beat no LoRAs and the runner-up, and which LoRAs did nothing on this engine.',
  }
}

/** A line for the agent's State while a search runs, or for the last one when `ended`. */
export function describeLoraSearch(task: LoraTask, ended: boolean): string {
  const lines = [ended
    ? `A LoRA search toward "${task.goal}": ${task.done} combinations tried.`
    : `LoRA search running toward "${task.goal}": ${task.done}${task.count === null ? '' : ` of ${task.count}`} combinations tried, until ${task.count === null ? 'the user stops it' : 'the count is reached'}.`]
  const board = leaderboard(task, 3)
  if (board.length) lines.push(`Best so far: ${board.join(' | ')}`)
  return lines.join('\n')
}

/** Registers `try_loras` for this turn. */
export function registerLoraSearchTool(context: ToolsetContext, origin: ImageOrigin, describe: (tool: string) => string) {
  const search = context.policies.images.loraSearch
  const names = v.optional(v.pipe(v.string(), v.trim(), v.maxLength(context.policies.validation.longTextChars)))
  useConfiguredTool(context, 'image-session', defineTool({
    name: 'try_loras',
    description: describe('try_loras'),
    input: v.strictObject({
      goal: v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(context.policies.images.judge.goalChars))),
      prompt: v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(context.policies.validation.promptChars))),
      loras: names, keep: names,
      count: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))),
    }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<AgentToolResult> => {
      const failed = (error: string): AgentToolResult => ({ output: { ok: false, error } })
      // a LoRA search changes the LoRAs: refused when the user fixed them or LoRAs are off for this agent
      const refused = loraPolicyProblem(turnInference(context).get().agent, 'try_loras')
      if (refused) return failed(refused)
      if (!context.images) return failed('Choosing LoRAs by their scores needs a model that sees pictures; the model in use does not.')
      const backend = makeBackend(context.services)
      const store = backend.images
      const deps = setupDepsOf(context.services)
      if (!deps || !context.services.imageCatalog) return failed('The image settings cannot be read here.')
      const session = await store.get(context.ownerId)
      if (!session) return failed('This session could not be read.')
      const pin = { engine: turnInference(context).get().engine }
      const catalog = await context.services.imageCatalog(pin.engine)
      const title = (name: string) => catalog.loras.find((option) => option.name === name)?.title ?? name.split('/').pop()!

      let task = session.task?.kind === 'loras' && (!data.goal || goalKey(data.goal) === goalKey(session.task.goal)) ? session.task : null
      let started: string | null = null
      if (!task) {
        // the last search toward the same goal (or, asked with nothing, the last search) carries on with its leaderboard
        const last = session.lastTask?.kind === 'loras' ? session.lastTask : null
        const prior = last && (data.goal ? goalKey(data.goal) === goalKey(last.goal) : !data.prompt) ? last : null
        if (prior) {
          task = { ...prior, count: data.count !== undefined ? prior.done + data.count : prior.count, startedAt: Date.now() }
          started = `Carried on from the LoRA search toward "${prior.goal}": ${prior.done} combinations tried.`
        } else {
          if (!data.goal || !data.prompt) return failed('Start a LoRA search with goal (what the images must show) and prompt (the one prompt every combination is made from); then call try_loras again for each next combination.')
          const unknown: string[] = []
          const resolve = (text: string | undefined) => (text ?? '').split(',').map((item) => item.trim()).filter(Boolean).flatMap((item) => {
            const found = loraOf(catalog.loras, item)
            if (!found) unknown.push(item)
            return found ? [found] : []
          })
          const kept = resolve(data.keep)
          const listed = resolve(data.loras)
          if (unknown.length) return failed(`Not installed for this engine line: ${unknown.join(', ')}. The installed LoRAs are what models lists.`)
          // a LoRA that sets the steps (a turbo LoRA) stays in every combination, as it is in the session's setup
          const active = turnInference(context).get()
          const leading: LoraStep[] = data.keep ? [] : active.loras.filter((lora) => lora.sampling?.leads || lora.sampling?.loraStrength != null).map((lora) => ({ kind: 'base', name: lora.name, strength: lora.strength }))
          const keep: LoraStep[] = [...leading, ...kept.map((option): LoraStep => ({ kind: 'base', name: option.name, strength: active.loras.find((lora) => lora.name === option.name)?.strength ?? search.strength }))]
          const keptNames = new Set(loraNames(keep))
          const model = catalog.models.find((option) => option.name === active.model.name) ?? null
          const words = goalWords(data.goal)
          const relevance = (option: ImageModelOption) => words.filter((word) => `${option.title} ${(option.tags ?? []).join(' ')} ${(option.triggerWords ?? []).join(' ')}`.toLowerCase().includes(word)).length
          const pool = listed.length ? listed : sortLoras(model, catalog.loras).map((option, index) => ({ option, index })).sort((a, b) => relevance(b.option) - relevance(a.option) || a.index - b.index).map((entry) => entry.option)
          const candidates = [...new Set(pool.map((option) => option.name))].filter((name) => !keptNames.has(name)).slice(0, listed.length ? undefined : search.candidates)
          if (!candidates.length) return failed('No LoRA of this engine line is installed to try; the scout can find some.')
          const seeds = Array.from({ length: search.seeds }, () => crypto.getRandomValues(new Uint32Array(1))[0] % 2_147_483_647)
          task = { kind: 'loras', goal: data.goal, prompt: data.prompt, seeds, keep, candidates, trials: [], count: data.count ?? null, done: 0, best: null, startedAt: Date.now() }
          started = `Started a LoRA search toward "${data.goal}": ${candidates.length} LoRAs (${candidates.map(title).join(', ')})${keep.length ? `, keeping ${trialLabel(keep, title)} in every combination` : ''}, ${seeds.length} seeds each.`
        }
        // another task gives way: it stays as the last task
        if (session.task && session.task.kind !== 'loras') await store.finishTask(context.ownerId, session.task)
        await store.setTask(context.ownerId, task)
      }
      // a search carried on keeps only the LoRAs the workspace still shows (its NSFW setting may have changed since it started)
      const shown = new Set(catalog.loras.map((option) => option.name))
      const visible = (steps: readonly LoraStep[]) => loraNames(steps).every((name) => shown.has(name))
      if (task.candidates.some((name) => !shown.has(name)) || !task.keep.every((step) => visible([step])) || task.trials.some((trial) => !visible(trial.loras))) {
        task = { ...task, candidates: task.candidates.filter((name) => shown.has(name)), keep: task.keep.filter((step) => visible([step])), trials: task.trials.filter((trial) => visible(trial.loras)) }
        await store.setTask(context.ownerId, task)
      }

      const tree = task.count !== null && task.done >= task.count ? null : nextTrial(task, search)
      if (tree === null) return { output: await endLoraSearch(context, task, task.count !== null && task.done >= task.count ? 'reached its count' : 'tried everything') }
      const label = trialLabel(tree, title)
      const activity = context.record({ kind: 'loras', label: `Trying ${label}`, status: 'running', detail: null, imageId: null })
      const leaveOut = async (why: string): Promise<AgentToolResult> => {
        const next: LoraTask = { ...task, trials: [...task.trials, { key: treeKey(tree), label, loras: tree, images: [], scores: [], mean: null, skipped: why }] }
        await store.setTask(context.ownerId, next)
        context.update(activity, { status: 'done', label: `Left out ${label}`, detail: why })
        return { output: { ok: true, ...(started ? { started } : {}), left_out: `${label}: ${why}`, leaderboard: leaderboard(next), next: 'Call try_loras again for the next combination.' } }
      }
      const inference = await sessionInference(store, context.ownerId, context.docs, deps, { loras: [...task.keep, ...tree] })
      const problem = inferenceProblem(inference, false)
      if (problem) return await leaveOut(problem.reason)
      // a LoRA that brings its own steps and cfg (a turbo LoRA) changes how the image is made, not its look
      const named = new Set(loraNames(tree))
      const leads = inference.loras.find((lora) => named.has(lora.name) && (lora.sampling?.leads || lora.sampling?.loraStrength != null))
      if (leads) return await leaveOut(`${leads.title ?? title(leads.name)} sets its own steps (a turbo LoRA): pass it as keep to have it in every combination`)

      const images: string[] = []
      const scores: number[] = []
      for (const [index, seed] of task.seeds.entries()) {
        const run = await runImage(context, {
          kind: 'generate', label: excerpt(`LoRAs · ${label} · seed ${index + 1}`, context.policies.validation.labelChars),
          cancel: () => backend.scratchJobs.cancel(context.ownerId),
          start: () => backend.scratchJobs.start({
            kind: 'generate', sessionId: context.ownerId, origin, inference, prompt: task.prompt,
            label: excerpt(`LoRAs · ${label} · seed ${index + 1}`, context.policies.validation.labelChars), tags: [], seed,
          }),
          note: 'A LoRA search image.',
        })
        if (!run.imageId) {
          context.update(activity, { status: 'failed', detail: 'An image of this combination failed.' })
          return run.result
        }
        const verdict = await rateImage(context, run.imageId, task.goal, `Rating ${label} (${index + 1}/${task.seeds.length})`)
        images.push(run.imageId)
        scores.push(verdict.score)
      }
      // the pictures of no LoRAs with the same seeds, to within two GPUs' rounding: these LoRAs do nothing on this engine
      const none = task.trials.find((trial) => !trial.loras.length && trial.images.length === images.length)
      const pictures = (ids: readonly string[]) => Promise.all(ids.map((id) => store.readImage(context.ownerId, id).catch(() => null)))
      let inert = false
      if (tree.length && none) {
        const [without, made] = await Promise.all([pictures(none.images), pictures(images)])
        inert = without.every((picture, index) => picture !== null && made[index] !== null && samePicture(picture, made[index]!))
      }
      const mean = round1(scores.reduce((sum, score) => sum + score, 0) / scores.length)
      const top = Math.max(...scores)
      const best = !task.best || top > task.best.score ? { score: top, image: images[scores.indexOf(top)] } : task.best
      const next: LoraTask = { ...task, trials: [...task.trials, { key: treeKey(tree), label, loras: tree, images, scores, mean, ...(inert ? { inert: true } : {}) }], done: task.done + 1, best }
      await store.setTask(context.ownerId, next)
      context.update(activity, { status: 'done', label: `${label}: ${inert ? 'does nothing on this engine' : `${mean}/10`}`, detail: scores.join(' · '), imageId: images[scores.indexOf(top)] })
      const tried = { loras: label, scores, mean, images, ...(inert ? { inert: 'its pictures are the ones without it: it does nothing on this engine and is left out from now on' } : {}) }
      const upcoming = next.count !== null && next.done >= next.count ? null : nextTrial(next, search)
      if (upcoming === null) return { output: { tried, ...await endLoraSearch(context, next, next.count !== null && next.done >= next.count ? 'reached its count' : 'tried everything') } }
      return { output: {
        ok: true, brief: `Tried ${label}: ${inert ? 'does nothing here' : `${mean}/10`}`, ...(started ? { started } : {}), tried,
        leaderboard: leaderboard(next), next: `Call try_loras again to try ${trialLabel(upcoming, title)}; the search runs until the user stops it${next.count === null ? '' : ` or ${next.count} combinations are tried`}.`,
      } }
    }),
  }))
}
