import * as v from 'valibot'
import { engineRegistry } from '~/lib/engines'
import { engineLines, lineById, lineTitle } from '~/lib/image-inference/lines'
import { uuidv7 } from '~/lib/ids'
import { defineTool, excerpt, once, useConfiguredTool, type AgentToolResult, type JsonValue } from '~/server/agents/tools'
import type { Toolset, ToolsetContext } from '~/server/agents/toolsets/types'
import { verdictText } from '~/server/agents/judging'
import { createModelScout, matching, ScoutRefusal } from '~/server/model-scout'
import { attribute, signatureFrom } from '../../domain/attribution'
import { asksToStop } from '../../domain/explore'
import { composeSpec, estimateRank } from '../../domain/forge'
import { bucketSteps } from '../../domain/trace'
import { FORGE_BLOCKS, type ComponentRef, type ForgeDraft, type ForgeRender, type ForgeSession, type Signature, type TraceHeader } from '../../contracts/types'
import { endTask, exploreStep, huntStep, pending, runningTask } from './tasks'
import {
  askTrait, backendOf, bySha, cancelOnAbort, componentText, dropRack, findFeature, findLora, finishedRenders, keepOnlyRack, LORA_ENGINE, mean, namesOf, queueRenders,
  rackEntry, rackOut, rateWhole, readTrace, recordConcept, recordFingerprint, regionPicture, resolveComponent, segmentFeatures, sessionOf, settle, shelf,
  traceRender, traitPicture, turnSeeds, freshSeed, queuedThisTurn, renderKey, findById, findRackLora, type ShelfEntry,
} from './work'
import { pictureForModel } from '~/server/agents/model-picture'

/**
 * The forge agent's tools on one session (agent doc `toolsets/lora-forge`): flat tools with plain values. Every result is
 * short and carries the ids the agent and Bit's choreography look for: `render`/`renders`, a LoRA's `sha256`, the `rack`,
 * `trial`/`budget`, `done`/`total`. Renders, masks and traces run in the session's queue; a tool that needs one waits for it
 * (stopping the turn stops the wait). The agent cannot save a LoRA: `fill_save_form` only fills the draft's form.
 */
const DOC = 'toolsets/lora-forge'
/** The requests whose stop of a mining run was turned back once (a second stop_task stands: the user may have steered it). */
const stopTurnedBack = new Set<string>()
const n3 = (value: number) => Math.round(value * 1000) / 1000
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

/** The model scout, on the session's engine line (Qwen-Image 2.1), offered by this toolset's `scout_models` entry. */
const scout = createModelScout({
  toolset: 'lora-forge',
  listed: 'scout_models',
  use: 'rack_add (with the loader name)',
  line: async (context) => {
    const session = await sessionOf(context).catch(() => { throw new ScoutRefusal('This session no longer exists.') })
    const engine = engineRegistry(context.catalog).image.find((item) => item.id === LORA_ENGINE)
    if (!engine) throw new ScoutRefusal(`${LORA_ENGINE} is not an image engine.`)
    const lines = engineLines(context.docs.prompting)
    const line = lineById(lines, session.line)
    if (!line) throw new ScoutRefusal(`This session's engine line (${session.line}) is not in the agent docs any more.`)
    return { engine, line, lines, title: lineTitle(lines, line.id) }
  },
  active: (context) => {
    if (!context.imageInference) throw new Error('The forge tools need the agent\'s image engine.')
    return context.imageInference
  },
})

function register(context: ToolsetContext) {
  const limits = context.policies.validation
  const studio = context.policies.studio
  const strength = limits.loraStrength
  // tools that judge pictures are not offered to a model that cannot see: offered, a local model tends to work around a
  // refusal by hand (rendering and comparing without seeing), so the instructions say what to answer instead
  const SIGHT = new Set(['rate', 'explore', 'ablate', 'hunt', 'forge_test'])
  const declare = (tool: Parameters<typeof useConfiguredTool>[2]) => {
    if (!context.images && SIGHT.has(tool.name)) return
    useConfiguredTool(context, 'lora-forge', tool)
  }
  const describe = (tool: string) => context.docs.render(DOC, `Tool: ${tool}`, {
    rack_max: String(studio.rackMax), finalists: String(studio.explore.finalists), budget: String(studio.explore.budget), features_max: String(studio.dissect.featuresMax),
    components_top: String(studio.trace.componentsTop), renders_min: String(studio.hunt.rendersMin), renders_max: String(studio.hunt.rendersMax), held_out: String(studio.hunt.heldOut),
    rank_max: String(studio.forge.rankMax), preview_prompts: String(studio.forge.previewPrompts),
  })
  const failed = (error: string): AgentToolResult => ({ output: { ok: false, error } })
  /** A tool's body: its refusals (`Error`) come back as a result the agent reads, a stopped turn stays stopped. */
  const guarded = (toolCallId: string, run: () => Promise<AgentToolResult | { output: unknown }>) => once(context, toolCallId, async (): Promise<AgentToolResult> => {
    try { return await run() as AgentToolResult } catch (error) {
      context.signal.throwIfAborted()
      return failed(error instanceof Error ? error.message : String(error))
    }
  })

  const text = (max: number) => v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(max))
  const loraInput = text(limits.pathChars)
  const renderInput = text(limits.identifierChars)
  const strengthInput = v.pipe(v.number(), v.minValue(strength.min), v.maxValue(strength.max))
  const size = v.pipe(v.string(), v.trim(), v.regex(/^(\d{3,5}\s*[x×]\s*\d{3,5}|\d{1,2}\s*:\s*\d{1,2})$/, 'A size is "1024x1024" or a shape like "16:9".'))

  /** A render of this session by its id, a unique end or start of it (6 letters or more), `selected` or `latest`. */
  async function renderOf(ref: string): Promise<ForgeRender> {
    const { store } = backendOf(context)
    const session = await sessionOf(context)
    const wanted = ref.trim().toLowerCase()
    const summaries = await store.renders(session.id)
    let id: string | null = null
    if (wanted === 'selected' || wanted === 'current') id = session.selected
    else if (wanted === 'best') {
      const task = [session.task, session.lastTask].find((item) => item?.kind === 'explore' && item.best)
      id = task?.kind === 'explore' ? task.best?.render ?? null : summaries.filter((item) => item.status === 'complete' && item.concept !== null).sort((a, b) => b.concept! - a.concept!)[0]?.id ?? null
    }
    else if (wanted === 'latest' || wanted === 'last') id = summaries.findLast((item) => item.status === 'complete')?.id ?? null
    else {
      const exact = summaries.find((item) => item.id.toLowerCase() === wanted)
      const partial = exact ? [exact] : wanted.length >= 8 ? summaries.filter((item) => item.id.toLowerCase().endsWith(wanted) || item.id.toLowerCase().startsWith(wanted)) : []
      if (partial.length > 1) throw new Error(`"${ref}" matches ${partial.length} renders: give the whole id.`)
      id = partial[0]?.id ?? null
    }
    const render = id ? await store.render(session.id, id) : null
    if (!render) throw new Error(`There is no render "${ref}" in this session. State and the renders column list them.`)
    return render
  }
  const finished = async (ref: string): Promise<ForgeRender> => {
    const render = await renderOf(ref)
    if (render.status !== 'complete') throw new Error(`Render ${render.id} is ${render.status}${render.error ? ` (${render.error})` : ''}: it has no picture yet.`)
    return render
  }
  const select = (renderId: string) => backendOf(context).store.updateSession(context.ownerId, (session) => session.selected === renderId ? session : { ...session, selected: renderId })
  const needEyes = () => { if (!context.images) throw new Error('This needs a model that sees pictures, and the model in use does not. Tell the user it needs a model that takes images (a model that takes pictures, chosen in Settings › AI Providers); do not work around it by hand.') }
  const signatureOf = (session: ForgeSession, ref: string): Signature => {
    const wanted = ref.trim().toLowerCase()
    const found = findById(session.signatures, ref) ?? session.signatures.find((item) => item.name.toLowerCase() === wanted)
    if (!found) throw new Error(`There is no signature "${ref}". ${session.signatures.length ? `The session's: ${session.signatures.map((item) => `${item.id} (${item.name})`).join('; ')}.` : 'None has been made yet: use signature or hunt.'}`)
    return found
  }
  const draftOf = (session: ForgeSession, ref: string): ForgeDraft => {
    const found = findById(session.drafts, ref)
    if (!found) throw new Error(`There is no draft "${ref}". ${session.drafts.length ? `The session's: ${session.drafts.map((item) => item.id).join(', ')}.` : 'None has been made yet: use forge.'}`)
    return found
  }
  /** A header to read LoRA and module names from: the newest traced render's. */
  async function anyHeader(): Promise<TraceHeader> {
    const { store } = backendOf(context)
    for (const item of (await store.renders(context.ownerId)).filter((entry) => entry.traced).reverse()) {
      const header = await store.readTraceHeader(context.ownerId, item.id)
      if (header) return header
    }
    throw new Error('No render is traced yet: trace one first (component names are read from a trace).')
  }
  const rackChange = (change: (rack: ForgeSession['rack']) => ForgeSession['rack']) =>
    backendOf(context).store.updateSession(context.ownerId, (session) => ({ ...session, rack: change(session.rack) }))
  const rackResult = (session: ForgeSession, extra: Record<string, JsonValue> = {}): AgentToolResult => ({ output: { ok: true, ...extra, rack: rackOut(session.rack) } })

  // ---- Setup and rack ----

  declare(defineTool({
    name: 'shelf',
    description: describe('shelf'),
    input: v.strictObject({ query: v.optional(v.pipe(v.string(), v.maxLength(limits.queryChars)), ''), source: v.optional(v.picklist(['installed', 'forged', 'armory', 'scout'])) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      if (data.source === 'scout') return { output: { ok: true, note: 'What the scout finds is installed, so it shows up under installed: hand it a task with scout_models, then call shelf again.' } }
      const { store } = backendOf(context)
      const entries = await shelf(context)
      const session = await sessionOf(context)
      // `armory` is what the forged LoRAs were called before (conversations still name it)
      const pool = entries.filter((entry) => (data.source !== 'forged' && data.source !== 'armory') || entry.made)
      const found = matching(pool.map((entry) => entry.option), data.query).map((option) => pool.find((entry) => entry.option === option)!)
      const shown = found.slice(0, context.policies.images.listModels)
      const loras = await Promise.all(shown.map(async (entry): Promise<JsonValue> => {
        const known = entry.sha256 ? await store.fingerprint(entry.sha256).catch(() => null) : null
        return {
          lora: entry.option.name, title: entry.option.title, sha256: entry.sha256, ...(entry.option.triggerWords.length ? { triggers: entry.option.triggerWords } : {}),
          ...(entry.option.tags?.length ? { tags: entry.option.tags.slice(0, 6) } : {}), ...(entry.made ? { made_here: true } : {}), ...(entry.option.nsfw ? { nsfw: true } : {}),
          ...(entry.sha256 && session.rack.some((lora) => lora.sha256 === entry.sha256) ? { on_rack: true } : {}),
          ...(known?.traits.length ? { found_to_do: known.traits.map((trait) => `${trait.feature} (${trait.components} components)`) } : {}),
        }
      }))
      return { output: { ok: true, total: found.length, ...(found.length > shown.length ? { more: found.length - shown.length } : {}), loras } }
    }),
  }))

  declare(defineTool({
    name: 'rack_add',
    description: describe('rack_add'),
    input: v.strictObject({ lora: loraInput, strength: v.optional(strengthInput) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const session = await sessionOf(context)
      if (session.rack.length >= studio.rackMax) return failed(`The rack holds at most ${studio.rackMax} LoRAs: remove one first.`)
      const entry = findLora(await shelf(context), data.lora)
      const added = rackEntry(entry, data.strength ?? Math.min(strength.max, Math.max(strength.min, 1)))
      if (session.rack.some((lora) => lora.sha256 === added.sha256)) return failed(`${added.name} is already on the rack: change it with rack_set.`)
      const next = await rackChange((rack) => [...rack, added])
      return rackResult(next, { lora: added.name, sha256: added.sha256, strength: added.strength, ...(entry.option.triggerWords.length ? { triggers: entry.option.triggerWords } : {}) })
    }),
  }))

  declare(defineTool({
    name: 'rack_set',
    description: describe('rack_set'),
    input: v.strictObject({
      lora: loraInput, strength: v.optional(strengthInput),
      blocks: v.optional(v.pipe(v.array(v.pipe(v.number(), v.minValue(0), v.maxValue(2))), v.check((list) => list.length === 0 || list.length === FORGE_BLOCKS, `blocks are ${FORGE_BLOCKS} numbers, or empty to clear them.`))),
      mute: v.optional(v.boolean()),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const session = await sessionOf(context)
      const target = findRackLora(session.rack, data.lora)
      if (!target) return failed(`"${data.lora}" is not on the rack. The rack: ${session.rack.map((lora) => lora.name).join(', ') || 'empty'}.`)
      const next = await rackChange((rack) => rack.map((lora) => lora.sha256 !== target.sha256 ? lora : {
        ...lora, strength: data.strength ?? lora.strength, muted: data.mute ?? lora.muted, blocks: data.blocks === undefined ? lora.blocks : data.blocks.length ? data.blocks : null,
      }))
      return rackResult(next, { lora: target.name, sha256: target.sha256 })
    }),
  }))

  declare(defineTool({
    name: 'rack_remove',
    description: describe('rack_remove'),
    input: v.strictObject({ lora: loraInput }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const session = await sessionOf(context)
      const target = findRackLora(session.rack, data.lora)
      if (!target) return failed(`"${data.lora}" is not on the rack. The rack: ${session.rack.map((lora) => lora.name).join(', ') || 'empty'}.`)
      const next = await rackChange((rack) => rack.filter((lora) => lora.sha256 !== target.sha256))
      return rackResult(next, { removed: target.name, sha256: target.sha256 })
    }),
  }))

  declare(defineTool({
    name: 'rack_clear',
    description: describe('rack_clear'),
    input: v.strictObject({}),
    run: ({ toolCallId }) => guarded(toolCallId, async () => rackResult(await rackChange(() => []), { cleared: true })),
  }))

  declare(defineTool({
    name: 'setup',
    description: describe('setup'),
    input: v.strictObject({
      model: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.pathChars))),
      steps: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(200))),
      size: v.optional(size), sampler: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.nameChars))),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      let model: string | undefined
      if (data.model !== undefined) {
        const catalog = await context.services.imageCatalog?.(LORA_ENGINE)
        const wanted = data.model.toLowerCase()
        const option = data.model ? catalog?.models.find((item) => item.name.toLowerCase() === wanted || item.title.toLowerCase() === wanted) : null
        if (data.model && !option) return failed(`"${data.model}" is not an installed Qwen-Image model. ${catalog?.models.length ? `Installed: ${catalog.models.slice(0, 8).map((item) => item.title).join('; ')}.` : 'None is installed.'}`)
        model = option?.name ?? ''
      }
      const next = await backendOf(context).store.updateSession(context.ownerId, (session) => ({
        ...session, setup: {
          ...session.setup, model: model ?? session.setup.model, steps: data.steps ?? session.setup.steps,
          size: data.size === undefined ? session.setup.size : data.size.replace(/\s+/g, '').replace('×', 'x'), sampler: data.sampler === undefined ? session.setup.sampler : data.sampler || null,
        },
      }))
      return { output: { ok: true, setup: { model: next.setup.model || 'the engine\'s default', steps: next.setup.steps, size: next.setup.size, sampler: next.setup.sampler } } }
    }),
  }))

  declare(defineTool({
    name: 'concept',
    description: describe('concept'),
    input: v.strictObject({ prompt: text(limits.promptChars), negative: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.promptChars))) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const next = await backendOf(context).store.updateSession(context.ownerId, (session) => ({ ...session, concept: { prompt: data.prompt, negative: data.negative ?? session.concept.negative } }))
      return { output: { ok: true, concept: excerpt(next.concept.prompt, 300), ...(next.concept.negative ? { negative: excerpt(next.concept.negative, 200) } : {}) } }
    }),
  }))

  // ---- Rendering ----

  declare(defineTool({
    name: 'render',
    description: describe('render'),
    input: v.strictObject({
      count: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(32))),
      seeds: v.optional(v.pipe(v.array(v.pipe(v.number(), v.integer(), v.minValue(0))), v.minLength(1), v.maxLength(32))),
      new: v.optional(v.boolean()),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const { store } = backendOf(context)
      const session = await sessionOf(context)
      if (!session.concept.prompt.trim()) return failed('Set the concept first (concept): a render needs a prompt.')
      const seeds = data.seeds ?? (data.new ? Array.from({ length: data.count ?? 1 }, () => freshSeed()) : turnSeeds(context, data.count ?? 1))
      const queued = queuedThisTurn(context)
      const already = seeds.map((seed) => queued.get(renderKey(session.rack, seed)) ?? null)
      if (already.every(Boolean)) {
        return { output: { ok: true, already: true, renders: already as string[], seeds, rack: rackOut(session.rack), note: 'Already queued in this request with this rack and these seeds (they would make the same pictures): nothing new was queued. For more pictures pass new=true or other seeds; change the rack to compare.' } }
      }
      const fresh = seeds.filter((_, index) => !already[index])
      if ((await store.renders(session.id)).length + fresh.length > studio.rendersMax) return failed(`A session holds at most ${studio.rendersMax} renders.`)
      const ids = await queueRenders(context, session, fresh.map((seed) => ({ rack: session.rack, seed, tags: ['manual' as const] })))
      fresh.forEach((seed, index) => queued.set(renderKey(session.rack, seed), ids[index]))
      return { output: { ok: true, renders: ids, queued: ids.length, seeds: fresh, rack: rackOut(session.rack), note: 'Queued: they render in the background; go on with what does not need the pictures.' } }
    }),
  }))

  if (context.images) {
    declare(defineTool({
      name: 'look', locked: true,
      description: describe('look'),
      input: v.strictObject({ render: renderInput }),
      run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<AgentToolResult> => {
        try {
          const render = await renderOf(data.render)
          const record: Record<string, JsonValue> = {
            render: render.id, label: render.label, status: render.status, prompt: excerpt(render.recipe.prompt, 400), seed: render.recipe.seed,
            rack: rackOut(render.recipe.rack), size: render.image ? `${render.image.width}x${render.image.height}` : null, tags: render.tags,
            ...(render.scores.concept !== null ? { concept_score: render.scores.concept } : {}), ...(render.verdict ? { verdict: render.verdict } : {}),
            ...(render.features.length ? { features: render.features.map((feature) => ({ id: feature.id, name: feature.name, score: feature.score, masked: feature.mask !== null })) } : {}),
            traced: render.trace !== null,
          }
          const bytes = render.status === 'complete' ? await backendOf(context).store.readImage(context.ownerId, render.id) : null
          if (!bytes) return { output: { ...record, note: 'This render has no picture yet.' } }
          await select(render.id)
          return { output: record, images: [pictureForModel(bytes, context.policies.agents.modelPictures)] }
        } catch (error) {
          context.signal.throwIfAborted()
          return failed(error instanceof Error ? error.message : String(error))
        }
      }),
    }))
  }

  declare(defineTool({
    name: 'rate',
    description: describe('rate'),
    input: v.strictObject({ render: renderInput, rubric: v.optional(text(context.policies.images.judge.goalChars)) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      needEyes()
      const render = await finished(data.render)
      const session = await sessionOf(context)
      const goal = data.rubric ?? session.concept.prompt
      if (!goal.trim()) return failed('Rate against what? Set the concept first, or pass a rubric.')
      const verdict = await rateWhole(context, render, goal)
      if (data.rubric) await backendOf(context).store.updateRender(context.ownerId, render.id, (current) => ({ ...current, verdict: `${data.rubric}: ${verdictText(verdict)}` }))
      else await recordConcept(context, render.id, verdict)
      context.record({ kind: 'rate', label: `Rated ${verdict.score}/10`, status: 'done', detail: verdict.verdict, imageId: render.id })
      return { output: { ok: true, render: render.id, score: verdict.score, verdict: verdict.verdict, strengths: verdict.strengths, problems: verdict.problems, fixes: verdict.fixes, ...(data.rubric ? { rubric: data.rubric } : {}) } }
    }),
  }))

  // ---- Explore ----

  declare(defineTool({
    name: 'explore',
    description: describe('explore'),
    input: v.strictObject({
      budget: v.optional(v.number()), loras: v.optional(v.pipe(v.array(loraInput), v.minLength(1), v.maxLength(studio.explore.poolMax))),
      query: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.queryChars))), all: v.optional(v.boolean()), forge: v.optional(v.boolean()), seeds: v.optional(v.number()),
    }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async () => {
      try { return await exploreStep(context, { ...data, ...(data.budget !== undefined ? { budget: Math.max(1, Math.round(data.budget)) } : {}), ...(data.seeds !== undefined ? { seeds: Math.max(1, Math.min(4, Math.round(data.seeds))) } : {}) }) } catch (error) {
        context.signal.throwIfAborted()
        return failed(error instanceof Error ? error.message : String(error))
      }
    }),
  }))

  declare(defineTool({
    name: 'stop_task',
    description: describe('stop_task'),
    input: v.strictObject({}),
    run: ({ toolCallId }) => guarded(toolCallId, async () => {
      // A mining run goes to the end of its pool; only the user ends it early. A stop the request never asked for is turned
      // back once, so the model carries on; a second call stands (the user may have asked by steering).
      const task = await runningTask(context)
      const key = `${context.sessionId}:${context.messageId}`
      if (task?.kind === 'explore' && task.mine && !asksToStop(context.request) && !stopTurnedBack.has(key)) {
        if (stopTurnedBack.size > 500) stopTurnedBack.clear()
        stopTurnedBack.add(key)
        return { output: { ok: true, stopped: false, note: 'Not stopped: a mining run goes on until explore reports done; only the user ends it early, and they have not asked to stop. Call explore for the next trial. Call stop_task again only if the user asked you to stop.' } }
      }
      const ended = await endTask(context, 'stopped by the user')
      return { output: ended ?? { ok: true, note: 'No explore or hunt is running.' } }
    }),
  }))

  // ---- Analysis ----

  declare(defineTool({
    name: 'dissect',
    description: describe('dissect'),
    input: v.strictObject({
      render: renderInput,
      features: v.optional(v.pipe(v.array(v.strictObject({ name: text(limits.nameChars), phrase: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.nameChars))) })), v.minLength(1))),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const { store } = backendOf(context)
      const render = await finished(data.render)
      if (!data.features?.length) return failed('Look at the render and name what it shows: dissect(render, features=[{"name": "rim light", "phrase": "bright rim light on the armor edge"}, {"name": "palette"}]). A phrase is a plain noun phrase SAM 3 can find; leave it out for a quality of the whole image.')
      if (data.features.length > studio.dissect.featuresMax) return failed(`At most ${studio.dissect.featuresMax} features per render.`)
      // a name already on the render keeps its id; ids are UUIDs (the store names mask files by them)
      const features = data.features.map((item) => ({
        id: render.features.find((feature) => feature.name.toLowerCase() === item.name.toLowerCase())?.id ?? uuidv7(),
        name: item.name, phrase: item.phrase ?? '',
      }))
      const kept = render.features.filter((feature) => !features.some((item) => item.id === feature.id)).length
      if (kept + features.length > studio.dissect.featuresMax) return failed(`A render holds at most ${studio.dissect.featuresMax} features; it has ${kept} others already.`)
      await select(render.id)
      const activity = context.record({ kind: 'dissect', label: `Dissecting into ${features.length} features`, status: 'running', detail: null, imageId: render.id })
      const phrased = features.filter((item) => item.phrase)
      const found = phrased.length ? await segmentFeatures(context, render.id, phrased) : new Map<string, boolean>()
      const scored = new Map<string, { score: number | null; note: string }>()
      for (const item of features) {
        if (item.phrase && !found.get(item.id)) { scored.set(item.id, { score: null, note: `SAM 3 found nothing for "${item.phrase}"` }); continue }
        // a model that cannot see still gets the masks: the features are only left unscored
        if (!context.images) { scored.set(item.id, { score: null, note: 'not scored: the model in use does not see pictures' }); continue }
        const picture = await traitPicture(context, render, item.phrase ? item.id : null)
        const verdict = await askTrait(context, render, { trait: item.name, rubric: '', phrase: item.phrase }, picture, `Scoring "${item.name}"`)
        scored.set(item.id, { score: verdict.score, note: verdict.verdict })
      }
      const next = await store.updateRender(context.ownerId, render.id, (current) => ({
        ...current,
        features: [
          ...current.features.filter((feature) => !features.some((item) => item.id === feature.id)),
          ...features.map((item) => ({ id: item.id, name: item.name, phrase: item.phrase, mask: item.phrase && found.get(item.id) ? item.id : null, score: scored.get(item.id)?.score ?? null, note: scored.get(item.id)?.note ?? '' })),
        ],
        scores: { ...current.scores, features: Object.fromEntries(features.flatMap((item) => { const score = scored.get(item.id)?.score; return score === null || score === undefined ? [] : [[item.id, score] as const] })) },
      }))
      context.update(activity, { status: 'done', label: `Dissected into ${next.features.length} features`, detail: next.features.map((feature) => `${feature.name} ${feature.score ?? '–'}`).join(' · ') })
      const missing = next.features.filter((feature) => feature.phrase && feature.mask === null).map((feature) => feature.name)
      return {
        output: {
          ok: true, render: render.id,
          features: next.features.map((feature) => ({ id: feature.id, name: feature.name, masked: feature.mask !== null, score: feature.score })),
          ...(missing.length ? { not_found: missing, note: 'SAM 3 found nothing for these: reword their phrases and dissect again if they matter.' } : {}),
        },
      }
    }),
  }))

  declare(defineTool({
    name: 'trace',
    description: describe('trace'),
    input: v.strictObject({ render: renderInput }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const { store } = backendOf(context)
      const render = await finished(data.render)
      const masked = render.features.filter((feature) => feature.mask !== null)
      await select(render.id)
      const known = render.trace ? await store.readTraceHeader(context.ownerId, render.id) : null
      if (known && masked.every((feature) => known.features.includes(feature.id))) {
        return { output: { ok: true, render: render.id, already: true, trace: render.trace!.bytes, loras: known.loras.map((lora) => ({ name: lora.name, sha256: lora.sha256, strength: lora.strength })), features: known.features } }
      }
      const activity = context.record({ kind: 'trace', label: 'Tracing the render', status: 'running', detail: null, imageId: render.id })
      const traced = await traceRender(context, render.id)
      const header = await store.readTraceHeader(context.ownerId, render.id)
      context.update(activity, { status: 'done', label: 'Traced the render', detail: `${Math.round(traced.trace!.bytes / 1024)} KB` })
      return { output: { ok: true, render: render.id, trace: traced.trace!.bytes, loras: header?.loras.map((lora) => ({ name: lora.name, sha256: lora.sha256, strength: lora.strength })) ?? [], features: header?.features ?? [] } }
    }),
  }))

  /** The buckets a step range ("10-30", "5") covers. */
  const bucketsFor = (header: TraceHeader, steps: string | undefined): number[] | undefined => {
    if (!steps) return undefined
    const match = /^\s*(\d+)\s*(?:[-–.]+\s*(\d+))?\s*$/.exec(steps)
    if (!match) throw new Error(`"${steps}" is not a step range: write "10-30" or a single step.`)
    const from = Number(match[1])
    const to = match[2] === undefined ? from : Number(match[2])
    if (from > to || from >= header.steps) throw new Error(`The trace has steps 0 to ${header.steps - 1}.`)
    const buckets = header.buckets.map((_, bucket) => bucket).filter((bucket) => { const [start, end] = bucketSteps(header, bucket); return start <= to && end - 1 >= from })
    if (!buckets.length) throw new Error('No step bucket of the trace covers that range.')
    return buckets
  }

  declare(defineTool({
    name: 'attribute',
    description: describe('attribute'),
    input: v.strictObject({ render: renderInput, feature: text(limits.nameChars), steps: v.optional(v.pipe(v.string(), v.maxLength(32))) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const render = await finished(data.render)
      const trace = await readTrace(context, render.id)
      const feature = findFeature(render, data.feature)
      const index = trace.header.features.indexOf(feature.id)
      if (index < 0) return failed(`"${feature.name}" was not in the trace: dissect the render again if its features changed, then trace it again.`)
      await select(render.id)
      const result = attribute(trace, index, { buckets: bucketsFor(trace.header, data.steps), top: studio.trace.componentsTop })
      const names = namesOf(trace.header)
      return {
        output: {
          ok: true, render: render.id, feature: feature.name,
          components: result.ranked.map((item, rank) => ({
            rank: rank + 1, lora: names.get(item.ref.sha256) ?? item.ref.sha256.slice(0, 8), sha256: item.ref.sha256, component: componentText(item.ref),
            inside: n3(item.inside), outside: n3(item.outside), specificity: n3(item.specificity), score: n3(item.score), steps_active: item.stepsActive,
          })),
          loras: result.loras.map((lora) => ({ lora: lora.name, sha256: lora.sha256, share: result.total > 0 ? n3(lora.inside / result.total) : 0 })),
          blocks: [...result.blocks].sort((a, b) => b.score - a.score).slice(0, 6).map((block) => ({ block: block.block, score: n3(block.score) })),
          unexplained: n3(result.unexplained),
        },
      }
    }),
  }))

  declare(defineTool({
    name: 'ablate',
    description: describe('ablate'),
    input: v.strictObject({
      render: renderInput, mode: v.picklist(['keep', 'drop']), signature: v.optional(renderInput),
      components: v.optional(v.pipe(v.array(text(limits.nameChars + 64)), v.minLength(1), v.maxLength(200))), feature: v.optional(text(limits.nameChars)),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      needEyes()
      const { store } = backendOf(context)
      const render = await finished(data.render)
      if (!render.trace) return failed('Trace the render first: components are read from its trace.')
      if (!data.signature === !data.components) return failed('Name what to switch: a signature, or components, not both.')
      const header = await store.readTraceHeader(context.ownerId, render.id)
      if (!header) return failed('This render\'s trace header is gone: trace it again.')
      const session = await sessionOf(context)
      const signature = data.signature ? signatureOf(session, data.signature) : null
      const picked: ComponentRef[] = signature ? signature.components.map((item) => item.ref) : data.components!.map((item) => resolveComponent(header, item))
      const featureName = data.feature ?? signature?.feature
      if (!featureName) return failed('Name the feature to judge (feature): components alone do not say which one.')
      const feature = findFeature(render, featureName)
      if (!feature.mask && feature.phrase) return failed(`"${feature.name}" has no mask on this render, so there is no region to judge.`)
      const rack = data.mode === 'keep' ? keepOnlyRack(render.recipe.rack, picked, header) : dropRack(render.recipe.rack, picked, header)
      await select(render.id)
      const activity = context.record({ kind: 'ablate', label: `${data.mode === 'keep' ? 'Only' : 'Without'} ${picked.length} components`, status: 'running', detail: null, imageId: render.id })
      const [made] = await queueRenders(context, session, [{
        rack, seed: render.recipe.seed, prompt: render.recipe.prompt, negative: render.recipe.negative, tags: ['ablation'],
        label: `${data.mode === 'keep' ? 'Only' : 'Without'} ${signature?.name ?? `${picked.length} components`} · seed ${render.recipe.seed}`,
      }])
      cancelOnAbort(context, [made])
      await settle(context)
      const { complete, failed: failures } = await finishedRenders(context, [made])
      if (!complete.length) {
        context.update(activity, { status: 'failed', detail: failures[0]?.error ?? 'The ablation did not finish.' })
        return failed(`The ablation render did not finish: ${failures[0]?.error ?? 'unknown'}.`)
      }
      // the feature is judged in the same region of both pictures: the original's mask crop
      const trait = { trait: feature.name, rubric: '', phrase: feature.phrase }
      const region = await traitPicture(context, render, feature.mask)
      const original = feature.score ?? (await askTrait(context, render, trait, region, `Scoring "${feature.name}" on the original`)).score
      const ablated = await askTrait(context, complete[0], trait, await regionPicture(context, complete[0], region.box), `Scoring "${feature.name}" in the ablation`)
      await store.updateRender(context.ownerId, complete[0].id, (current) => ({ ...current, verdict: `${feature.name}: ${verdictText(ablated)}`, scores: { ...current.scores, features: { ...current.scores.features, [feature.id]: ablated.score } } }))
      if (signature && data.mode === 'drop') {
        // what the feature lost without them is the evidence on each component
        const lost = n3(original - ablated.score)
        await store.updateSession(session.id, (current) => ({
          ...current, signatures: current.signatures.map((item) => item.id !== signature.id ? item : { ...item, components: item.components.map((component) => ({ ...component, evidence: { ...component.evidence, ablation: lost } })) }),
        }))
      }
      context.update(activity, { status: 'done', label: `${feature.name}: ${original} → ${ablated.score}`, detail: ablated.verdict, imageId: complete[0].id })
      const ratio = original > 0 ? ablated.score / original : 0
      return {
        output: {
          ok: true, render: render.id, ablation: complete[0].id, mode: data.mode, feature: feature.name, components: picked.length, original: original, ablated: ablated.score, delta: n3(original - ablated.score),
          reading: data.mode === 'keep'
            ? (ratio >= 0.7 ? 'The feature stays with only these components: they are enough for it.' : 'The feature fades with only these components: they are not enough alone.')
            : (ratio <= 0.5 ? 'The feature goes without these components: they are needed for it.' : 'The feature stays without these components: something else carries it too.'),
          verdict: ablated.verdict,
        },
      }
    }),
  }))

  declare(defineTool({
    name: 'signature',
    description: describe('signature'),
    input: v.strictObject({ name: text(limits.nameChars), render: renderInput, feature: text(limits.nameChars), top: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(studio.trace.componentsTop))) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const { store } = backendOf(context)
      const render = await finished(data.render)
      const trace = await readTrace(context, render.id)
      const feature = findFeature(render, data.feature)
      const index = trace.header.features.indexOf(feature.id)
      if (index < 0) return failed(`"${feature.name}" was not in the trace: trace the render again after dissecting it.`)
      const top = data.top ?? studio.trace.componentsTop
      const ranked = attribute(trace, index, { top }).ranked
      if (!ranked.length) return failed(`No component pushed inside "${feature.name}": there is nothing to keep.`)
      const signature: Signature = { id: uuidv7(), name: data.name, feature: feature.name, components: signatureFrom(ranked, top), source: { render: render.id }, causal: null, createdAt: Date.now() }
      await store.updateSession(context.ownerId, (session) => ({ ...session, signatures: [...session.signatures, signature] }))
      await recordFingerprint(context, signature, namesOf(trace.header)).catch(() => {})
      const bySource = [...new Set(signature.components.map((item) => item.ref.sha256))]
      return { output: { ok: true, signature: signature.id, name: signature.name, feature: feature.name, components: signature.components.length, loras: bySource.map((sha256) => ({ lora: namesOf(trace.header).get(sha256) ?? sha256.slice(0, 8), sha256 })), next: 'Prove it with ablate (keep, then drop) before forging it.' } }
    }),
  }))

  declare(defineTool({
    name: 'hunt',
    description: describe('hunt'),
    input: v.strictObject({
      trait: v.optional(text(limits.nameChars)), rubric: v.optional(text(limits.longTextChars)), phrase: v.optional(text(limits.nameChars)),
      prompts: v.optional(v.pipe(v.array(text(limits.promptChars)), v.minLength(1), v.maxLength(64))),
      budget: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(studio.hunt.rendersMax))),
      pool: v.optional(v.pipe(v.array(loraInput), v.minLength(1), v.maxLength(studio.rackMax * 4))),
    }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async () => {
      try { return await huntStep(context, data) } catch (error) {
        context.signal.throwIfAborted()
        return failed(error instanceof Error ? error.message : String(error))
      }
    }),
  }))

  // ---- Forging ----

  /** The LoRAs a draft's components come from, as rack entries at strength 1 (a preview's sources), and their names. */
  async function sourcesOf(draft: Pick<ForgeDraft, 'parts' | 'extra'>, session: ForgeSession, entries: readonly ShelfEntry[]) {
    const shas = new Set<string>()
    for (const part of draft.parts) for (const component of session.signatures.find((item) => item.id === part.signature)?.components ?? []) shas.add(component.ref.sha256)
    for (const item of draft.extra) shas.add(item.ref.sha256)
    const sources = [...shas].map((sha256) => {
      const entry = bySha(entries, sha256)
      if (!entry) throw new Error('A LoRA this draft takes components from is not installed any more.')
      return rackEntry(entry, 1)
    })
    return sources
  }
  const FORM: ForgeDraft['form'] = { name: '', description: '', triggers: [], tags: [], strength: 1, examples: [] }

  declare(defineTool({
    name: 'forge',
    description: describe('forge'),
    input: v.strictObject({
      draft: v.optional(renderInput),
      parts: v.optional(v.pipe(v.array(v.strictObject({ signature: renderInput, scale: v.optional(v.pipe(v.number(), v.minValue(-2), v.maxValue(2)), 1) })), v.maxLength(32))),
      extra: v.optional(v.pipe(v.array(v.strictObject({ component: text(limits.nameChars + 64), scale: v.optional(v.pipe(v.number(), v.minValue(-2), v.maxValue(2)), 1) })), v.maxLength(200))),
      rank: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(studio.forge.rankMax))),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const { store } = backendOf(context)
      const session = await sessionOf(context)
      const existing = data.draft ? draftOf(session, data.draft) : null
      const parts = data.parts ? data.parts.map((part) => ({ signature: signatureOf(session, part.signature).id, scale: part.scale })) : existing?.parts ?? []
      let extraRefs = existing?.extra ?? []
      if (data.extra) {
        const header = await anyHeader()
        extraRefs = data.extra.map((item) => ({ ref: resolveComponent(header, item.component), scale: item.scale }))
      }
      if (!parts.length && !extraRefs.length) return failed('A draft needs something to take: signatures (parts) or single components (extra).')
      const rank = data.rank ?? existing?.rank ?? null
      const entries = await shelf(context)
      const now = Date.now()
      const draft: ForgeDraft = { id: existing?.id ?? uuidv7(), parts, extra: extraRefs, rank, form: existing?.form ?? { ...FORM, triggers: [], tags: [], examples: [] }, previews: existing?.previews ?? [], saved: existing?.saved ?? null, createdAt: existing?.createdAt ?? now, updatedAt: now }
      const sources = await sourcesOf(draft, session, entries)
      const spec = composeSpec(draft, session.signatures, sources.map((source) => ({ name: source.name, sha256: source.sha256 })))
      const estimate = estimateRank(spec)
      if (!spec.components.length) return failed('The parts cancel out: no component is left to take.')
      if (rank === null && estimate.exact > studio.forge.rankMax) return failed(`Taking every component exactly needs rank ${estimate.exact}, above the ${studio.forge.rankMax} maximum: pass rank (at most ${studio.forge.rankMax}) to compress it.`)
      await store.updateSession(session.id, (current) => ({ ...current, drafts: existing ? current.drafts.map((item) => item.id === draft.id ? draft : item) : [...current.drafts, draft] }))
      // the preview: the concept rendered with only the draft's components on, on the request's seeds
      let previews: string[] = []
      if (session.concept.prompt.trim()) {
        previews = await queueRenders(context, session, turnSeeds(context, 2).map((seed) => ({ rack: sources, seed, tags: ['preview' as const], draft: draft.id, label: `Draft preview · seed ${seed}` })))
        await store.updateSession(session.id, (current) => ({ ...current, drafts: current.drafts.map((item) => item.id === draft.id ? { ...item, previews: [...item.previews, ...previews] } : item) }))
      }
      return {
        output: {
          ok: true, draft: draft.id, components: spec.components.length, modules: estimate.modules, exact_rank: estimate.exact, rank: estimate.rank, loras: sources.map((source) => ({ lora: source.name, sha256: source.sha256 })),
          previews, ...(previews.length ? {} : { note: 'No preview was queued: the session has no concept yet.' }),
        },
      }
    }),
  }))

  declare(defineTool({
    name: 'forge_test',
    description: describe('forge_test'),
    input: v.strictObject({ draft: renderInput, prompts: v.optional(v.pipe(v.array(text(limits.promptChars)), v.minLength(1), v.maxLength(16))) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      needEyes()
      const { store } = backendOf(context)
      const session = await sessionOf(context)
      const draft = draftOf(session, data.draft)
      const count = studio.forge.previewPrompts
      let prompts = data.prompts
      if (!prompts) {
        const held: string[] = []
        for (const part of draft.parts) {
          const source = session.signatures.find((item) => item.id === part.signature)?.source
          const hunt = source && 'hunt' in source ? await store.hunt(session.id, source.hunt) : null
          for (const prompt of hunt?.heldOut ?? []) if (!held.includes(prompt)) held.push(prompt)
        }
        prompts = [...held, ...Array.from({ length: Math.max(0, count - held.length) }, () => session.concept.prompt)].filter((prompt) => prompt.trim()).slice(0, count)
      }
      if (!prompts.length) return failed('Nothing to test with: pass prompts, or set the concept.')
      const sources = await sourcesOf(draft, session, await shelf(context))
      const seeds = turnSeeds(context, prompts.length)
      const activity = context.record({ kind: 'forge-test', label: `Testing the draft on ${prompts.length} prompts`, status: 'running', detail: null, imageId: null })
      const ids = await queueRenders(context, session, prompts.flatMap((prompt, at) => [
        { rack: sources, seed: seeds[at], prompt, tags: ['preview' as const], draft: draft.id, label: `Draft test · seed ${seeds[at]}` },
        { rack: [], seed: seeds[at], prompt, tags: ['preview' as const], label: `No LoRAs · seed ${seeds[at]}` },
      ]))
      cancelOnAbort(context, ids)
      await settle(context)
      const { complete } = await finishedRenders(context, ids)
      const pairs: { prompt: string; with: number; without: number; renders: string[] }[] = []
      for (const [at, prompt] of prompts.entries()) {
        const [a, b] = [complete.find((render) => render.id === ids[at * 2]), complete.find((render) => render.id === ids[at * 2 + 1])]
        if (!a || !b) continue
        const [withDraft, without] = [await rateWhole(context, a, prompt, `Testing the draft (${at + 1}/${prompts.length})`), await rateWhole(context, b, prompt, `Testing the baseline (${at + 1}/${prompts.length})`)]
        await store.updateRender(context.ownerId, a.id, (current) => ({ ...current, scores: { ...current.scores, concept: withDraft.score }, verdict: verdictText(withDraft) }))
        await store.updateRender(context.ownerId, b.id, (current) => ({ ...current, scores: { ...current.scores, concept: without.score }, verdict: verdictText(without) }))
        pairs.push({ prompt: excerpt(prompt, 80), with: withDraft.score, without: without.score, renders: [a.id, b.id] })
      }
      if (!pairs.length) { context.update(activity, { status: 'failed', detail: 'No pair finished.' }); return failed('No pair of renders finished.') }
      await store.updateSession(session.id, (current) => ({ ...current, drafts: current.drafts.map((item) => item.id === draft.id ? { ...item, previews: [...new Set([...item.previews, ...pairs.map((pair) => pair.renders[0])])] } : item) }))
      const withMean = mean(pairs.map((pair) => pair.with))
      const withoutMean = mean(pairs.map((pair) => pair.without))
      context.update(activity, { status: 'done', label: `Draft ${withMean}/10 against ${withoutMean}/10 without`, detail: null, imageId: pairs[0].renders[0] })
      return { output: { ok: true, draft: draft.id, prompts: pairs.length, with_draft: withMean, baseline: withoutMean, delta: n3(withMean - withoutMean), pairs } }
    }),
  }))

  declare(defineTool({
    name: 'fill_save_form',
    description: describe('fill_save_form'),
    input: v.strictObject({
      draft: renderInput, name: text(limits.nameChars), description: v.pipe(v.string(), v.trim(), v.maxLength(limits.descriptionChars)),
      triggers: v.pipe(v.array(text(limits.tagChars)), v.maxLength(limits.tagCount)), tags: v.pipe(v.array(text(limits.tagChars)), v.maxLength(limits.tagCount)),
      strength: strengthInput, examples: v.pipe(v.array(renderInput), v.maxLength(12)),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const { store } = backendOf(context)
      const session = await sessionOf(context)
      const draft = draftOf(session, data.draft)
      if (draft.saved) return failed('This draft is saved already; make a new draft to change it.')
      const examples: string[] = []
      for (const ref of data.examples) {
        const render = await finished(ref).catch(() => null)
        if (!render) return failed(`Example "${ref}" is not a finished render of this session.`)
        if (!examples.includes(render.id)) examples.push(render.id)
      }
      const form = { name: data.name, description: data.description, triggers: data.triggers, tags: data.tags, strength: data.strength, examples }
      await store.updateSession(session.id, (current) => ({ ...current, drafts: current.drafts.map((item) => item.id === draft.id ? { ...item, form, updatedAt: Date.now() } : item) }))
      return { output: { ok: true, draft: draft.id, form: { name: form.name, triggers: form.triggers, tags: form.tags, strength: form.strength, examples: form.examples.length }, note: 'The form is filled. The user opens Save LoRA to check it and save: you cannot save.' } }
    }),
  }))

  // ---- Scouting and status ----

  scout.register(context)

  declare(defineTool({
    name: 'status',
    description: describe('status'),
    input: v.strictObject({
      goal: v.optional(text(limits.nameChars * 2)), steps: v.optional(v.pipe(v.array(text(limits.nameChars * 2)), v.maxLength(24))),
      step: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))), state: v.optional(v.picklist(['todo', 'doing', 'done', 'skipped'])),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      if (data.step !== undefined && !data.state) return failed('Mark a step with state: todo, doing, done or skipped.')
      const session = await backendOf(context).store.updateSession(context.ownerId, (current) => {
        const previous = current.status
        const goal = data.goal ?? previous?.goal ?? ''
        let steps = data.steps ? data.steps.map((step) => ({ text: step, state: 'todo' as const })) : previous?.steps ?? []
        if (data.step !== undefined) {
          if (data.step > steps.length) throw new Error(`The checklist has ${steps.length} steps.`)
          steps = steps.map((step, at) => at === data.step! - 1 ? { ...step, state: data.state! } : step)
        }
        return { ...current, status: { goal, steps, at: Date.now() } }
      })
      return { output: { ok: true, goal: session.status?.goal ?? '', steps: session.status?.steps.map((step, at) => `${at + 1}. ${step.state}: ${step.text}`) ?? [] } }
    }),
  }))
}

/** The forge agent's toolset (agent doc `toolsets/lora-forge`; the profile `lora-forge` is in profile.ts). */
export const loraForge: Toolset = {
  id: 'lora-forge',
  instructions: (context) => context.docs.render(DOC, 'Instructions', { images: context.images }),
  register,
  subagents: scout.subagents,
  pending,
  finish: async (context) => { await endTask(context) },
}
