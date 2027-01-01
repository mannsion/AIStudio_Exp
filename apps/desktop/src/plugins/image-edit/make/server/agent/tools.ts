import { makeBackend } from '../context'
import * as v from 'valibot'
import type { TemplateValue } from '~/lib/agent-docs/format'
import { engineRegistry } from '~/lib/engines'
import { editGuide, engineSummary, generationGuide, promptKind, samplingWarnings, takesNegative } from '~/lib/image-inference/instructions'
import { withoutLeadingTriggers } from '~/lib/image-inference/prompt'
import { layoutProblem, type GridBox, type LayoutElement } from '~/lib/image-inference/layout'
import { editsTakeReferences, type EditSizeRequest, type ImageEditInput } from '~/lib/image-inference/plan'
import { treeLabel } from '~/lib/image-inference/loras'
import { inferenceProblem, type ActiveImageInference } from '~/lib/image-inference/config'
import type { ScratchImageMetadata } from '~/plugins/image-edit/make/contracts/types'
import {
  createImageValidation, imageIdSchema, imageSeedSchema } from '~/plugins/image-edit/make/contracts/validation'
import { type AgentToolResult, defineTool, type JsonValue, excerpt, once, runImage, useConfiguredTool } from '~/server/agents/tools'
import { controlArgumentSchema, controlFromArgument, type ControlArgument } from '~/lib/image-inference/control-schema'
import { DETAIL_CONTROLS, DETAIL_REGIONS, detailBounds, type DetailControl, type DetailRegion } from '~/lib/image-inference/detail'
import { clipSkipEntries, clipSkipOf, denoiseSchema, editToolValues, createNegativeSchema, recordedEdit } from '~/server/agents/toolsets/image-tools'
import type { Toolset, ToolsetContext } from '~/server/agents/toolsets/types'
import { engineInference, setupDepsOf, sessionRunSize } from '../session-setup'
import { applyKnowledge, findEngine, registerEngineTools, syncTurnInference, turnEngine, turnInference } from './engine-tools'
import { registerScoutTools, scouting, scoutSubagents } from './scout-tools'
import { registerTaskTools, afterImage, endTask, pending, resumeLastLoop, type TaskStep } from './tasks'
import { registerRateTool, wantsEdit } from './rate'
import { registerLoraSearchTool } from './lora-search'
import { pictureForModel } from '~/server/agents/model-picture'

/**
 * Image session: Make's flat tool set for an image-session subject.
 * Every image is saved to the session gallery with its metadata.json; image tools wait for the run. Prompting rules,
 * the edit tool's inputs and the negative prompt follow the agent's image engine for the turn (use_model). Loops and
 * learning (loop, learn, stop_task, rate) are registered by `./tasks` and `./rate` (W3); this module calls their hooks
 * after every finished image and lets them attach their own tools.
 */

const DOC = 'toolsets/image-session'

/** The turn's image inference; the session engine always loads it for this toolset (catalog `imageEngine`). */
function inferenceOf(context: ToolsetContext) {
  if (!context.imageInference) throw new Error('The image session tools need the agent\'s image engine.')
  return context.imageInference
}

const instructions = async (context: ToolsetContext) => {
  const inference = inferenceOf(context)
  const store = makeBackend(context.services).images
  const session = await store.get(context.ownerId)
  return context.docs.render(DOC, 'Instructions', {
    generation: generationGuide(inference, context.docs, await sessionRunSize(store, context.ownerId, inference, context.policies)), edits: editGuide(inference, context.docs), images: context.images,
    research: context.toolsets.includes('research'), scout: scouting(context), engines: engineRegistry(context.catalog).image.length > 1,
    negative: takesNegative(turnInference(context).get()), engine: turnEngine(context, inference).label, concept: session?.concept ?? '', detail: Boolean(inference.definition.detail),
  })
}

/** The image an edit chain starts from and every edit on the way, oldest first. */
/** What the edit tool says when the request did not ask to edit. */
const NOT_AN_EDIT = 'Not an edit: the user did not ask to edit, so this is a new image. Call generate with the whole prompt and the change in it. Nothing was changed.'

async function lineage(store: ReturnType<typeof makeBackend>['images'], sessionId: string, imageId: string, limit: number): Promise<ScratchImageMetadata[]> {
  const chain: ScratchImageMetadata[] = []
  let current = await store.metadata(sessionId, imageId)
  while (current && chain.length < limit) {
    chain.unshift(current)
    current = current.sourceImageId ? await store.metadata(sessionId, current.sourceImageId) : null
  }
  return chain
}

/** The optional `control` argument of generate and edit (ControlNet): a session image by id (or a pose) and how it steers. */
const controlEntries = { control: v.optional(controlArgumentSchema(imageIdSchema)) }
const controlOf = (data: { control?: ControlArgument<string> }) => data.control ? controlFromArgument(data.control) : undefined

/** The optional `layout` argument of generate and edit: where each thing goes, a box [top, left, bottom, right] on a 0–1000 grid. */
const layoutEntries = (promptChars: number) => ({
  layout: v.optional(v.pipe(v.array(v.strictObject({
    noun: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(40)),
    box: v.pipe(v.array(v.pipe(v.number(), v.minValue(0), v.maxValue(1000))), v.length(4)),
    desc: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(promptChars)),
    label: v.optional(v.picklist(['character', 'object', 'text'])),
  })), v.minLength(1), v.maxLength(64))),
})
type LayoutArgument = { noun: string; box: number[]; desc: string; label?: 'character' | 'object' | 'text' }
const layoutOf = (argument: LayoutArgument[] | undefined): LayoutElement[] | undefined =>
  argument?.map((item) => ({ noun: item.noun, box: item.box as GridBox, desc: item.desc, ...(item.label ? { label: item.label } : {}) }))

/**
 * Why a layout cannot be used, in one sentence: the engine has none, takes none on edits, or the layout does not fit it.
 * Null when it can (the prompt is then the caption citing each element as {{0}}, {{1}}…).
 */
export function layoutRefusal(layout: { format: 'flux3' | 'moss' | 'vgl'; edits: boolean; maxBoxes: number } | undefined, label: string, elements: LayoutElement[], caption: string, edit: boolean): string | null {
  if (!layout) return `${label} takes no layout boxes; describe where things go in the prompt instead.`
  if (edit && !layout.edits) return `${label} edits take no layout boxes; layout works on generate.`
  return layoutProblem(layout.format, caption, elements, { edit, maxBoxes: layout.maxBoxes })
}

const subjectsOf = (text: string | undefined): string[] => text ? text.split(',').map((item) => item.trim()).filter(Boolean) : []

/** The turns whose first generate result already carried the sampling warnings (once per request). */
const warned = new WeakSet<object>()

/** A detail pass as the agent writes it (generate's `detail`, the detail tool): the run request's part and the reference picture's id. */
type DetailArgument = { region: DetailRegion; prompt: string; strength?: number; control?: DetailControl; reference?: string; control_strength?: number }
const detailOf = (data: DetailArgument) => ({
  detail: { region: data.region, prompt: data.prompt, strength: data.strength, control: data.control, controlStrength: data.control_strength },
  detailReferenceId: data.reference,
})

function register(context: ToolsetContext) {
  const registry = engineRegistry(context.catalog)
  const { imageLabelSchema } = createImageValidation(context.policies)
  const label = v.optional(imageLabelSchema)
  const prompt = v.pipe(v.string(), v.minLength(1), v.maxLength(context.policies.validation.promptChars))
  const negativeSchema = createNegativeSchema(context.policies)
  const origin = { by: 'agent' as const, request: context.request.slice(0, context.policies.validation.longTextChars), messageId: context.messageId, model: context.model }
  const inference = inferenceOf(context)
  const now = () => turnInference(context).get()
  const engine = inference.definition
  const describe = (tool: string, values: Record<string, TemplateValue> = {}) => context.docs.render(DOC, `Tool: ${tool}`, values)
  const kind = promptKind(inference, context.docs)
  const editing = inference.edit.definition.editing
  const clipEngine = registry.image.find((item) => item.clipSkip) ?? engine
  const withNegative = <T extends v.ObjectEntries>(entries: T) => v.strictObject({ ...entries, negative: v.optional(negativeSchema) })
  const negativeOf = (data: object, active = now()) => 'negative' in data && typeof data.negative === 'string' && takesNegative(active) ? data.negative : undefined
  const editEngine = inference.edit.definition
  // the detail pass of engines that have one (detail.ts): one body region redrawn from its own prompt, held to the picture's own
  // lines or a reference picture's, bounded by the policies
  const bounds = detailBounds(context.policies)
  const detailEntries = {
    region: v.picklist(DETAIL_REGIONS), prompt,
    strength: v.optional(v.pipe(v.number(), v.minValue(bounds.strength.min), v.maxValue(bounds.strength.max))),
    control: v.optional(v.picklist(DETAIL_CONTROLS)),
    reference: v.optional(imageIdSchema),
    control_strength: v.optional(v.pipe(v.number(), v.minValue(bounds.controlStrength.min), v.maxValue(bounds.controlStrength.max))),
  }

  const latestSeed = async (): Promise<number | undefined> => {
    const session = await makeBackend(context.services).images.get(context.ownerId)
    const target = session?.currentImageId
    if (!target) return undefined
    const meta = await makeBackend(context.services).images.metadata(context.ownerId, target)
    const value = meta?.parameters.seed
    return typeof value === 'number' ? value : undefined
  }

  /**
   * The seed a generate call asks for: undefined when none is given (the session's default seed, random unless one is
   * set), null for "new" (a fresh seed even over a session default), the current image's for "same", else the number itself.
   */
  const seedOf = async (text: string | undefined): Promise<number | null | undefined> => {
    if (!text) return undefined
    if (text.toLowerCase() === 'new') return null
    if (text.toLowerCase() === 'same') {
      const seed = await latestSeed()
      if (seed === undefined) throw new Error('seed "same" needs a current image made with a seed; there is none. Use "new" or a number.')
      return seed
    }
    return v.parse(imageSeedSchema, Number(text))
  }

  // the running loop or learn task advances after each finished image; when that fails (a rating that did not answer)
  // the tool still reports the image it made, with the failure in its task line
  const afterGenerate = async (imageId: string | null): Promise<TaskStep | null> => {
    if (!imageId) return null
    try { return await afterImage(context, imageId) } catch (error) {
      context.signal.throwIfAborted()
      const message = error instanceof Error ? error.message : String(error)
      context.record({ kind: 'task', label: 'The task step failed', status: 'failed', detail: message, imageId })
      return { note: `The task step failed: ${message}`, ended: false }
    }
  }
  /** The marker a task step gives the chat (which loop image or learn attempt, and its score), for grouping the log. */
  const markerOf = (step: TaskStep): Record<string, JsonValue> => step.loop || step.attempt
    ? { step: { ...(step.loop ? { loop: step.loop } : {}), ...(step.attempt ? { attempt: step.attempt } : {}), ...(step.score !== undefined ? { score: step.score } : {}) } }
    : {}

  /** The size an image came out at ("2016×1152"), for the agent to say: with a second pass it is larger than the size drawn. */
  const sizeOf = async (imageId: string): Promise<string | null> => {
    const made = await makeBackend(context.services).images.metadata(context.ownerId, imageId).catch(() => null)
    return made?.image ? `${made.image.width}×${made.image.height}` : null
  }

  const generateEntries = {
    prompt, label,
    count: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1)), 1),
    // this image's own step count, bounded by the steps policy; it outranks every other source of steps (the guide says when to use it)
    steps: v.optional(v.pipe(v.number(), v.integer(), v.minValue(context.policies.images.steps.min), v.maxValue(context.policies.images.steps.max))),
    seed: v.optional(v.pipe(v.string(), v.trim(), v.regex(/^(same|new|\d+)$/i, 'seed is "same", "new" or a whole number'))),
    subjects: v.optional(v.pipe(v.string(), v.maxLength(context.policies.validation.labelChars))),
    knowledge: v.optional(v.boolean(), true),
    // one image on another engine's setup, without switching the session
    engine: v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(80))),
    ...controlEntries,
    ...layoutEntries(context.policies.validation.promptChars),
    ...clipSkipEntries(clipEngine, context.policies),
  }
  /** The session's setup resolved on another engine, once per turn per engine (nothing saved). */
  const otherEngines = new Map<string, Promise<ActiveImageInference>>()
  const inferenceOn = (engineId: string): Promise<ActiveImageInference> => {
    let found = otherEngines.get(engineId)
    if (!found) {
      const deps = setupDepsOf(context.services)
      if (!deps) return Promise.reject(new Error('The image settings cannot be read here.'))
      found = engineInference(makeBackend(context.services).images, context.ownerId, engineId, context.docs, deps)
      otherEngines.set(engineId, found)
    }
    return found
  }

  useConfiguredTool(context, 'image-session', defineTool({
    name: 'generate', locked: true,
    description: describe('generate', { prompt_kind: kind, engine: engineSummary(inference), guidance: takesNegative(inference), clip_skip: inference.clipSkip, detail: Boolean(engine.detail) }),
    // engines with a detail pass take `detail`
    input: engine.detail ? withNegative({ ...generateEntries, detail: v.optional(v.strictObject(detailEntries)) }) : withNegative(generateEntries),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      if (data.seed !== undefined && data.seed.toLowerCase() !== 'new' && data.count > 1) return { output: 'A fixed seed makes identical images; use count 1 with a seed, or leave the seed out (or "new") for variations.' }
      const seed = await seedOf(data.seed)
      const control = controlOf(data)
      const layout = layoutOf(data.layout)
      // another engine's image: its own setup, resolved once per turn; the session stays as it is
      let elsewhere: ActiveImageInference | null = null
      if (data.engine) {
        const target = findEngine(registry.image, data.engine)
        if (!target) return { output: { ok: false, error: `No image engine matches "${data.engine}". Engines: ${registry.image.map((item) => `${item.id} (${item.short})`).join(', ')}.` } }
        if (target.id !== now().engine) {
          try { elsewhere = await inferenceOn(target.id) } catch (error) { return { output: { ok: false, error: `${target.label} cannot make an image here: ${error instanceof Error ? error.message : String(error)}` } } }
          const problem = inferenceProblem(elsewhere)
          if (problem) return { output: { ok: false, error: `${target.label} cannot make an image here: ${problem.reason}` } }
        }
      }
      if (layout) {
        const active = elsewhere ?? now()
        const problem = layoutRefusal(active.definition.layout, turnEngine(context, active).label, layout, data.prompt, false)
        if (problem) return { output: { ok: false, error: problem } }
      }
      // the session's setup as it is now, from RAM unless something changed it (the user's /config, the sessions agent, a
      // preset, the library): a model or engine changed meanwhile runs on the next image, inside a loop or a count as well
      if (!elsewhere) await syncTurnInference(context).catch(() => {})
      // the loop left from before carries on in code when the user asked to continue (the agent need not call loop)
      const carried = elsewhere ? null : await resumeLastLoop(context).catch(() => null)
      // the setup changed under the turn (syncTurnInference noticed): the model is told once, with the result
      const changed = turnInference(context).note
      turnInference(context).note = null
      // a model card's sampling warning comes with the first result of the request only, and never ends the work
      const warnings = warned.has(context) ? [] : samplingWarnings(elsewhere ?? now())
      if (warnings.length) warned.add(context)
      const applied = data.knowledge && !elsewhere ? await applyKnowledge(context, subjectsOf(data.subjects), data.prompt) : null
      const made: JsonValue[] = []
      let step: TaskStep | null = null
      // code writes the label when the model leaves it out: the prompt's start past the LoRAs' trigger words (the
      // composer adds those anyway), numbered within a count
      const named = data.label ?? withoutLeadingTriggers(data.prompt, (elsewhere ?? now()).loras.flatMap((lora) => lora.triggerWords))
      const labelOf = (index: number) => excerpt(`${data.count > 1 ? `${named} (${index + 1}/${data.count})` : named}${elsewhere ? ` · ${turnEngine(context, elsewhere).short}` : ''}`, context.policies.validation.labelChars)
      // the user decides the size: their /config Size, else the engine's default (Qwen-Image: 2688×1536, 16:9); generate takes none
      for (let index = 0; index < data.count; index++) {
        if (index > 0 && !elsewhere) await syncTurnInference(context).catch(() => {})
        const run = await runImage(context, {
          kind: 'generate', label: labelOf(index),
          cancel: () => makeBackend(context.services).scratchJobs.cancel(context.ownerId),
          start: () => makeBackend(context.services).scratchJobs.start({
            kind: 'generate', sessionId: context.ownerId, origin, inference: elsewhere ?? now(), prompt: data.prompt, negative: negativeOf(data, elsewhere ?? now()), label: labelOf(index),
            // count makes seed variations: past the first image a fixed session seed never repeats (null draws a new one)
            tags: subjectsOf(data.subjects), steps: data.steps, seed: seed === undefined && index > 0 ? null : seed, clipSkip: (elsewhere ?? now()).definition.clipSkip ? clipSkipOf(data) : undefined,
            control: control?.control, controlImageId: control?.picture, layout, ...('detail' in data && data.detail ? detailOf(data.detail as DetailArgument) : {}),
          }),
          note: 'Saved to the gallery with its metadata; it is now the current image.',
        })
        if (!run.imageId) { made.push(run.result.output); break }
        // a running task counts (and rates) every image of a count; each image's note goes with it
        step = await afterGenerate(run.imageId)
        const size = await sizeOf(run.imageId)
        const result = size && run.result.output && typeof run.result.output === 'object' && !Array.isArray(run.result.output) ? { ...run.result.output, size } : run.result.output
        made.push(step && data.count > 1 ? { ...(result as Record<string, JsonValue>), task: step.note } : result)
        if (step?.ended) break
      }
      // what an older, collapsed copy of this result still says (the live window keeps only `brief` of old results)
      const ids = made.flatMap((item) => item && typeof item === 'object' && !Array.isArray(item) && typeof item.image === 'string' ? [item.image] : [])
      const brief = `${ids.length ? `Made ${ids.join(', ')}` : 'No image was made'}${step ? `. ${step.note.split('\n')[0]}` : ''}`
      // the brief and the marker lead: an older result in the live log keeps only its start, which then still says
      // which loop image or attempt this was and its score
      return { output: {
        brief, ...(step ? markerOf(step) : {}), ...(carried ? { loop: carried } : {}), ...(changed ? { setup_changed: changed } : {}), ...(warnings.length ? { sampling_warnings: `Sampling warnings: ${warnings.join(' ')} Mention them once in your final answer; change nothing yourself and keep working (a warning never ends a loop or a task).` } : {}), ...(made.length === 1 ? { image: made[0] } : { images: made }), ...(applied ? { knowledge: applied } : {}),
        ...(step && data.count === 1 ? { task: step.note } : {}),
      } }
    }),
  }))

  // `reference`: a second image of this session the edit takes from ("image 2"); `output`: the size and shape it comes out at
  const edit = async (image: string | undefined, input: ImageEditInput, labelText: string, extra: { reference?: string; output?: EditSizeRequest; controlImageId?: string } = {}): Promise<AgentToolResult> => {
    const backend = makeBackend(context.services)
    const session = await backend.images.get(context.ownerId)
    const source = image ?? session?.currentImageId
    if (!source) return { output: { ok: false, error: 'There is no image yet. Generate one first.' } }
    // the edit setup as it is now (an edit engine or model changed in /config meanwhile applies to this edit)
    await syncTurnInference(context).catch(() => {})
    const run = await runImage(context, {
      kind: 'edit', label: labelText, cancel: () => backend.scratchJobs.cancel(context.ownerId),
      start: () => backend.scratchJobs.start({
        kind: 'edit', sessionId: context.ownerId, sourceImageId: source, referenceImageId: extra.reference, output: extra.output, controlImageId: extra.controlImageId, edit: input, label: labelText, tags: [], origin, inference: now(),
      }),
      note: 'Saved to the gallery as a new image; it is now the current image.',
    })
    // the size it came out at, for the agent to say
    const size = run.imageId ? await sizeOf(run.imageId) : null
    const result: Record<string, JsonValue> = { ...(run.result.output as Record<string, JsonValue>) }
    if (size) result.size = size
    const step = await afterGenerate(run.imageId)
    return { output: step ? { ...markerOf(step), ...result, task: step.note } : result }
  }
  // what the edit comes out as: a size ("1920x1080"), an aspect ratio ("16:10") or "same"; and, for a new shape, how
  const size = v.optional(v.pipe(v.string(), v.trim(), v.maxLength(24)))

  const editLabel = (text: string, label: string | undefined) => excerpt(label ?? text, context.policies.validation.labelChars)
  if (editing.mode === 'instruction') {
    // engines with a frame-keeping edit workflow (Qwen's consistency LoRA) take keep_frame for local fixes on a finished shot;
    // engines that take a reference image (Qwen-Image, Krea 2) take `reference`: a pasted picture or any image of the session
    const references = editsTakeReferences(inference)
    const entries = {
      instruction: v.pipe(v.string(), v.minLength(1), v.maxLength(context.policies.validation.instructionChars)), image: v.optional(imageIdSchema),
      reference: v.optional(imageIdSchema), size, fit: v.optional(v.picklist(['extend', 'crop', 'reframe'])), label, ...controlEntries, ...layoutEntries(context.policies.validation.promptChars),
    }
    useConfiguredTool(context, 'image-session', defineTool({
      name: 'edit', locked: true,
      description: describe('edit', { ...editToolValues(inference), edit_redraw: false, keep_frame: Boolean(editing.keepFrameWorkflow), references }),
      input: editing.keepFrameWorkflow ? v.strictObject({ ...entries, keep_frame: v.optional(v.boolean(), false) }) : v.strictObject(entries),
      run: ({ data, toolCallId }) => once(context, toolCallId, () => {
        if (!wantsEdit(context.request)) return Promise.resolve({ output: { ok: false, error: NOT_AN_EDIT } })
        if (data.reference && !references) return Promise.resolve({ output: { ok: false, error: `${inference.edit.definition.label} edits cannot take a reference image.` } })
        const control = controlOf(data)
        const layout = layoutOf(data.layout)
        if (layout) {
          const problem = layoutRefusal(inference.edit.definition.layout, inference.edit.definition.label, layout, data.instruction, true)
          if (problem) return Promise.resolve({ output: { ok: false, error: problem } })
        }
        return edit(data.image, { mode: 'instruction', instruction: data.instruction, keepFrame: 'keep_frame' in data && data.keep_frame === true, control: control?.control, layout }, editLabel(data.instruction, data.label),
          { reference: data.reference, output: { size: data.size, fit: data.fit }, controlImageId: control?.picture })
      }),
    }))
  } else if (editing.mode === 'img2img') {
    const takesNegative = Boolean(inference.edit.definition.guidance)
    const entries = { instruction: prompt, denoise: denoiseSchema(editing.denoise), image: v.optional(imageIdSchema), size, label, ...controlEntries, ...clipSkipEntries(editEngine, context.policies) }
    useConfiguredTool(context, 'image-session', defineTool({
      name: 'edit', locked: true,
      description: describe('edit', { ...editToolValues(inference), edit_redraw: true, keep_frame: false, references: false }),
      input: takesNegative ? v.strictObject({ ...entries, negative: v.optional(negativeSchema) }) : v.strictObject(entries),
      run: ({ data, toolCallId }) => once(context, toolCallId, () => {
        if (!wantsEdit(context.request)) return Promise.resolve({ output: { ok: false, error: NOT_AN_EDIT } })
        const control = controlOf(data)
        return edit(data.image, { mode: 'img2img', prompt: data.instruction, negative: 'negative' in data ? data.negative : undefined, denoise: data.denoise, clipSkip: clipSkipOf(data), control: control?.control }, editLabel(data.instruction, data.label),
          { output: { size: data.size }, controlImageId: control?.picture })
      }),
    }))
  }

  // a detail redraw of an image already made: one body region of it redrawn on the session's own engine, as a new image
  if (engine.detail) {
    useConfiguredTool(context, 'image-session', defineTool({
      name: 'detail',
      description: describe('detail', { engine: engineSummary(inference) }),
      input: withNegative({ image: v.optional(imageIdSchema), ...detailEntries, label }),
      run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<AgentToolResult> => {
        const backend = makeBackend(context.services)
        const source = data.image ?? (await backend.images.get(context.ownerId))?.currentImageId
        if (!source) return { output: { ok: false, error: 'There is no image yet. Generate one first.' } }
        await syncTurnInference(context).catch(() => {})
        const labelText = editLabel(`Detail · ${data.region} · ${data.prompt}`, data.label)
        const run = await runImage(context, {
          kind: 'edit', label: labelText, cancel: () => backend.scratchJobs.cancel(context.ownerId),
          start: () => backend.scratchJobs.start({
            kind: 'detail', sessionId: context.ownerId, sourceImageId: source, negative: negativeOf(data), label: labelText, tags: [], origin, inference: now(),
            ...detailOf(data),
          }),
          note: 'Saved to the gallery as a new image; it is now the current image.',
        })
        const size = run.imageId ? await sizeOf(run.imageId) : null
        const result: Record<string, JsonValue> = { ...(run.result.output as Record<string, JsonValue>) }
        if (size) result.size = size
        const step = await afterGenerate(run.imageId)
        return { output: step ? { ...markerOf(step), ...result, task: step.note } : result }
      }),
    }))
  }

  useConfiguredTool(context, 'image-session', defineTool({
    name: 'look', locked: true,
    description: describe('look'),
    input: v.strictObject({ image: v.optional(imageIdSchema) }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<AgentToolResult> => {
      const session = await makeBackend(context.services).images.get(context.ownerId)
      const target = data.image ?? session?.currentImageId
      if (!target) return { output: 'There is no image yet.' }
      const chain = await lineage(makeBackend(context.services).images, context.ownerId, target, context.policies.images.lineageMax)
      const image = chain.at(-1)
      if (!image) return { output: 'That image is not in this session.' }
      const record: Record<string, JsonValue> = {
        id: image.id, label: image.label, tags: image.tags, operation: image.operation,
        ...(image.origin.by === 'upload' ? { uploaded: image.origin.filename } : { engine: registry.forWorkflow(image.workflow)?.label ?? image.workflow }), prompt: image.prompt,
        parameters: Object.fromEntries(Object.entries(image.parameters).filter(([name]) => name !== 'prompt')) as Record<string, JsonValue>,
        size: image.image ? `${image.image.width}×${image.image.height}` : null,
        ...(image.loraTree?.length ? { lora_tree: treeLabel(image.loraTree) } : {}),
        // the chain stops at lineageMax: its first image is then an earlier edit, not where the chain began
        base: chain[0] && chain[0].id !== image.id ? { id: chain[0].id, prompt: chain[0].prompt, ...(chain[0].sourceImageId ? { note: 'older edits before this one are not shown' } : {}) } : null,
        edits: chain.slice(1).map((step) => ({ id: step.id, ...recordedEdit(step.workflow, step.prompt, step.parameters, context.catalog) })) as unknown as JsonValue,
      }
      if (!context.images) return { output: record }
      const meta = image.status === 'complete' && image.image ? image : null
      if (!meta?.image) return { output: record }
      const bytes = await makeBackend(context.services).images.readImage(context.ownerId, image.id)
      if (!bytes) return { output: record }
      return { output: record, images: [pictureForModel(bytes, context.policies.agents.modelPictures, meta.image.type)] }
    }),
  }))

  useConfiguredTool(context, 'image-session', defineTool({
    name: 'find',
    description: describe('find'),
    input: v.strictObject({ query: v.optional(v.pipe(v.string(), v.maxLength(context.policies.validation.queryChars)), '') }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async () => {
      const page = await makeBackend(context.services).images.images(context.ownerId, { query: data.query, limit: context.policies.agents.searchDefault })
      const session = await makeBackend(context.services).images.get(context.ownerId)
      return { output: {
        total: page.total,
        images: page.images.map((image) => ({
          id: image.id, label: image.label, tags: image.tags, size: `${image.width}×${image.height}`, operation: image.operation,
          current: image.id === session?.currentImageId, prompt: excerpt(image.prompt, context.policies.agents.toolResultExcerptChars),
        })),
      } }
    }),
  }))

  useConfiguredTool(context, 'image-session', defineTool({
    name: 'select',
    description: describe('select'),
    input: v.strictObject({ image: imageIdSchema }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async () => {
      await makeBackend(context.services).images.select(context.ownerId, data.image)
      context.record({ kind: 'select', label: 'Made an earlier image current', status: 'done', detail: null, imageId: data.image })
      return { output: { current: data.image } }
    }),
  }))

  registerEngineTools(context, describe)
  registerScoutTools(context)
  registerTaskTools(context)
  registerLoraSearchTool(context, origin, (tool) => describe(tool))
  registerRateTool(context)
}

/** The note Conductor injects when the model stops while a task is unfinished (W3 `tasks.pending`). */
const toolsetPending = async (context: ToolsetContext) => await pending(context)

// no subagents: a second model context thrashes a one-model server's prompt cache; the scout tools run inline
export const imageSession: Toolset = { id: 'image-session', instructions, register, pending: toolsetPending, finish: endTask }

