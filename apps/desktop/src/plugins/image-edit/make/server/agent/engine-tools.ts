import * as v from 'valibot'
import { applicable, appliedKnowledge } from './knowledge'
import { wantsSetupKept } from './rate'
import { makeBackend } from '../context'
import { lastSetupOn, scopeView, sessionInference, sessionRunSize, setupDepsOf } from '../session-setup'
import { forgetSessionInference } from '../setup-cache'
import type { ActiveImageInference, ModelDocs } from '~/lib/image-inference/config'
import type { ImageSession, ResolvedScopeConfig } from '~/plugins/image-edit/make/contracts/types'
import { ownOverrides, sameSetup } from '~/plugins/image-edit/make/domain/scopes'
import { closestInstalled, installedNamed, sortLoras, type ImageModelCatalog, type ImageModelOption } from '~/lib/image-inference/catalog'
import { engineSummary, generationGuide } from '~/lib/image-inference/instructions'
import { loraPolicyOf, loraPolicyProblem } from '~/lib/image-inference/agent-use'
import { runSteps } from '~/lib/image-inference/plan'
import { enginePrompting, presetFor } from '~/lib/image-inference/prompting'
import {
  addBase, addGroup, flattenLoras, loraNames, parseShares, removeLora, setStep, treeLabel, type LoraStep,
} from '~/lib/image-inference/loras'
import type { TemplateValue } from '~/lib/agent-docs/format'
import { engineRegistry, type ImageEngine } from '~/lib/engines'
import { modelLookOf, parseSecondPass, refineLabel } from '~/lib/image-inference/refine'
import { faceLabel, parseFacePass } from '~/lib/image-inference/face'
import { defineTool, type JsonValue, once, useConfiguredTool } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import { companionLoras, modelDocsFor, strongCompanion } from '~/server/image-inference/model-docs'
import { weightroom } from '~/server/weightroom/client'
import { matching, optionLine, plainTags } from '~/server/model-scout/options'

/**
 * The image agent's view of the engine its session runs on (any installed one: `use_engine`, `use_model`), and its hold on the session's image setup:
 * The model is the user's (/config); `add_base_lora`/`add_lora_group`/
 * `set_lora_step`/`remove_lora`/`clear_loras` build its LoRA tree one step at a time (lib/image-inference/loras.ts);
 * `models` lists what an engine has installed (and, with `detail`, reads one model's page). Every setup change is saved to
 * the session's own scope (domain/scopes.ts), so the folders and the workspace's engine presets keep what the session does not set. The turn's
 * generation tools use the engine in effect (`turnInference`); edits keep the setup they started the turn with.
 */

/**
 * The engine the turn's generation tools use: what it started with, until a setup change replaces it. `chosen` is set once
 * the agent picked its own setup this turn (use_model or a LoRA tool), which session knowledge then never overrides.
 */
export type TurnInference = {
  get(): ActiveImageInference
  set(next: ActiveImageInference, chosen?: boolean): void
  readonly chosen: boolean
  /** A note for the next generate result once the setup changed outside the agent (the user's /config, the sessions agent); read once. */
  note: string | null
}
const holders = new WeakMap<object, TurnInference>()

export function turnInference(context: ToolsetContext): TurnInference {
  let holder = holders.get(context)
  if (!holder) {
    if (!context.imageInference) throw new Error('The image session tools need the agent\'s image engine.')
    // the agent's card and LoRA policy (picture setup, agent-use.ts) holds for the whole turn, whatever setup a change resolves to
    const agent = context.imageInference.agent
    let current = context.imageInference
    let chosen = false
    holder = {
      get: () => current,
      set: (next, byAgent = false) => { current = agent && !next.agent ? { ...next, agent } : next; context.imageInference = current; if (byAgent) chosen = true },
      get chosen() { return chosen },
      note: null,
    }
    holders.set(context, holder)
  }
  return holder
}

/** The engine the turn's setup runs on, as the agent reads it ("Qwen 2.1"). */
export const turnEngine = (context: ToolsetContext, active: ActiveImageInference): { id: string; label: string; short: string } => {
  const item = engineRegistry(context.catalog).image.find((engine) => engine.id === active.engine)
  return { id: active.engine, label: item?.label ?? active.engine, short: item?.short ?? active.engine }
}

/**
 * The engine a name means: its id, then its label or short name (any case), then a name that holds or is held by one of them
 * once only letters and digits are compared. Null when nothing or more than one engine fits (a model name is not an engine).
 */
export function findEngine(engines: readonly ImageEngine[], text: string): ImageEngine | null {
  const wanted = text.trim()
  if (!wanted) return null
  const exact = engines.find((engine) => engine.id === wanted)
  if (exact) return exact
  const lower = wanted.toLowerCase()
  const named = engines.filter((engine) => engine.label.toLowerCase() === lower || engine.short.toLowerCase() === lower)
  if (named.length === 1) return named[0]
  const plain = (value: string) => value.toLowerCase().replace(/[^a-z0-9]/g, '')
  const key = plain(wanted)
  if (key.length < 2) return null
  const near = engines.filter((engine) => [engine.id, engine.label, engine.short].map(plain).some((name) => name.length >= 2 && (name.includes(key) || key.includes(name))))
  return near.length === 1 ? near[0] : null
}

/**
 * The model scout's task for a LoRA this line has not installed: its name, the Civitai version the model's own examples used
 * (when they name it), the line it must load on and what to report, so the scout fetches that one LoRA instead of researching.
 */
export function scoutTaskFor(name: string, line: string, model?: { title: string | null; docs?: ModelDocs } | null): string {
  const used = model?.docs?.loras.find((entry) => entry.name.toLowerCase() === name.toLowerCase())
  return `Download the LoRA "${name}"${used?.versionId ? ` (Civitai model version ${used.versionId})` : ''} for ${line}${used && model?.title ? `: the examples of ${model.title} use it` : ''}. Only this LoRA: find its page, check that it loads on the engine, download it and report its installed name, trigger words and strength.`
}

/** What the agent is told about a LoRA that is not installed: how to get it through the scout when it has one, else where the installed ones are. */
function notInstalled(context: ToolsetContext, engine: string, name: string, active: ActiveImageInference): string {
  if (!context.tools.has('scout_models')) return `${engine} has no installed LoRA named "${name}". The models tool shows the installed ones.`
  const task = scoutTaskFor(name, turnEngine(context, active).label, active.model)
  return `${engine} has no installed LoRA named "${name}". To use it, get it first: scout_models with task "${task}", then scout_report (wait true), then add it by the installed name the report gives.`
}

/** Whether the running task is an experiment whose images teach knowledge (a learn task, a learning loop): knowledge is not applied over it. */
export const learningTask = (task: ImageSession['task']) => Boolean(task && (task.kind === 'learn' || (task.kind === 'loop' && task.learn)))

/** Whether the running loop or learn task holds the setup as the user asked (a LoRA search never does). */
const taskKeepsSetup = (task: ImageSession['task']) => Boolean(task && task.kind !== 'loras' && task.keepSetup)

/**
 * What the session learned, applied before a generation: the setups of every knowledge entry that fits the session's
 * engine, the model's families and the request's subjects, merged (appliedKnowledge), saved to the session's setup. A
 * model applies only when it is installed on the session's engine; LoRAs and phrases apply either way. Not while a task learns (its
 * images are the experiment), and not once the agent chose its own model or LoRAs this turn (its choice wins). Returns a
 * line for the tool result, or null when nothing applied.
 */
export async function applyKnowledge(context: ToolsetContext, subjects: string[], text: string): Promise<string | null> {
  const services = context.services
  if (!setupDepsOf(services) || !services.imageCatalog) return null
  const session = await makeBackend(services).images.get(context.ownerId)
  if (!session?.knowledge?.entries.length || learningTask(session.task)) return null
  // the user keeps the setup: knowledge never swaps the model or LoRAs (its phrases still show in the State)
  if (wantsSetupKept(context.request) || taskKeepsSetup(session.task)) return null
  const turn = turnInference(context)
  if (turn.chosen) return null
  const active = turn.get()
  const engine = active.engine
  const catalog = await services.imageCatalog(engine)
  const option = catalog.models.find((item) => item.name === (active.model.name ?? catalog.defaultModel))
  const entries = applicable(session.knowledge, { engine, families: option?.lineage ?? [], subjects, text })
  if (!entries.length) return null
  const applied = appliedKnowledge(entries, catalog, context.policies)
  if (!applied.setup) return null
  const installed = new Set(catalog.loras.map((item) => item.name))
  const tree = installedTree(applied.setup.loras, installed)
  // a model the session sets itself (the user's /config, use_model) is explicit and beats a learned one; learned LoRAs still apply
  const setupModel = session.config?.model ? null : applied.setup.model
  const model = setupModel && catalog.models.some((item) => item.name === setupModel) ? setupModel : null
  // a LoRA policy other than free (the user fixed the LoRAs, or none) keeps the stack as it is
  const lorasFree = loraPolicyOf(turn.get().agent) === 'free'
  const outcome = await changeSetup(context, (effective) => ({ ...effective, model: model ?? effective.model, loras: lorasFree ? tree : effective.loras }), false)
  if (!('fresh' in outcome)) return null
  return `Applied what this session learned (${applied.sources.join(', ')}): ${engineSummary(outcome.fresh)}${lorasFree && treeLabel(tree) ? ` · ${treeLabel(tree)}` : ''}. Pass knowledge false to generate without it.`
}

export { matching, optionLine, plainTags }

/** Applies the model's companion LoRA rule: a strong companion goes first as a base step, at its examples' usual weight (within the LoRA strength bounds), unless already present. */
function withCompanion(tree: LoraStep[], companion: ReturnType<typeof strongCompanion>, strength: { min: number; max: number; default: number }): LoraStep[] {
  if (!companion?.installed) return tree
  if (loraNames(tree).includes(companion.installed)) return tree
  return addBase(tree, companion.installed, Math.min(strength.max, Math.max(strength.min, companion.weight ?? strength.default)), 1)
}

/** Setup changes of one turn, one after another (each reads what the one before saved). */
const changes = new WeakMap<object, Promise<unknown>>()
function serially<T>(context: ToolsetContext, change: () => Promise<T>): Promise<T> {
  const next = (changes.get(context) ?? Promise.resolve()).catch(() => {}).then(change)
  changes.set(context, next)
  return next
}

/** A complete next setup, or why it cannot be made. */
type SetupChange = ResolvedScopeConfig | { error: string }
/** What a setup change came to: an error, nothing to change, or the fresh engine the turn now uses. */
type SetupOutcome = { error: string } | { unchanged: true } | { fresh: ActiveImageInference }

/**
 * Changes the session's own image setup (its scope config) in one step: `change` gets the setup the session resolves to
 * now and returns the next complete setup, or an error. A change of engine is read again as that engine's setup. Only what
 * differs from what the session inherits is saved (ownOverrides), so the rest keeps following its folders and the
 * workspace's presets. The fresh engine becomes this turn's (`chosen`: the agent's own choice, which knowledge never overrides).
 */
function changeSetup(context: ToolsetContext, change: (effective: ResolvedScopeConfig) => SetupChange | Promise<SetupChange>, chosen = true): Promise<SetupOutcome> {
  return serially(context, async (): Promise<SetupOutcome> => {
    const deps = setupDepsOf(context.services)
    if (!deps) return { error: 'The image settings cannot be changed here.' }
    const store = makeBackend(context.services).images
    const scope = { kind: 'session' as const, id: context.ownerId }
    let view = await scopeView(store, scope)
    const next = await change(view.setup.effective)
    if ('error' in next) return { error: next.error }
    if (sameSetup(next, view.setup.effective)) return { unchanged: true }
    if (next.engine !== view.setup.engine) view = await scopeView(store, scope, { engine: next.engine })
    await store.setScopeConfig(scope, ownOverrides(next, view.setup))
    const fresh = await sessionInference(store, context.ownerId, context.docs, deps)
    turnInference(context).set(fresh, chosen)
    return { fresh }
  })
}

/** A LoRA tree with only the steps (and group members) whose LoRAs are installed. */
function installedTree(tree: readonly LoraStep[], installed: ReadonlySet<string>): LoraStep[] {
  return tree.flatMap((step): LoraStep[] => {
    if (step.kind === 'base') return installed.has(step.name) ? [step] : []
    const members = step.members.filter((member) => installed.has(member.name))
    if (members.length > 1) return [{ ...step, members }]
    return members.length ? [{ kind: 'base', name: members[0].name, strength: step.strength === null ? null : Math.round(step.strength * members[0].share * 100) / 100 }] : []
  })
}

/**
 * Moves the session to another engine and saves it. `from` 'preset': the session's own engine-bound choices start over and
 * the workspace's preset for that engine supplies them; 'last': also what the session last used there (its newest image made
 * on that engine, as far as it is still installed). `overlay` is set on top (use_model's model). The fresh engine becomes the turn's.
 */
export function switchEngine(context: ToolsetContext, engine: string, from: 'preset' | 'last', overlay: Partial<ResolvedScopeConfig> = {}): Promise<SetupOutcome> {
  return serially(context, async (): Promise<SetupOutcome> => {
    const deps = setupDepsOf(context.services)
    if (!deps) return { error: 'The image settings cannot be changed here.' }
    const store = makeBackend(context.services).images
    const scope = { kind: 'session' as const, id: context.ownerId }
    const view = await scopeView(store, scope, { engine })
    let last: Partial<ResolvedScopeConfig> = {}
    if (from === 'last') {
      const recorded = await lastSetupOn(store, context.ownerId, engine)
      if (recorded) {
        const catalog = context.services.imageCatalog ? await context.services.imageCatalog(engine).catch(() => null) : null
        last = { ...recorded }
        if (catalog) {
          if (last.model && !catalog.models.some((item) => item.name === last.model)) delete last.model
          if (last.loras) last.loras = installedTree(last.loras, new Set(catalog.loras.map((item) => item.name)))
        }
      }
    }
    const next: ResolvedScopeConfig = { ...view.setup.effective, ...last, ...overlay, engine }
    await store.setScopeConfig(scope, ownOverrides(next, view.setup))
    const fresh = await sessionInference(store, context.ownerId, context.docs, deps)
    turnInference(context).set(fresh, true)
    return { fresh }
  })
}

/**
 * The session's setup resolved again after the library changed under the turn (the scout installed a model, the user
 * downloaded one): a line that had no model of its own runs the new one, and the turn's tools and runs see it. Whether
 * the agent chose its own setup this turn stays as it was.
 */
export function refreshTurnInference(context: ToolsetContext): Promise<ActiveImageInference> {
  forgetSessionInference(context.ownerId)
  return syncTurnInference(context)
}

/**
 * The turn's engine brought up to date with the session's setup as it is now: from RAM (setup-cache.ts) unless an event
 * forgot it (the user's /config, the sessions agent, a preset, the library), so a loop's every image knows its engine
 * without a read. Whether the agent chose its own setup this turn stays as it was.
 */
export function syncTurnInference(context: ToolsetContext): Promise<ActiveImageInference> {
  return serially(context, async () => {
    const turn = turnInference(context)
    const deps = setupDepsOf(context.services)
    if (!deps) return turn.get()
    const before = turn.get()
    const fresh = await sessionInference(makeBackend(context.services).images, context.ownerId, context.docs, deps)
    if (fresh === before) return fresh
    turn.set(fresh, turn.chosen)
    // the user (or the sessions agent) changed the setup under the turn: the activity says so, and the next generate result tells the model
    const was = engineSummary(before)
    const now = engineSummary(fresh)
    if (was !== now) {
      turn.note = `The setup changed outside this conversation since the last image (the user's /config, or the sessions agent): now ${now}. Write the next prompt for this model.`
      context.record({ kind: 'configure', label: `Now on ${now}`, status: 'done', detail: `was ${was}`, imageId: null })
    }
    return fresh
  })
}

/** Empties the LoRA tree of the session's setup (a learning loop started with loras "clear"); null when it cannot be changed. */
export async function clearLoraTree(context: ToolsetContext): Promise<ActiveImageInference | null> {
  const outcome = await changeSetup(context, (effective) => ({ ...effective, loras: [] }))
  if ('error' in outcome) return null
  return 'fresh' in outcome ? outcome.fresh : turnInference(context).get()
}

/** Sets the session's LoRA tree (a LoRA search's winner); null when the image settings cannot be changed here. */
export async function setLoraTree(context: ToolsetContext, tree: LoraStep[]): Promise<ActiveImageInference | null> {
  const outcome = await changeSetup(context, (effective) => ({ ...effective, loras: tree }))
  if ('error' in outcome) return null
  return 'fresh' in outcome ? outcome.fresh : turnInference(context).get()
}

/** What a setup tool says when the user asked to keep the setup. */
const SETUP_KEPT = 'Nothing changed: the user asked to keep the current model, LoRAs and engine for this request. Improve the image through the prompt instead.'

/** Whether the user asked to keep the setup (model, LoRAs, engine): in this request's words, or for the running task. */
async function setupKept(context: ToolsetContext): Promise<boolean> {
  if (wantsSetupKept(context.request)) return true
  return taskKeepsSetup((await makeBackend(context.services).images.get(context.ownerId))?.task)
}

export function registerEngineTools(context: ToolsetContext, describe: (tool: string, values?: Record<string, TemplateValue>) => string) {
  const services = context.services
  const registry = engineRegistry(context.catalog)
  const engines = registry.image
  const plain = plainTags(registry)
  const turn = turnInference(context)
  const limit = context.policies.images.listModels
  const experimental = context.policies.images.loras.experimental

  useConfiguredTool(context, 'image-session', defineTool({
    name: 'models',
    description: describe('models', { engine: turnEngine(context, turn.get()).label }),
    input: v.strictObject({
      query: v.optional(v.pipe(v.string(), v.maxLength(context.policies.validation.queryChars)), ''),
      detail: v.optional(v.pipe(v.string(), v.maxLength(context.policies.validation.pathChars))),
      engine: v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(80))),
    }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const active = turn.get()
      const asked = data.engine ? findEngine(engines, data.engine) : null
      if (data.engine && !asked) return { output: { ok: false, error: `No image engine matches "${data.engine}". Engines: ${engines.map((item) => `${item.id} (${item.short})`).join(', ')}.` } }
      const engineItem = asked ?? engines.find((item) => item.id === active.engine)
      if (!engineItem) return { output: { ok: false, error: `${active.engine} is not an image engine.` } }
      if (data.detail) {
        const catalog = services.imageCatalog ? await services.imageCatalog(engineItem.id) : null
        const option = [...(catalog?.models ?? []), ...(catalog?.loras ?? [])].find((item) => item.name === data.detail || item.title === data.detail)
        if (!option?.id) return { output: { ok: false, error: `No installed model or LoRA named "${data.detail}" was found.` } }
        // the whole page Weightroom kept: text, facts, example prompts, and the LoRAs its examples were made with
        const found = await modelDocsFor(weightroom(), option.id, context.policies.models)
        if (!found) return { output: { ok: false, error: `The model page of ${option.title} could not be read from the model library.` } }
        const docs = found.docs
        context.record({ kind: 'research', label: `Read the model page of ${docs.title}`, status: 'done', detail: docs.url, imageId: null })
        // the companion and example LoRAs are LoRA suggestions: none under the none policy
        const loraChoices = loraPolicyOf(active.agent) !== 'none'
        const companions = loraChoices ? companionLoras(docs, catalog?.loras ?? []) : []
        const scout = context.tools.has('scout_models')
        const companion = loraChoices ? strongCompanion(docs, catalog?.loras ?? [], context.policies.images.loras) : null
        const examples = docs.examples.slice(0, context.policies.models.pageExamples)
        return { output: {
          title: docs.title, url: docs.url, creator: docs.creator, base_model: docs.baseModel, family: docs.family, trigger_words: docs.triggerWords, tags: docs.tags,
          text: docs.text || '(the page has no text)',
          examples: examples.map((example) => ({ prompt: example.prompt, negative: example.negative, settings: example.settings ?? null, ...(example.loras ? { loras: example.loras } : {}) })),
          ...(docs.examples.length > examples.length ? { more_examples: docs.examples.length - examples.length } : {}),
          ...(companions.length ? { example_loras: companions.map((item) => ({
            name: item.name, used_in: `${item.count} of ${item.of}`, weight: item.weight, installed: item.installed,
            // one that is not installed comes with the scout task that gets it
            ...(!item.installed && scout ? { scout_task: scoutTaskFor(item.name, turnEngine(context, active).label, { title: docs.title, docs }) } : {}),
          })) } : {}),
          ...(companion ? { companion: `${companion.name}: its examples nearly always use it${companion.installed ? '; use_model puts it first in the tree' : scout ? '; not installed: scout_models with its scout_task (example_loras) gets it' : '; not installed'}` } : {}),
        } }
      }
      const prompting = enginePrompting(context.docs.prompting, engineItem.id)
      let catalog: ImageModelCatalog | null = null
      let problem: string | null = null
      try { catalog = services.imageCatalog ? await services.imageCatalog(engineItem.id) : null } catch (error) {
        problem = `The model library could not be read: ${error instanceof Error ? error.message : String(error)}`
      }
      const inUse = catalog?.models.find((item) => item.name === active.model.name) ?? null
      const models = catalog ? matching(catalog.models, data.query) : []
      // the LoRAs of the model's own family first
      // LoRAs are off for this agent under none: its listing names no LoRA
      const loraChoices = loraPolicyOf(active.agent) !== 'none'
      const loras = catalog && loraChoices ? matching(sortLoras(inUse, catalog.loras), data.query) : []
      return { output: {
        in_use: { engine: active.engine, model: active.model.name, loras: treeLabel(active.loraTree), steps: active.steps, summary: engineSummary(active), preset: active.preset.label },
        engines: [{
          id: engineItem.id, label: engineItem.label, description: prompting.description,
          negative_prompt: engineItem.guidance, edits: engineItem.editing.mode === 'instruction' ? 'by instruction' : 'img2img redraw',
          ...(engineItem.model.required ? {} : { default_model: catalog?.defaultModel ?? 'the workflow\'s own' }),
          presets: prompting.presets.map((preset) => ({ id: preset.id, label: preset.label, families: preset.families, style: preset.style, ...(typeof preset.sampling.steps === 'number' ? { steps: preset.sampling.steps } : {}) })),
          models: models.slice(0, limit).map((option) => optionLine(option, plain, { preset: presetFor(prompting.presets, option.lineage).label })),
          ...(models.length > limit ? { more_models: models.length - limit } : {}),
          ...(loraChoices ? { loras: loras.slice(0, limit).map((option) => optionLine(option, plain, { ...(option.triggerWords.length ? { trigger_words: option.triggerWords } : {}) })) } : {}),
          ...(loras.length > limit ? { more_loras: loras.length - limit } : {}),
          ...(catalog?.vaes.length ? { vaes: catalog.vaes.slice(0, limit).map((option) => option.name) } : {}),
          ...(data.query && catalog ? { matching: data.query, installed_models: catalog.models.length, installed_loras: catalog.loras.length } : {}),
          ...(catalog ? {} : { unavailable: 'The model library could not be read for this engine.' }),
          ...(problem ? { problem } : catalog?.error ? { problem: catalog.error } : {}),
        }],
      } }
    }),
  }))

  if (!setupDepsOf(services) || !services.imageCatalog) return

  const strength = context.policies.validation.loraStrength
  const loraName = v.pipe(v.string(), v.minLength(1), v.maxLength(context.policies.validation.pathChars))
  const strengthValue = v.optional(v.pipe(v.number(), v.finite(), v.minValue(strength.min), v.maxValue(strength.max)))
  const clampStrength = (value: number) => Math.min(strength.max, Math.max(strength.min, value))
  /** An omitted strength is stored as null: the step follows the LoRA's page recommendation (clamped to the policy), else the policy default; `note` says which, for the result. */
  const strengthFor = (asked: number | undefined, options: readonly ({ strength?: { recommended: number | null } | null } | undefined)[]): { value: number | null; note?: string } => {
    if (asked !== undefined) return { value: asked }
    const recommended = options.map((option) => option?.strength?.recommended).filter((value): value is number => typeof value === 'number' && Number.isFinite(value))
    if (recommended.length) { const value = clampStrength(Math.round(Math.min(...recommended) * 100) / 100); return { value: null, note: `following its page, at ${value}` } }
    return { value: null, note: `following the default, ${clampStrength(strength.default)}` }
  }
  const position = v.optional(v.pipe(v.number(), v.integer(), v.minValue(1)))

  const catalogOf = (engineId: string): Promise<ImageModelCatalog> => services.imageCatalog!(engineId)

  /**
   * A LoRA-tree change of the session's setup, checked against the installed LoRAs of its engine. Returns the fresh engine
   * (or the unchanged one) on success.
   */
  const withTree = async (what: string, change: (tree: LoraStep[]) => LoraStep[]): Promise<{ error?: string; fresh?: ActiveImageInference }> => {
    const refused = loraPolicyProblem(turn.get().agent, what)
    if (refused) return { error: refused }
    if (await setupKept(context)) return { error: SETUP_KEPT }
    const outcome = await changeSetup(context, async (effective): Promise<ResolvedScopeConfig | { error: string }> => {
      const engine = effective.engine
      const catalog = await catalogOf(engine)
      if (!catalog) return { error: `The model library could not be read for ${engine}.` }
      let loras: LoraStep[]
      try {
        loras = change(effective.loras)
      } catch (error) {
        return { error: error instanceof Error ? error.message : String(error) }
      }
      for (const name of flattenLoras(loras).map((entry) => entry.name)) {
        // the catalog lists only what the NSFW setting shows: a hidden LoRA is said to be hidden, not missing
        if ((catalog.blocked ?? []).some((option) => option.name === name)) return { error: `${name} is hidden by this workspace's NSFW setting.` }
        if (!catalog.loras.some((option) => option.name === name)) return { error: notInstalled(context, engine, name, turn.get()) }
      }
      return { ...effective, loras }
    })
    if ('error' in outcome) return { error: outcome.error }
    return { fresh: 'fresh' in outcome ? outcome.fresh : turn.get() }
  }

  const treeReply = (fresh: ActiveImageInference) => ({
    ok: true, loras: treeLabel(fresh.loraTree), stack_label: treeLabel(fresh.loraTree),
    ...(fresh.loras.length > experimental ? { warning: `${fresh.loras.length} LoRAs stacked: more than ${experimental} is experimental. Stacked LoRAs add up, so images tend to overcook; keep each strength low and remove the one that adds least if results get worse.` } : {}),
  })


  /** What a setup switch says: the engine and model now in use. */
  const switched = (fresh: ActiveImageInference, other: boolean) => {
    const now = turnEngine(context, fresh)
    const title = fresh.model.title || fresh.model.name || 'the engine\'s own model'
    return { ok: true, now: engineSummary(fresh), engine: now.label, model: fresh.model.name, loras: treeLabel(fresh.loraTree), brief: `Switched to ${other ? `${now.short} · ` : ''}${title}.` }
  }

  useConfiguredTool(context, 'image-session', defineTool({
    name: 'use_model',
    description: describe('use_model'),
    input: v.strictObject({ model: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(context.policies.validation.pathChars)) }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const current = turn.get()
      const currentEngine = turnEngine(context, current)
      const catalog = await catalogOf(current.engine).catch(() => null)
      if (!catalog) return { output: { ok: false, error: `The model library could not be read for ${currentEngine.label}.` } }
      const wanted = data.model.trim()
      // a checkpoint is chosen by its installed name or its title; a LoRA is never a model, and the error says so
      const name = installedNamed(catalog.models, wanted) ?? (installedNamed(catalog.loras, wanted) ? null : closestInstalled(catalog.models, wanted))
      const option = name ? catalog.models.find((item) => item.name === name) : undefined
      if (!name || !option) {
        const lora = installedNamed(catalog.loras, wanted)
        if (lora) return { output: { ok: false, error: `${lora} is a LoRA, not a model. Use add_base_lora for it; use_model takes an installed checkpoint of ${currentEngine.label}.` } }
        // not on this engine: the model of another installed engine switches the session to it
        for (const other of engines.filter((item) => item.id !== current.engine)) {
          const found = await catalogOf(other.id).then((items) => {
            const hit = closestInstalled(items.models, wanted)
            return hit ? items.models.find((item) => item.name === hit) ?? null : null
          }).catch(() => null)
          if (!found) continue
          if (await setupKept(context)) return { output: { ok: false, error: SETUP_KEPT } }
          const outcome = await switchEngine(context, other.id, 'preset', { model: found.name })
          if ('error' in outcome) return { output: { ok: false, error: outcome.error } }
          return { output: switched('fresh' in outcome ? outcome.fresh : turn.get(), true) }
        }
        return { output: { ok: false, error: `No installed model named "${wanted}" on any image engine. The models tool lists the installed models and LoRAs (pass engine for another engine); use_model takes a model.` } }
      }
      const outcome = await changeSetup(context, (effective) => ({ ...effective, model: option.name }))
      if ('error' in outcome) return { output: { ok: false, error: outcome.error } }
      const fresh = 'fresh' in outcome ? outcome.fresh : turn.get()
      return { output: { ok: true, now: engineSummary(fresh), engine: turnEngine(context, fresh).label, model: option.name, loras: treeLabel(fresh.loraTree), brief: `Switched to ${option.title || option.name}.` } }
    }),
  }))

  useConfiguredTool(context, 'image-session', defineTool({
    name: 'use_engine',
    description: describe('use_engine'),
    input: v.strictObject({
      engine: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(80)),
      from: v.optional(v.picklist(['preset', 'last']), 'preset'),
      model: v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(context.policies.validation.pathChars))),
    }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const target = findEngine(engines, data.engine)
      if (!target) return { output: { ok: false, error: `No image engine matches "${data.engine}". Engines: ${engines.map((item) => `${item.id} (${item.short})`).join(', ')}. A model name goes to use_model.` } }
      if (await setupKept(context)) return { output: { ok: false, error: SETUP_KEPT } }
      let model: string | undefined
      if (data.model) {
        const catalog = await catalogOf(target.id).catch(() => null)
        const name = catalog ? installedNamed(catalog.models, data.model) : null
        if (!name) return { output: { ok: false, error: `No installed model named "${data.model}" on ${target.label}. The models tool (engine ${target.id}) lists them.` } }
        model = name
      }
      const outcome = await switchEngine(context, target.id, data.from, model ? { model } : {})
      if ('error' in outcome) return { output: { ok: false, error: outcome.error } }
      return { output: switched('fresh' in outcome ? outcome.fresh : turn.get(), true) }
    }),
  }))

  useConfiguredTool(context, 'image-session', defineTool({
    name: 'add_base_lora',
    description: describe('add_base_lora'),
    input: v.strictObject({ name: loraName, strength: strengthValue, position }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const catalog = await catalogOf(turn.get().engine).catch(() => null)
      const resolved = catalog ? installedNamed(catalog.loras, data.name) ?? data.name : data.name
      const used = strengthFor(data.strength, [catalog?.loras.find((option) => option.name === resolved)])
      const result = await withTree('add_base_lora', (tree) => addBase(tree, resolved, used.value, data.position))
      if (result.error) return { output: { ok: false, error: result.error } }
      return { output: { ...treeReply(result.fresh!), ...(used.note ? { strength: `Added ${resolved} ${used.note}.` } : {}) } }
    }),
  }))

  useConfiguredTool(context, 'image-session', defineTool({
    name: 'add_lora_group',
    description: describe('add_lora_group'),
    input: v.strictObject({ names: v.pipe(v.string(), v.minLength(1), v.maxLength(context.policies.validation.labelChars)), shares: v.optional(v.pipe(v.string(), v.maxLength(context.policies.validation.labelChars)), ''), strength: strengthValue, position }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const catalog = await catalogOf(turn.get().engine).catch(() => null)
      const names = data.names.split(',').map((item) => item.trim()).filter(Boolean).map((name) => catalog ? installedNamed(catalog.loras, name) ?? name : name)
      if (names.length < 2) return { output: { ok: false, error: 'A group needs at least two LoRA names, comma-separated.' } }
      const shares = parseShares(data.shares, names.length)
      const members = names.map((name, index) => ({ name, share: shares[index]! }))
      const used = strengthFor(data.strength, names.map((name) => catalog?.loras.find((option) => option.name === name)))
      const result = await withTree('add_lora_group', (tree) => addGroup(tree, members, used.value, data.position))
      if (result.error) return { output: { ok: false, error: result.error } }
      return { output: { ...treeReply(result.fresh!), ...(used.note ? { strength: `Added the group ${used.note}.` } : {}) } }
    }),
  }))

  useConfiguredTool(context, 'image-session', defineTool({
    name: 'set_lora_step',
    description: describe('set_lora_step'),
    input: v.strictObject({
      position: v.pipe(v.number(), v.integer(), v.minValue(1)),
      strength: v.optional(v.pipe(v.number(), v.finite(), v.minValue(strength.min), v.maxValue(strength.max))),
      shares: v.optional(v.pipe(v.string(), v.maxLength(context.policies.validation.labelChars))),
    }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const result = await withTree('set_lora_step', (tree) => {
        const target = tree[data.position - 1]
        const shares = data.shares !== undefined && target?.kind === 'group' ? parseShares(data.shares, target.members.length) : undefined
        return setStep(tree, data.position, { strength: data.strength, shares })
      })
      if (result.error) return { output: { ok: false, error: result.error } }
      return { output: treeReply(result.fresh!) }
    }),
  }))

  useConfiguredTool(context, 'image-session', defineTool({
    name: 'remove_lora',
    description: describe('remove_lora'),
    input: v.strictObject({ name: v.optional(loraName), position: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))) }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      if (!data.name && data.position === undefined) return { output: { ok: false, error: 'Pass name or position.' } }
      const result = await withTree('remove_lora', (tree) => removeLora(tree, { name: data.name, position: data.position }))
      if (result.error) return { output: { ok: false, error: result.error } }
      return { output: treeReply(result.fresh!) }
    }),
  }))

  useConfiguredTool(context, 'image-session', defineTool({
    name: 'clear_loras',
    description: describe('clear_loras'),
    input: v.strictObject({}),
    run: ({ toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const result = await withTree('clear_loras', () => [])
      if (result.error) return { output: { ok: false, error: result.error } }
      return { output: treeReply(result.fresh!) }
    }),
  }))
}
