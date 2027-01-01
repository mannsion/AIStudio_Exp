import type { ModelSampling, SamplingSource, StepSchedule } from '../../../../../infrastructure/weightroom/packages/core/src/sampling'
import type { ActiveImageEngine, ActiveLora } from './config'
import { presetSteps } from './config'
import { COMFY_SAMPLER_NAMES, COMFY_SCHEDULERS } from '../picture-setup/fields'

/**
 * The sampling recipe a run uses (steps, sampler, cfg and the step schedule) and where it came from. Highest wins, per field:
 * the run's own steps (the agent's, per image), /config (Steps, Sampler, Scheduler, Cfg), a LoRA in the stack that fixes its
 * own recipe (a turbo LoRA), the recipe of the first other LoRA that has one (only on a model that is not a few-step or
 * distilled one: recipe steps of 10 or fewer, `leads`, or a fixed `loraStrength`), the model's own recipe (Weightroom), the engine preset, the owner's own Steps setting (a hero's), the engine
 * workflow's default, and last an image session's engine-agnostic default. Every workflow of a choice takes it (src/lib/image-inference/plan.ts):
 * one that declares `sigmas` plans its exact step schedule from it and needs one (`recipeKind` 'sigmas'); one with a named
 * scheduler (SDXL, FLUX.1 [dev], Krea 2) takes its steps, sampler, cfg and scheduler and runs on the preset and the workflow's
 * own defaults where it has none ('scheduler'). An SDXL checkpoint whose family fixes its sampling takes those rules on top
 * (`familyOf`): the 'v-prediction' basis is its own default steps.
 */
export type RecipeBasis = 'agent' | 'config' | 'turbo-lora' | 'lora' | 'model' | 'preset' | 'default' | 'workflow' | 'session' | 'v-prediction'

/**
 * The step counts a run's owner adds to the chain: `steps`, the run's own; `defaultSteps`, an owner's own Steps setting
 * the user sees and sets (a hero's), which comes before the engine's default; `fallbackSteps`, an engine-agnostic default
 * (an image session's), used only when the engine workflow declares no steps of its own.
 */
export type StepSources = { steps?: number; defaultSteps?: number; fallbackSteps?: number }

export type ResolvedRecipe = {
  steps: number | null
  cfg: number | null
  sampler: string | null
  schedule: StepSchedule | null
  /**
   * A named ComfyUI scheduler the run must use instead of the planned schedule: set when /config sets one, or when the
   * winning recipe's schedule is a named scheduler (`schedule` says the same); null when the schedule is a step pattern or none.
   */
  scheduler: string | null
  /** The negative prompt to use: /config's, else the first LoRA's own (Weightroom), else the model's, else none. */
  negative: string | null
  /** Plain sentences about LoRAs and models whose recipe is not what runs (see `recipeWarnings`). */
  warnings: string[]
  basis: RecipeBasis
  /** The basis in plain words, for the guide and /config. */
  basisLabel: string
  sources: SamplingSource[]
  /**
   * The LoRA of the stack that leads the recipe (a turbo or other distillation LoRA: Weightroom's `leads`, or a fixed
   * `loraStrength`), and the strength it must run at (null: the one chosen).
   */
  turbo: { name: string; strength: number | null } | null
  /** ModelSamplingSD3's shift for a flow-matching SDXL checkpoint (`sd3_shift`); null for none. */
  shift: number | null
  /** RescaleCFG's multiplier for a v-prediction SDXL checkpoint (`rescale_cfg`); null for none. */
  rescale: number | null
  /**
   * A v-prediction checkpoint whose header lacks the keys, as Weightroom's record says: ModelSamplingDiscrete sets
   * v-prediction and zero terminal SNR (`v_prediction`, `zsnr`). Null where ComfyUI reads the keys itself, or nothing says.
   */
  discrete: { zsnr: boolean } | null
  /** The family rule the recipe applied, in plain words for the recorded basis (`recipe_basis`); null for none. */
  rules: string | null
}

const text = (value: unknown): string | null => typeof value === 'string' && value ? value : null

/**
 * A recipe's sampler and named scheduler only when ComfyUI has them: Weightroom's recipes come from model pages and its assistant
 * ("euler_simple", "flow_match", a diffusers class), and ComfyUI refuses the whole run over one unknown name. An unknown one says
 * nothing, so the next level (another recipe, the preset, the workflow) decides.
 */
const knownSampler = (value: string | null | undefined): string | null => value && COMFY_SAMPLER_NAMES.has(value) ? value : null
const knownSchedule = (schedule: StepSchedule | null | undefined): StepSchedule | null =>
  !schedule ? null : schedule.kind === 'scheduler' && !COMFY_SCHEDULERS.includes(schedule.scheduler) ? null : schedule
const num = (value: unknown): number | null => typeof value === 'number' && Number.isFinite(value) ? value : null

/**
 * How a workflow of this choice takes the recipe: `sigmas` (it declares a `sigmas` parameter, plans the exact step schedule and
 * fails without a recipe) or `scheduler` (a named-scheduler workflow: it declares `scheduler` and the recipe sets what it has, the
 * preset and the workflow's defaults standing for the rest); null for a workflow with neither (the run keeps its own path).
 */
export type RecipeKind = 'sigmas' | 'scheduler'

export function recipeKind(active: Pick<ActiveImageEngine, 'sigmaWorkflows' | 'schedulerWorkflows'>, workflow: string): RecipeKind | null {
  return active.sigmaWorkflows?.includes(workflow) ? 'sigmas' : active.schedulerWorkflows?.includes(workflow) ? 'scheduler' : null
}

/** What the recipe needs of an engine choice (the /config dialog has no more than this before a run is planned). */
export type RecipeInput = Pick<ActiveImageEngine, 'modelSampling' | 'configSteps' | 'preset' | 'sampling' | 'profile' | 'workflowSteps'> & {
  /** The user's /config values for the run's sampling; null or absent: not set. */
  configSampler?: string | null
  configScheduler?: string | null
  configCfg?: number | null
  configNegative?: string | null
  loras: readonly (Pick<ActiveLora, 'name' | 'title' | 'sampling' | 'profile'> & { negativePrompt?: string | null })[]
  /** The engine's id and the checkpoint's prediction facts (`ActiveImageEngine`): what the SDXL family rules read; absent for none. */
  engine?: string
  model?: Pick<ActiveImageEngine['model'], 'prediction' | 'zsnr' | 'predictionFrom' | 'predictionKeys'> & { name?: string | null; title?: string | null; negativePrompt?: string | null }
}

/**
 * The SDXL checkpoints whose family fixes part of their sampling (the agent docs' noobai.md and
 * bigasp.md Rules). A v-prediction checkpoint (NoobAI-XL v-pred) samples with Euler (its card: other samplers do not work),
 * RescaleCFG 0.2 (Civitai 833294), 30 steps where neither the run, /config, its recipe nor its preset says (its card: 28–35),
 * and cfg held to 4–5 where its recipe gives none. A flow-matching checkpoint (bigASP v2.5: a Weightroom recipe whose flow
 * schedule has a constant shift) samples with Euler under ModelSamplingSD3 with that shift, on Beta with shift 1 and Normal with
 * shift 3–6 (its card), and cfg held to 3–6 where its recipe gives none. A flow schedule is linear in time, which the linear
 * schedulers reproduce. A recipe's own steps, cfg and LoRA rules still come first where they are set.
 */
const V_PREDICTION_STEPS = 30
const V_PREDICTION_RESCALE = 0.2
const V_PREDICTION_CFG: [number, number] = [4, 5]
const FLOW_CFG: [number, number] = [3, 6]

type FamilyRules =
  | { kind: 'v-prediction'; guessed: boolean; zsnr: boolean; keysMissing: boolean }
  | { kind: 'flow'; shift: number }

/** The family rules of an SDXL checkpoint (null for any other engine or checkpoint): see above. */
function familyOf(active: RecipeInput): FamilyRules | null {
  if (active.engine !== 'sdxl') return null
  const facts = active.model
  if (facts?.prediction === 'v') {
    return {
      kind: 'v-prediction',
      guessed: facts.predictionFrom !== 'record',
      zsnr: facts.zsnr === true,
      keysMissing: facts.predictionFrom === 'record' && facts.predictionKeys === false,
    }
  }
  const schedule = active.modelSampling?.schedule
  if (schedule?.kind === 'flow' && !schedule.nodes && schedule.shift.kind === 'constant') {
    // ModelSamplingSD3's shift is e^mu (the recipe's constant shift, read back from the example graph's shift node)
    const shift = Math.round(Math.exp(schedule.shift.mu) * 10000) / 10000
    if (shift > 0) return { kind: 'flow', shift }
  }
  return null
}

/** The named scheduler a family's Euler runs on: a flow schedule's pairing (Beta with shift 1, Normal with 3–6), else Normal. */
function scheduleOf(family: FamilyRules): string {
  return family.kind === 'flow' && family.shift === 1 ? 'beta' : 'normal'
}

/** A family rule in plain words, for the recorded basis. */
function rulesOf(family: FamilyRules): string {
  if (family.kind === 'flow') return `Euler on a ${scheduleOf(family)} schedule, ModelSamplingSD3 shift ${family.shift} for flow matching`
  const notes = [family.guessed ? 'guessed from the name' : null, family.zsnr ? 'zero terminal SNR' : null].filter((note): note is string => note !== null)
  return `Euler on a normal schedule, RescaleCFG ${V_PREDICTION_RESCALE} for v-prediction${notes.length ? ` (${notes.join(', ')})` : ''}`
}

const clampTo = (value: number, [low, high]: [number, number]) => Math.min(high, Math.max(low, value))

/** The recipe in effect for this engine choice; `own` is the run's own steps and its owner's defaults (StepSources). */
export function resolveRecipe(active: RecipeInput, own: StepSources = {}): ResolvedRecipe {
  const turbo = active.loras.find((lora) => lora.sampling?.loraStrength != null || lora.sampling?.leads) ?? null
  const turboRecipe = turbo?.sampling ?? null
  const model = active.modelSampling ?? null
  // a few-step or distilled model keeps its own recipe: another LoRA's many-step recipe would break it
  const fewStep = (model?.steps != null && model.steps <= 10) || model?.leads === true || model?.loraStrength != null
  const loraEntry = turbo || fewStep ? null : active.loras.find((lora) => hasRecipe(lora.sampling)) ?? null
  const loraRecipe = loraEntry?.sampling ?? null
  const leads = [turboRecipe, loraRecipe, model].filter((recipe): recipe is ModelSampling => recipe !== null)
  const first = <T>(pick: (recipe: ModelSampling) => T | null | undefined): T | null => {
    for (const recipe of leads) {
      const value = pick(recipe)
      if (value != null) return value
    }
    return null
  }
  const family = familyOf(active)
  const vPrediction = family?.kind === 'v-prediction'
  const presetStepCount = presetSteps(active.preset)
  const configSteps = active.configSteps ?? null
  const configSampler = text(active.configSampler)
  const configScheduler = text(active.configScheduler)
  const configCfg = num(active.configCfg)
  const workflowSteps = active.workflowSteps ?? null
  const modelSteps = first((recipe) => recipe.steps)
  // a v-prediction checkpoint's own default steps stand where the workflow's would
  const engineSteps = vPrediction ? V_PREDICTION_STEPS : workflowSteps
  const steps = own.steps ?? configSteps ?? modelSteps ?? presetStepCount ?? own.defaultSteps ?? engineSteps ?? own.fallbackSteps ?? null
  const basis: RecipeBasis = own.steps != null ? 'agent'
    : configSteps != null ? 'config'
    : turboRecipe ? 'turbo-lora'
    : loraRecipe && loraRecipe.steps != null ? 'lora'
    : model && (!vPrediction || modelSteps != null) ? 'model'
    : presetStepCount != null ? 'preset'
    : own.defaultSteps != null ? 'default'
    : vPrediction ? 'v-prediction'
    : workflowSteps != null || own.fallbackSteps == null ? 'workflow'
    : 'session'
  const basisLabel = basis === 'agent' ? 'the steps asked for this image'
    : basis === 'config' ? 'the Steps set in /config'
    : basis === 'turbo-lora' ? `the ${turbo!.title ?? turbo!.name} LoRA`
    : basis === 'lora' ? `the ${loraEntry!.title ?? loraEntry!.name} LoRA`
    : basis === 'model' ? model!.basis.charAt(0).toLowerCase() + model!.basis.slice(1)
    : basis === 'preset' ? 'the engine preset'
    : basis === 'default' ? 'the Steps setting'
    : basis === 'session' ? 'the session default'
    : basis === 'v-prediction' ? 'the v-prediction default'
    : 'the workflow defaults'
  const presetCfg = num(active.sampling.cfg)
  // a family's own cfg range holds the preset's cfg where its recipe gives none (a v-prediction 4–5, a flow-matching 3–6)
  const range = family?.kind === 'v-prediction' ? V_PREDICTION_CFG : family?.kind === 'flow' ? FLOW_CFG : null
  const cfg = configCfg ?? first((recipe) => recipe.cfg) ?? (range ? clampTo(presetCfg ?? 4.5, range) : presetCfg)
  const leader = turboRecipe ?? loraRecipe ?? model
  // a family's Euler and schedule hold; otherwise /config's scheduler comes first, then the winning recipe's schedule
  const schedule: StepSchedule | null = family ? { kind: 'scheduler', scheduler: scheduleOf(family) }
    : configScheduler ? { kind: 'scheduler', scheduler: configScheduler }
    : first((recipe) => knownSchedule(recipe.schedule))
  const sampler = family ? 'euler' : configSampler ?? first((recipe) => knownSampler(recipe.sampler)) ?? text(active.sampling.sampler)
  const scheduler = schedule?.kind === 'scheduler' ? schedule.scheduler : null
  const warnings = recipeWarnings({
    run: { steps, cfg, sampler, scheduler, patterned: schedule !== null && schedule.kind !== 'scheduler' },
    loras: active.loras.map((lora) => ({ title: lora.title ?? lora.name, sampling: lora.sampling ?? null })),
    modelTitle: active.model?.title ?? active.model?.name ?? null,
    fewStep: fewStep || turbo !== null,
    fewStepModel: fewStep,
    why: (field) => field === 'steps' && own.steps != null ? 'the steps asked for this image'
      : (field === 'steps' && configSteps != null) || (field === 'sampler' && configSampler) || (field === 'scheduler' && configScheduler) || (field === 'cfg' && configCfg != null) ? 'your /config'
      : family && (field === 'sampler' || field === 'scheduler') ? 'the checkpoint family\'s rules'
      : basisLabel,
  })
  return {
    steps,
    cfg,
    // a flow-matching or v-prediction checkpoint runs Euler on its family's schedule, whatever its recipe or preset names
    sampler,
    schedule,
    scheduler,
    negative: text(active.configNegative) ?? active.loras.map((lora) => text(lora.negativePrompt)).find((value) => value !== null) ?? text(active.model?.negativePrompt) ?? null,
    warnings,
    basis, basisLabel,
    sources: leader?.sources ?? [],
    turbo: turbo ? { name: turbo.name, strength: turboRecipe!.loraStrength ?? null } : null,
    shift: family?.kind === 'flow' ? family.shift : null,
    rescale: vPrediction ? V_PREDICTION_RESCALE : null,
    discrete: family?.kind === 'v-prediction' && family.keysMissing ? { zsnr: family.zsnr } : null,
    rules: family ? rulesOf(family) : null,
  }
}

const hasRecipe = (recipe: ModelSampling | null | undefined): recipe is ModelSampling =>
  !!recipe && (recipe.steps != null || recipe.sampler != null || recipe.cfg != null || recipe.schedule != null)

const askedScheduler = (recipe: ModelSampling): string | null => recipe.schedule?.kind === 'scheduler' ? recipe.schedule.scheduler : null

/** A recipe in plain words: "er_sde, beta, 20 steps, cfg 4" (what it sets). */
function recipeWords(recipe: { sampler?: string | null; scheduler?: string | null; steps?: number | null; cfg?: number | null; patterned?: boolean }): string {
  return [
    recipe.sampler,
    recipe.scheduler ?? (recipe.patterned ? 'its own step schedule' : null),
    recipe.steps != null ? `${recipe.steps} step${recipe.steps === 1 ? '' : 's'}` : null,
    recipe.cfg != null ? `cfg ${recipe.cfg}` : null,
  ].filter((part): part is string => !!part).join(', ')
}

/** The fields in which two recipes disagree: a different sampler or scheduler, steps outside 25%, cfg more than 1 apart. */
function differences(
  a: { sampler?: string | null; scheduler?: string | null; steps?: number | null; cfg?: number | null },
  b: { sampler?: string | null; scheduler?: string | null; steps?: number | null; cfg?: number | null },
): ('sampler' | 'scheduler' | 'steps' | 'cfg')[] {
  const out: ('sampler' | 'scheduler' | 'steps' | 'cfg')[] = []
  if (a.sampler && b.sampler && a.sampler !== b.sampler) out.push('sampler')
  if (a.scheduler && b.scheduler && a.scheduler !== b.scheduler) out.push('scheduler')
  if (a.steps != null && b.steps != null && Math.abs(a.steps - b.steps) > 0.25 * b.steps) out.push('steps')
  if (a.cfg != null && b.cfg != null && Math.abs(a.cfg - b.cfg) > 1) out.push('cfg')
  return out
}

/**
 * Plain sentences about a stack whose recipes do not agree with what runs: each LoRA whose recipe differs (with why the run
 * does what it does), a few-step model next to a LoRA that wants many steps, two LoRAs that disagree, and cfg above 1 on a
 * distilled model. `why` names the source of a field of the run (/config, the model's recipe...).
 */
export function recipeWarnings(args: {
  run: { steps: number | null; cfg: number | null; sampler: string | null; scheduler: string | null; patterned?: boolean }
  loras: readonly { title: string; sampling: ModelSampling | null }[]
  modelTitle: string | null
  /** The run is a few-step one (a few-step or distilled model, or a turbo LoRA). */
  fewStep: boolean
  /** The model itself is a few-step or distilled one. */
  fewStepModel: boolean
  why: (field: 'steps' | 'sampler' | 'scheduler' | 'cfg') => string
}): string[] {
  const { run } = args
  const out: string[] = []
  const withRecipe = args.loras.filter((lora) => hasRecipe(lora.sampling))
  const modelName = args.modelTitle ?? 'The model'
  const runWords = recipeWords(run)
  for (const lora of withRecipe) {
    const recipe = lora.sampling!
    const asks = { sampler: recipe.sampler, scheduler: askedScheduler(recipe), steps: recipe.steps, cfg: recipe.cfg }
    const fields = differences(asks, run)
    if (!fields.length) continue
    if (args.fewStepModel && fields.includes('steps') && (asks.steps ?? 0) > 10) {
      out.push(`${modelName} is a few-step model and ${lora.title} asks for ${asks.steps} steps; this run keeps ${run.steps} (${args.why('steps')}).`)
      continue
    }
    const why = [...new Set(fields.map(args.why))].join(' and ')
    out.push(`${lora.title} asks for ${recipeWords(asks)}; this run uses ${runWords} (${why}).`)
  }
  for (let i = 0; i < withRecipe.length; i++) {
    for (let k = i + 1; k < withRecipe.length; k++) {
      const a = withRecipe[i], b = withRecipe[k]
      const ra = { sampler: a.sampling!.sampler, scheduler: askedScheduler(a.sampling!), steps: a.sampling!.steps, cfg: a.sampling!.cfg }
      const rb = { sampler: b.sampling!.sampler, scheduler: askedScheduler(b.sampling!), steps: b.sampling!.steps, cfg: b.sampling!.cfg }
      if (differences(ra, rb).length) out.push(`${a.title} (${recipeWords(ra)}) and ${b.title} (${recipeWords(rb)}) ask for different sampling; only one can run.`)
    }
  }
  if (args.fewStep && run.cfg != null && run.cfg > 1) out.push(`${args.fewStepModel ? modelName : 'A turbo LoRA in the stack'} is distilled and runs at cfg 1; this run uses cfg ${run.cfg} (${args.why('cfg')}).`)
  return [...new Set(out)]
}

/**
 * The sampling a recipe sets on a workflow of the given kind, the one answer runs send and the guide shows. The sampler comes
 * from the recipe (else the preset's or the workflow's own, which `active.sampling` holds); cfg too, but a named-scheduler
 * workflow takes it only from an engine whose negative prompt works (a real CFG: SDXL): FLUX.1 [dev] and Krea 2 are distilled, so
 * a recipe's "cfg" there is the guidance their workflow sets on its own and stays out. A named scheduler (`karras`) comes
 * along on a named-scheduler workflow. A schedule that is a step pattern (explicit sigmas) cannot be sent to one: the preset's
 * scheduler stays and `kept` says which, to be recorded with the run.
 */
export function recipeSampling(active: Pick<ActiveImageEngine, 'definition' | 'sampling'>, recipe: ResolvedRecipe, kind: RecipeKind): { sampler?: string; cfg?: number; scheduler?: string; kept?: string } {
  const schedule = recipe.schedule
  const pattern = kind === 'scheduler' && schedule !== null && schedule.kind !== 'scheduler'
  return {
    ...(recipe.sampler ? { sampler: recipe.sampler } : {}),
    ...(recipe.cfg != null && (kind === 'sigmas' || active.definition.guidance) ? { cfg: recipe.cfg } : {}),
    ...(kind === 'scheduler' && schedule?.kind === 'scheduler' ? { scheduler: schedule.scheduler } : {}),
    ...(pattern && active.sampling.scheduler != null ? { kept: String(active.sampling.scheduler) } : {}),
  }
}

/** The run notes the app keeps with a run's parameters but never sends to the workflow (it declares no such parameter). */
const NOTE_KEYS = ['recipe_basis', 'recipe_warnings']

/** The parameters a workflow receives: everything but the recorded run notes. */
export function withoutRecipeNotes<T extends Record<string, unknown>>(parameters: T): T {
  const kept = { ...parameters }
  for (const key of NOTE_KEYS) delete kept[key]
  return kept
}

/** Only the run notes (which precedence level produced the recipe), to record next to the parameters a finished run reports. */
export function recipeNotes(parameters: Record<string, unknown>): Record<string, string> {
  return Object.fromEntries(NOTE_KEYS.flatMap((key) => typeof parameters[key] === 'string' ? [[key, parameters[key] as string]] : []))
}

/** The profile warnings of the model and of every LoRA in the stack, each once, with the LoRA's name when it is one's. */
export function profileWarnings(active: Pick<RecipeInput, 'profile' | 'loras'>): string[] {
  const own = (active.profile?.warnings ?? []).map((warning) => warning.value)
  const loras = active.loras.flatMap((lora) => (lora.profile?.warnings ?? []).map((warning) => `${lora.title ?? lora.name}: ${warning.value}`))
  return [...new Set([...own, ...loras])]
}
