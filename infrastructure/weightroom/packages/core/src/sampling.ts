/**
 * How a model must be sampled (docs/compatibility.md §9). The table (`sampling.json`) is research
 * data: every value is quoted from an official source, checked in with the record. This module is
 * the only code that reads it — pure, no I/O, browser-safe, no family-specific branches.
 *
 * Resolution order for one model (first match wins): override (the user's own recipe) → a table entry
 * for this very model (`ownSamplingKeys`: its Civitai version or model, its Hugging Face file or repo; researched
 * and quoted, so it beats what the author's examples happened to use) → examples (what the author's own
 * example images were made with, `examplesRecipe`; a field the examples leave open is filled from the assistant's recipe) →
 * assistant (the evidence-checked profile) →
 * base-model (the rest of `samplingKeys`, exactly as given) → family (walking the lineage).
 * `samplingFor` implements that order.
 */

import table from './sampling.json' with { type: 'json' }
import { familyLineage, getFamily } from './families.ts'
import type { ModelProfile } from './profile.ts'
import type { SourceRef } from './types.ts'

/** How the time shift of a flow model is computed. `constant`: the sigma schedule is shifted by e^mu (ComfyUI's `shift` is e^mu). */
export type FlowShift =
  | { kind: 'dynamic'; baseShift: number; maxShift: number; baseSeq: number; maxSeq: number; tokenDivisor: number }
  | { kind: 'constant'; mu: number }

/** How the noise levels of a run are laid out. */
export type StepSchedule =
  | { kind: 'scheduler'; scheduler: string } // a ComfyUI scheduler name: simple, normal, beta, karras, sgm_uniform, …
  | {
    kind: 'flow' // computed by the host app, sent as exact sigmas
    nodes?: number[] // raw step pattern for `steps` (as stated by the source); absent: linspace(1, 1/N, N)
    keep?: number[] // low-noise tail that must stay when the step count changes (added/removed at the high-noise end)
    shift: FlowShift
    terminal?: number | null // stretch so the last nonzero sigma equals this (Qwen 2.1 base: 0.02); null/absent: none
  }

export type SamplingRecipe = {
  steps: number | null
  cfg: number | null
  sampler: string | null // ComfyUI sampler name: euler, euler_ancestral, dpmpp_2m, …
  schedule: StepSchedule | null
  negative?: boolean // false: the model takes no negative prompt
  loraStrength?: number | null // a LoRA that must run at exactly this strength (turbo LoRAs: 1.0)
  /** a LoRA whose recipe replaces the model's while it is in the stack (a turbo or other distillation LoRA); `loraStrength` implies it */
  leads?: boolean
  note?: string
}

export type SamplingSource = { label: string; url?: string; quote?: string }

/** What Weightroom resolves for one model (ModelView.sampling). */
export type ModelSampling = SamplingRecipe & {
  from: 'override' | 'examples' | 'assistant' | 'base-model' | 'family'
  basis: string // plain words: "Set on this model", "Its example images", "Model assistant", "Qwen-Image 2.1 family"
  sources: SamplingSource[]
}

export type SamplingEntry = SamplingRecipe & { sources: { url: string; quote: string }[] }

/** The research table, typed (`sampling.json`; do not change its values, sources or quotes by hand). */
export const SAMPLING = table as unknown as {
  families: Record<string, SamplingEntry>
  baseModels: Record<string, SamplingEntry>
  none: Record<string, string>
  checked: string
}

/**
 * The keys a record is looked up by in the `baseModels` tables of `sampling.json` and `sizes.json`,
 * most specific first: the record's own source (`civitai:<model>@<version>`, then `civitai:<model>`,
 * or a Hugging Face record's files as `<owner>/<repo>/<path>`, then its bare repo id), then `baseModel` as the source writes it, then the
 * page's own base models (Civitai `baseModel` strings, HF `cardData.base_model` repo ids). An entry
 * can therefore name one model version, one model, one repo or a whole base model.
 */
/** The table keys that name this very model (one Civitai version, the Civitai model, its Hugging Face repo). */
export function ownSamplingKeys(source: SourceRef): string[] {
  return source.type === 'civitai'
    ? [`civitai:${source.modelId}@${source.versionId}`, `civitai:${source.modelId}`]
    : source.type === 'hf' || source.type === 'modelscope'
    // a file first (`<owner>/<repo>/<path>`: one repo can hold a base model and its turbo), then the repo
    ? [...source.paths.map((path) => `${source.repo}/${path}`), source.repo]
    // a url or a LoRA forged here is no table entry; it is read by its base model and its own examples
    : []
}

export function samplingKeys(input: { source: SourceRef; baseModel?: string; pageBaseModels?: string[] }): string[] {
  return [...new Set([...ownSamplingKeys(input.source), input.baseModel, ...(input.pageBaseModels ?? [])].filter((key): key is string => Boolean(key)))]
}

// --- Reading the author's example images -------------------------------------------------------

/** One example image with the generation metadata the source kept for it. */
export type ExampleImage = { url: string; meta?: Record<string, unknown> | null }

/** What `examplesRecipe` found: the agreed recipe and the example images that agree with it. */
export type ExamplesRecipe = { recipe: SamplingRecipe; images: string[] }

/**
 * Display names (A1111 / Forge / Civitai) in lower case → ComfyUI sampler names. A name already in COMFY_SAMPLERS passes through;
 * anything else says nothing (a UI's own sampler, Stable Yogi's Forge-only "Stableyogi_krea2_normal", is no ComfyUI sampler).
 */
const SAMPLER_NAMES: Record<string, string> = {
  'euler': 'euler', 'euler a': 'euler_ancestral', 'euler ancestral': 'euler_ancestral', 'heun': 'heun', 'dpm2': 'dpm_2', 'dpm2 a': 'dpm_2_ancestral',
  'lms': 'lms', 'dpm fast': 'dpm_fast', 'dpm adaptive': 'dpm_adaptive', 'dpm++ 2s a': 'dpmpp_2s_ancestral', 'dpm++ 2m': 'dpmpp_2m',
  'dpm++ sde': 'dpmpp_sde', 'dpm++ 2m sde': 'dpmpp_2m_sde', 'dpm++ 2m sde heun': 'dpmpp_2m_sde_heun', 'dpm++ 3m sde': 'dpmpp_3m_sde', 'ddim': 'ddim',
  'unipc': 'uni_pc', 'lcm': 'lcm', 'deis': 'deis', 'ipndm': 'ipndm', 'ipndm v': 'ipndm_v', 'er sde': 'er_sde', 'res multistep': 'res_multistep',
  'sa solver': 'sa_solver', 'sa-solver': 'sa_solver', 'seeds 2': 'seeds_2', 'seeds 3': 'seeds_3', 'gradient estimation': 'gradient_estimation',
}

/** ComfyUI's sampler names (comfy/samplers.py SAMPLER_NAMES at the ComfyUI commit AIStudio pins, 63be2f9b). */
const COMFY_SAMPLERS = new Set([
  'euler', 'euler_cfg_pp', 'euler_ancestral', 'euler_ancestral_cfg_pp', 'heun', 'heunpp2', 'exp_heun_2_x0', 'exp_heun_2_x0_sde', 'dpm_2', 'dpm_2_ancestral',
  'lms', 'dpm_fast', 'dpm_adaptive', 'dpmpp_2s_ancestral', 'dpmpp_2s_ancestral_cfg_pp', 'dpmpp_sde', 'dpmpp_sde_gpu', 'dpmpp_2m', 'dpmpp_2m_cfg_pp',
  'dpmpp_2m_sde', 'dpmpp_2m_sde_gpu', 'dpmpp_2m_sde_heun', 'dpmpp_2m_sde_heun_gpu', 'dpmpp_3m_sde', 'dpmpp_3m_sde_gpu', 'ddpm', 'lcm', 'ipndm', 'ipndm_v',
  'deis', 'cfgpp_ud10_ab', 'res_multistep', 'res_multistep_cfg_pp', 'res_multistep_ancestral', 'res_multistep_ancestral_cfg_pp', 'gradient_estimation',
  'gradient_estimation_cfg_pp', 'er_sde', 'seeds_2', 'seeds_3', 'sa_solver', 'sa_solver_pece', 'ddim', 'uni_pc', 'uni_pc_bh2',
])

/** Schedule type names in lower case → ComfyUI scheduler names. `automatic` and anything unknown say nothing. */
const SCHEDULER_NAMES: Record<string, string> = {
  'karras': 'karras', 'exponential': 'exponential', 'sgm uniform': 'sgm_uniform', 'sgm_uniform': 'sgm_uniform', 'simple': 'simple', 'normal': 'normal',
  'beta': 'beta', 'ddim uniform': 'ddim_uniform', 'ddim_uniform': 'ddim_uniform', 'uniform': 'simple',
  'linear quadratic': 'linear_quadratic', 'linear_quadratic': 'linear_quadratic', 'kl optimal': 'kl_optimal', 'kl_optimal': 'kl_optimal',
}

/** Schedulers whose noise levels are linear in time, so a flow shift over linspace sigmas reproduces them. */
const LINEAR_SCHEDULERS = new Set(['simple', 'sgm_uniform'])

type Reading = Partial<Pick<SamplingRecipe, 'steps' | 'cfg' | 'sampler' | 'schedule'>>
type GraphNode = { class_type?: string; inputs?: Record<string, unknown> }
type Graph = Record<string, GraphNode>

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function numberOf(value: unknown): number | undefined {
  const parsed = typeof value === 'string' && value.trim() ? Number(value) : value
  return typeof parsed === 'number' && Number.isFinite(parsed) ? parsed : undefined
}

function samplerOf(name: unknown): { sampler?: string; scheduler?: string } {
  if (typeof name !== 'string' || !name.trim()) return {}
  const lower = name.trim().toLowerCase()
  if (lower in SAMPLER_NAMES) return { sampler: SAMPLER_NAMES[lower] }
  // "DPM++ 2M Karras": the scheduler rides on the name
  const split = lower.match(/^(.*?)\s+(karras|exponential|sgm uniform)$/)
  if (split && split[1] in SAMPLER_NAMES) return { sampler: SAMPLER_NAMES[split[1]], scheduler: SCHEDULER_NAMES[split[2]] }
  // already a ComfyUI sampler name; any other name is a UI's own and says nothing
  if (COMFY_SAMPLERS.has(lower)) return { sampler: lower }
  // "euler_simple", "dpmpp_2m_karras": Civitai writes ComfyUI-sourced images' sampler and scheduler as one name; the longest
  // ComfyUI sampler the name starts with is the sampler, the rest its scheduler
  const glued = lower.split('_')
  for (let cut = glued.length - 1; cut >= 1; cut--) {
    const sampler = glued.slice(0, cut).join('_'), scheduler = glued.slice(cut).join('_')
    if (COMFY_SAMPLERS.has(sampler) && scheduler in SCHEDULER_NAMES) return { sampler, scheduler: SCHEDULER_NAMES[scheduler] }
  }
  return {}
}

/** Generation metadata as the source normalized it (Civitai: steps, cfgScale, sampler, "Schedule type"). */
function readNormalized(meta: Record<string, unknown>): Reading {
  const reading: Reading = {}
  const steps = numberOf(meta.steps)
  if (steps !== undefined && steps > 0) reading.steps = steps
  const cfg = numberOf(meta.cfgScale ?? meta.cfg_scale ?? meta.cfg)
  if (cfg !== undefined && cfg >= 0) reading.cfg = cfg
  const { sampler, scheduler } = samplerOf(meta.sampler ?? meta.sampler_name)
  if (sampler) reading.sampler = sampler
  const named = typeof (meta['Schedule type'] ?? meta.scheduler) === 'string' ? String(meta['Schedule type'] ?? meta.scheduler).trim().toLowerCase() : ''
  const schedulerName = SCHEDULER_NAMES[named] ?? scheduler
  if (schedulerName) reading.schedule = { kind: 'scheduler', scheduler: schedulerName }
  return reading
}

/** The ComfyUI API graph embedded in the metadata (`comfy`, a JSON string or object), when there is one. */
function graphOf(meta: Record<string, unknown>): Graph | null {
  for (const candidate of [meta.comfy, meta.prompt]) {
    let value: unknown = candidate
    if (typeof value === 'string' && value.trim().startsWith('{')) {
      try {
        value = JSON.parse(value)
      } catch {
        continue
      }
    }
    if (!isRecord(value)) continue
    const graph = isRecord(value.prompt) ? value.prompt : value
    const nodes = Object.values(graph)
    if (nodes.length > 0 && nodes.every((node) => isRecord(node) && typeof node.class_type === 'string')) return graph as Graph
  }
  return null
}

/** Reads a ComfyUI API graph: the first full-denoise sampler (by node id) with its sampler, scheduler or sigmas, cfg and the model's shift. */
function readGraph(graph: Graph): Reading {
  const link = (value: unknown): GraphNode | undefined => (Array.isArray(value) && value.length === 2 ? graph[String(value[0])] : undefined)
  const ids = Object.keys(graph).sort((a, b) => Number(a) - Number(b))

  // ModelSamplingAuraFlow / SD3 `shift` (e^mu) and Flux's dynamic shift, found by following the `model` inputs back from the sampler
  const shiftOf = (start: unknown): FlowShift | null => {
    let node = link(start)
    for (let hop = 0; node && hop < 24; hop++) {
      const inputs = node.inputs ?? {}
      const shift = numberOf(inputs.shift)
      if (shift !== undefined && shift > 0) return { kind: 'constant', mu: Math.log(shift) }
      const base = numberOf(inputs.base_shift)
      const max = numberOf(inputs.max_shift)
      if (base !== undefined && max !== undefined) return { kind: 'dynamic', baseShift: base, maxShift: max, baseSeq: 256, maxSeq: 4096, tokenDivisor: 16 }
      node = link(inputs.model)
    }
    return null
  }

  for (const id of ids) {
    const node = graph[id]
    const inputs = node.inputs ?? {}
    const reading: Reading = {}
    let model: unknown = inputs.model
    let scheduler: string | undefined
    let sigmas: number[] | undefined

    if (node.class_type === 'KSampler' || node.class_type === 'KSamplerAdvanced') {
      if ((numberOf(inputs.denoise) ?? 1) < 1 || (numberOf(inputs.start_at_step) ?? 0) > 0) continue
      reading.steps = numberOf(inputs.steps)
      reading.cfg = numberOf(inputs.cfg)
      reading.sampler = samplerOf(inputs.sampler_name).sampler
      scheduler = typeof inputs.scheduler === 'string' ? inputs.scheduler : undefined
    } else if (node.class_type === 'SamplerCustomAdvanced' || node.class_type === 'SamplerCustom') {
      const guider = node.class_type === 'SamplerCustomAdvanced' ? link(inputs.guider) : node
      reading.cfg = numberOf(guider?.inputs?.cfg)
      model = guider?.inputs?.model
      reading.sampler = samplerOf(link(inputs.sampler)?.inputs?.sampler_name).sampler
      const sigmaNode = link(inputs.sigmas)
      if (sigmaNode?.class_type === 'BasicScheduler') {
        if ((numberOf(sigmaNode.inputs?.denoise) ?? 1) < 1) continue
        reading.steps = numberOf(sigmaNode.inputs?.steps)
        scheduler = typeof sigmaNode.inputs?.scheduler === 'string' ? sigmaNode.inputs.scheduler : undefined
      } else if (sigmaNode?.class_type === 'ManualSigmas' && typeof sigmaNode.inputs?.sigmas === 'string') {
        sigmas = sigmaNode.inputs.sigmas.split(',').map((part) => Number(part.trim())).filter((value) => Number.isFinite(value))
        while (sigmas.length > 0 && sigmas[sigmas.length - 1] === 0) sigmas.pop()
        if (sigmas.length === 0) continue
        reading.steps = sigmas.length
      }
    } else {
      continue
    }

    const shift = shiftOf(model)
    if (sigmas) reading.schedule = { kind: 'flow', nodes: sigmas, shift: shift ?? { kind: 'constant', mu: 0 } }
    else if (scheduler && shift && LINEAR_SCHEDULERS.has(scheduler)) reading.schedule = { kind: 'flow', shift }
    else if (scheduler) reading.schedule = { kind: 'scheduler', scheduler }
    return reading
  }
  return {}
}

function readingOf(meta: Record<string, unknown>): Reading {
  const graph = graphOf(meta)
  const fromGraph = graph ? readGraph(graph) : {}
  // the embedded workflow is exact; the normalized fields fill what it does not say
  const fromMeta = readNormalized(meta)
  return {
    steps: fromGraph.steps ?? fromMeta.steps,
    cfg: fromGraph.cfg ?? fromMeta.cfg,
    sampler: fromGraph.sampler ?? fromMeta.sampler,
    schedule: fromGraph.schedule ?? fromMeta.schedule,
  }
}

const MIN_EXAMPLES = 2
const MIN_AGREEMENT = 0.6

const FIELDS = ['steps', 'cfg', 'sampler', 'schedule'] as const

/**
 * The deterministic reader of example generation metadata (the normalized fields a source keeps,
 * and an embedded ComfyUI workflow: KSampler, KSamplerAdvanced, SamplerCustom(Advanced) with
 * KSamplerSelect, BasicScheduler or ManualSigmas, and the AuraFlow / SD3 / Flux shift). Only the
 * author's settings count, so a value is kept only when at least 2 examples carry it and at least
 * 60% of those agree; a field without such agreement stays `null`, except `steps` and `cfg`, which take the median of
 * their carriers (at least 2) when no value wins. `null` when no field qualifies.
 */
export function examplesRecipe(images: ExampleImage[]): ExamplesRecipe | null {
  const readings = images.flatMap((image) => (image.meta ? [{ url: image.url, reading: readingOf(image.meta) }] : []))
  const recipe: SamplingRecipe = { steps: null, cfg: null, sampler: null, schedule: null }
  const agreeing = new Set<string>()
  for (const field of FIELDS) {
    const carriers = readings.filter(({ reading }) => reading[field] != null)
    if (carriers.length < MIN_EXAMPLES) continue
    const votes = new Map<string, number>()
    for (const { reading } of carriers) votes.set(JSON.stringify(reading[field]), (votes.get(JSON.stringify(reading[field])) ?? 0) + 1)
    const [winner, count] = [...votes.entries()].sort((a, b) => b[1] - a[1])[0]
    if (count / carriers.length < MIN_AGREEMENT) {
      if (field !== 'steps' && field !== 'cfg') continue
      const middle = medianOf(carriers.map(({ reading }) => reading[field] as number))
      ;(recipe as Record<string, unknown>)[field] = middle
      for (const { url } of carriers) agreeing.add(url)
      continue
    }
    ;(recipe as Record<string, unknown>)[field] = JSON.parse(winner)
    for (const { url, reading } of carriers) if (JSON.stringify(reading[field]) === winner) agreeing.add(url)
  }
  return FIELDS.some((field) => recipe[field] != null) ? { recipe, images: [...agreeing] } : null
}

function medianOf(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b)
  const mid = sorted.length >> 1
  const value = sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
  return Math.round(value * 100) / 100
}

/** What a LoRA's example images say about its strength: the median and the observed range of the strength given to THIS LoRA. */
export type LoraStrength = { recommended: number | null; min: number | null; max: number | null; basis: string }

/**
 * The strength a LoRA is meant to run at: the assistant's `loraStrength` first, else the strengths its example images used for it
 * (their `resources` / `additionalResources` entries naming this LoRA by file name or Civitai model id): median and range.
 * `null` when neither says. Pure; `names` are the LoRA's file names (with or without extension), `modelId` its Civitai model id.
 */
export function loraStrengthFor(input: { profile?: ModelProfile | null; images: ExampleImage[]; names: string[]; modelId?: number | string | null }): LoraStrength | null {
  const learned = input.profile?.loraStrength?.value
  if (learned && (learned.recommended != null || learned.min != null || learned.max != null)) {
    return { recommended: learned.recommended ?? null, min: learned.min ?? null, max: learned.max ?? null, basis: 'Model assistant' }
  }
  const stem = (name: string) => name.trim().toLowerCase().replace(/\.(safetensors|ckpt|pt|pth|gguf|bin)$/, '')
  const wanted = new Set(input.names.map(stem).filter(Boolean))
  const id = input.modelId == null ? '' : String(input.modelId)
  const found: number[] = []
  for (const image of input.images) {
    const meta = image.meta
    if (!meta) continue
    for (const list of [meta.resources, meta.additionalResources]) {
      if (!Array.isArray(list)) continue
      for (const item of list) {
        if (!isRecord(item)) continue
        const strength = numberOf(item.strength ?? item.weight ?? item.strength_model)
        if (strength === undefined) continue
        const name = typeof item.name === 'string' ? stem(item.name) : ''
        const itemId = item.modelId ?? item.id
        if ((name && wanted.has(name)) || (id && itemId != null && String(itemId) === id)) found.push(strength)
      }
    }
  }
  // one example is one person's setting, often among other LoRAs: a recommendation needs the examples to agree, as a negative prompt does
  if (found.length < MIN_EXAMPLES) return null
  return { recommended: medianOf(found), min: Math.min(...found), max: Math.max(...found), basis: 'Its example images' }
}

/**
 * The negative prompt to use: the assistant's first, else the exact (trimmed) text shared by at least 2 example images and at
 * least 60% of the examples that have one. `null` when none.
 */
export function negativePromptFor(input: { profile?: ModelProfile | null; images: ExampleImage[] }): string | null {
  const learned = input.profile?.negative?.value
  if (typeof learned === 'string' && learned.trim()) return learned.trim()
  const texts: string[] = []
  for (const image of input.images) {
    const value = image.meta?.negativePrompt ?? image.meta?.negative_prompt
    if (typeof value === 'string' && value.trim()) texts.push(value.trim())
  }
  if (texts.length < MIN_EXAMPLES) return null
  const votes = new Map<string, number>()
  for (const text of texts) votes.set(text, (votes.get(text) ?? 0) + 1)
  const [winner, count] = [...votes.entries()].sort((a, b) => b[1] - a[1])[0]
  return count >= MIN_EXAMPLES && count / texts.length >= MIN_AGREEMENT ? winner : null
}

// --- Resolution --------------------------------------------------------------------------------

function hostLabel(url: string): string {
  try {
    return new URL(url).hostname
  } catch {
    return url
  }
}

function sourcesOf(entry: SamplingEntry): SamplingSource[] {
  return entry.sources.map((source) => ({ label: hostLabel(source.url), url: source.url, quote: source.quote }))
}

function recipeOf(entry: SamplingRecipe): SamplingRecipe {
  const { steps, cfg, sampler, schedule, negative, loraStrength, leads, note } = entry
  return {
    steps, cfg, sampler, schedule,
    ...(negative === undefined ? {} : { negative }),
    ...(loraStrength === undefined ? {} : { loraStrength }),
    ...(leads ? { leads } : {}),
    ...(note ? { note } : {}),
  }
}

/**
 * The assistant's recipe as a recipe: the card's scheduler name (`scheduler: "simple"`, `{ name: "simple" }`) becomes the schedule
 * when the recipe names no schedule of its own; a recipe left without any schedule is no recipe (the base model's or family's applies).
 */
function learnedRecipe(field: ModelProfile['recipe'] | undefined): ModelProfile['recipe'] | undefined {
  if (!field) return undefined
  const raw = field.value as SamplingRecipe & { scheduler?: unknown }
  // the assistant's sampler is read like an example's: a display name or a glued "euler_simple" becomes ComfyUI's sampler (and
  // scheduler); a name ComfyUI does not have is no sampler, never sent as one
  const read = samplerOf(raw.sampler)
  const value = { ...raw, sampler: read.sampler ?? null, ...(read.scheduler && raw.scheduler == null && !raw.schedule ? { scheduler: read.scheduler } : {}) }
  if (value.schedule) return { ...field, value }
  const named = typeof value.scheduler === 'string' ? value.scheduler : value.scheduler && typeof value.scheduler === 'object' ? (value.scheduler as { name?: unknown }).name : undefined
  // a scheduler ComfyUI does not have ("flow_match", a diffusers class) is no schedule, never sent as one
  const scheduler = typeof named === 'string' ? SCHEDULER_NAMES[named.trim().toLowerCase()] : undefined
  if (!scheduler) return undefined
  const { scheduler: _named, ...rest } = value
  return { ...field, value: { ...rest, schedule: { kind: 'scheduler', scheduler } } }
}

/** Looks up `keys` (from `samplingKeys`, tried exactly as given) against `SAMPLING.baseModels`. */
function findBaseModelEntry(keys: string[]): { label: string; entry: SamplingEntry } | null {
  for (const label of keys) {
    const entry = SAMPLING.baseModels[label]
    if (entry) return { label, entry }
  }
  return null
}

/** Walks `familyLineage(family)` (self first, then ancestors) against `SAMPLING.families`. */
function findFamilyEntry(family: string): { familyId: string; entry: SamplingEntry } | null {
  for (const id of familyLineage(family)) {
    const entry = SAMPLING.families[id]
    if (entry) return { familyId: id, entry }
  }
  return null
}

export type SamplingForInput = {
  override?: SamplingRecipe | null
  examples?: ExamplesRecipe | null
  profile?: ModelProfile | null
  baseModels: string[] // `samplingKeys`
  /** `ownSamplingKeys`: a table entry for this very model is checked, quoted research, so it wins over what its examples did */
  ownKeys?: string[]
  family: string | null
  /** the model's name and file names: a Qwen-Image 2.1 merge named a turbo samples on its turbo's schedule */
  names?: string[]
}

/**
 * A Qwen-Image 2.1 model named a turbo (`aisha_..._qwen21_turbo`, `qwenImage21Turbo8And5`) with no entry of its own is a merge or
 * fine-tune of a turbo: it samples on that turbo's schedule (Viggle's when its name says so, else the official Turbo's 8 unshifted
 * steps), since its authors' examples name a generic scheduler and "simple" leaves a turbo soft.
 */
function turboByName(family: string | null, names: string[] | undefined): { label: string; entry: SamplingEntry } | null {
  if (!family || !familyLineage(family).includes('qwen-image-2.1')) return null
  const text = (names ?? []).join(' ').toLowerCase()
  if (!text.includes('turbo')) return null
  return findBaseModelEntry([text.includes('viggle') ? 'Viggle/Qwen-Image-2.1-viggle-turbo' : 'Comfy-Org/Qwen-Image-2.1/diffusion_models/qwen_image_2.1_turbo_bf16.safetensors'])
}

/** Resolves one model's sampling recipe per the precedence order in the module doc comment. */
export function samplingFor(input: SamplingForInput): ModelSampling | null {
  if (input.override) {
    return { ...recipeOf(input.override), from: 'override', basis: 'Set on this model', sources: [{ label: 'Set on this model' }] }
  }

  // an entry for this very model (its version, model or repo) is researched and quoted: authors' examples often use a
  // generic scheduler where the model needs its own schedule (a turbo merge sampled with "simple" comes out soft)
  const ownMatch = input.ownKeys?.length ? findBaseModelEntry(input.ownKeys) : null
  if (ownMatch) {
    return { ...recipeOf(ownMatch.entry), from: 'base-model', basis: ownMatch.label, sources: sourcesOf(ownMatch.entry) }
  }
  const turbo = turboByName(input.family, input.names)
  if (turbo) {
    return { ...recipeOf(turbo.entry), from: 'base-model', basis: `${turbo.label} (its name says it is a turbo)`, sources: sourcesOf(turbo.entry) }
  }

  const learned = learnedRecipe(input.profile?.recipe)
  if (input.examples) {
    const base = recipeOf(input.examples.recipe)
    const exampleSources = input.examples.images.map((url) => ({ label: hostLabel(url), url }))
    // a field the examples leave open (no agreement) is filled from the assistant's recipe
    const gaps = learned ? FIELDS.filter((field) => base[field] == null && learned.value[field] != null) : []
    if (learned && gaps.length > 0) {
      for (const field of gaps) (base as Record<string, unknown>)[field] = learned.value[field]
      return {
        ...base, from: 'examples', basis: 'Its example images and the model assistant',
        sources: [...exampleSources, ...learned.evidence.map((item) => ({ label: hostLabel(item.url), url: item.url, quote: item.quote }))],
      }
    }
    return { ...base, from: 'examples', basis: 'Its example images', sources: exampleSources }
  }

  if (learned) {
    return {
      ...recipeOf(learned.value), from: 'assistant', basis: 'Model assistant',
      sources: learned.evidence.map((item) => ({ label: hostLabel(item.url), url: item.url, quote: item.quote })),
    }
  }

  const baseModelMatch = findBaseModelEntry(input.baseModels)
  if (baseModelMatch) {
    return { ...recipeOf(baseModelMatch.entry), from: 'base-model', basis: baseModelMatch.label, sources: sourcesOf(baseModelMatch.entry) }
  }

  const familyMatch = input.family ? findFamilyEntry(input.family) : null
  if (familyMatch) {
    const matchedFamily = getFamily(familyMatch.familyId)
    const requestedFamily = input.family ? getFamily(input.family) : undefined
    const basis = familyMatch.familyId === input.family
      ? `${matchedFamily?.label ?? familyMatch.familyId} family`
      : `${matchedFamily?.label ?? familyMatch.familyId} family (${requestedFamily?.label ?? input.family}'s parent)`
    return { ...recipeOf(familyMatch.entry), from: 'family', basis, sources: sourcesOf(familyMatch.entry) }
  }

  return null
}
