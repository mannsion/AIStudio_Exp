/**
 * Merge Exp (Model Studio): experiments that merge models inside ComfyUI. A merged candidate lives in the merge engine's RAM
 * (the `model_merge` node pack's cache on one ComfyUI worker) until the user saves it into Weightroom; it is dropped when RAM
 * is needed and merged again from its recipe on its next use. Weightroom only provides and converts the sources.
 */
export type MergeArchitectureId = 'krea2' | 'qwen-image-2.1' | 'flux1' | 'flux3-klein' | 'sdxl' | 'generic'
export type MergeKind = 'model' | 'lora'
export type MergeComponent = 'model' | 'text_encoder' | 'vae'
export type MergeMethodId =
  | 'weighted_sum' | 'slerp' | 'geometric_sum' | 'add_cosine_a' | 'add_cosine_b' | 'crossover' | 'tensor_sum' | 'top_k_tensor_sum' | 'rotate'
  | 'n_average' | 'geometric_median'
  | 'add_difference' | 'train_difference' | 'add_opposite' | 'clamped_add_opposite' | 'add_perpendicular' | 'multiply_quotient'
  | 'task_arithmetic' | 'ties' | 'dare' | 'della' | 'breadcrumbs' | 'model_stock'
export type LoraMergeMethodId = 'concat' | 'sum' | 'task_arithmetic' | 'ties' | 'dare' | 'della' | 'breadcrumbs'
export type MergeWorker = 'comfyui' | 'comfyui-video'

/** A Weightroom file the experiment reads, as ComfyUI loads it. `id` is its letter (A, B, …), never reused in an experiment. */
export type MergeSource = {
  id: string
  record: string
  sha256: string | null
  name: string
  version: string | null
  family: string | null
  kind: 'checkpoint' | 'diffusion-model' | 'text-encoder' | 'vae' | 'lora'
  /** The component it feeds ('lora' for a LoRA). */
  feeds: MergeComponent | 'lora'
  folder: string
  file: string
  precision: string | null
  /** The quantized layout when the file is quantized (int8-convrot, fp8-scaled, fp8, nvfp4…): it is dequantized on the fly. */
  quantized: string | null
  size: number
  triggerWords: string[]
  /** Already a merge in Weightroom (its parents' names), else null. */
  mergedFrom: string[] | null
}

/**
 * α per key as a block × element matrix for one component, plus the value for keys outside every block. `rules` are the
 * user's own regex rules (`[pattern, α]`, matched against the normalized key, first match wins) applied before the matrix.
 */
export type MergeWeights = { default: number; matrix: Record<string, Record<string, number>>; rules?: [string, number][] }
export type MergeInput = { source: string; weight: number }
/**
 * One input of a recipe operation: a source letter or another operation's id, its weight, and optionally that weight per
 * block and element (`weights`: a multiplier map, 1 = the weight as it is), so one input can lead early blocks and another late.
 */
export type MergeOpInput = { ref: string; weight: number; weights: MergeWeights | null }
/**
 * One operation of a recipe graph: a merge method over its inputs (sources or earlier operations) and base, with its own α
 * map. Ids (`n1`, `n2` …) are never reused within a graph; `position` is its place on the canvas.
 */
export type MergeOpNode = {
  id: string
  label: string
  method: MergeMethodId
  base: string | null
  inputs: MergeOpInput[]
  params: Record<string, number | boolean>
  weights: MergeWeights
  position: { x: number; y: number }
}
/**
 * How a component is made: the engine's own (split layout), one source kept, one merge operation (`merge`), or a graph of
 * operations whose `output` operation is the result (`graph`: multi-stage recipes such as (A ⊕ B) + (C − D), then TIES with E).
 */
export type ComponentRecipe =
  | { mode: 'engine' }
  | { mode: 'keep'; source: string }
  | { mode: 'merge'; method: MergeMethodId; base: string | null; inputs: MergeInput[]; params: Record<string, number | boolean>; weights: MergeWeights }
  | { mode: 'graph'; nodes: MergeOpNode[]; output: string; positions?: Record<string, { x: number; y: number }> }
export type MergeLora = { source: string; strength: number; clipStrength: number; weights: MergeWeights | null }
export type MergeOutput = { dtype: 'bf16' | 'fp16' | 'fp32'; preview: 'full' | 'int8'; device: 'auto' | 'cuda' | 'cpu'; seed: number; clamp: boolean }
export type LoraMergeRecipe = { method: LoraMergeMethodId; params: Record<string, number | boolean>; rank: number | null; weights: MergeWeights; base: string | null }
export type MergeRecipe = {
  kind: MergeKind
  architecture: MergeArchitectureId
  model: ComponentRecipe
  textEncoder: ComponentRecipe
  vae: ComponentRecipe
  /** kind model: LoRAs baked after the merge; kind lora: the LoRAs to merge. */
  loras: MergeLora[]
  /** kind lora only. */
  lora: LoraMergeRecipe | null
  output: MergeOutput
}

/** What the merge engine reported for a candidate (see the node pack's report). */
export type MergeReport = {
  key: string; worker: MergeWorker; bytes: number; tensors: number; merged: number; copied: number; seconds: number
  warnings: string[]; dequantized: { source: string; format: string; layers: number }[]; preview: 'int8' | 'full'; kept: boolean; device: string
}
export type MergeCandidateStatus = 'queued' | 'merging' | 'ready' | 'failed' | 'cancelled'
export type MergeCandidate = {
  id: string
  /** v1, v2 … (renameable) */
  name: string
  recipe: MergeRecipe
  createdAt: number
  status: MergeCandidateStatus
  progress: { stage: string; value: number; max: number } | null
  error: string | null
  report: MergeReport | null
  saved: { records: { part: 'model' | 'text_encoder' | 'vae' | 'lora'; record: string; name: string }[]; at: number } | null
  sweep: { id: string; label: string } | null
  note: string
  /** The candidate this one was forked from (lineage), else null. */
  parent?: string | null
  /** What made it. */
  origin?: MergeCandidateOrigin
  /** Its mean judge or user score over the test prompts it was rendered on, once known. */
  score?: number | null
}
export type MergeCandidateOrigin = 'manual' | 'sweep' | 'plot' | 'optimizer' | 'agent' | 'import'
export type MergeTestPrompt = { id: string; prompt: string; negative: string; seed: number }
export type MergeTestSetup = { width: number | null; height: number | null; steps: number | null; sampler: string | null; cfg: number | null }
/** A test column: a candidate, or one source model run as itself (a baseline). */
export type MergeTestColumn = { kind: 'candidate'; id: string } | { kind: 'source'; id: string }
/** What a render ran with, as recorded: workflow parameters (the merge recipe left out), LoRAs and the recipe's notes. */
export type MergeRenderParameters = Record<string, string | number | boolean | null | { name: string; strength: number }[]>
export type MergeRenderStatus = 'queued' | 'running' | 'complete' | 'failed' | 'cancelled'
export type MergeRender = {
  id: string; column: MergeTestColumn; prompt: string; seed: number; status: MergeRenderStatus; error: string | null
  progress: { stage: string; value: number; max: number } | null; createdAt: number; finishedAt: number | null
  score: number | null; note: string | null; parameters: MergeRenderParameters | null
  /** The activation trace of this render (the same picture drawn again with the tracer on), once asked for. */
  trace?: MergeTraceInfo | null
  /** Regions found in the picture (SAM 3 by a phrase, or drawn by hand), each a mask file of its own. */
  masks?: MergeMask[]
}

// ---- Activation traces --------------------------------------------------------------------

/**
 * A render's activation trace: the picture drawn again at the same seed with the tracer inside the model (`AIStudioMergeTrace`),
 * recording for every traced module (each linear layer and each block) how hard it works on the image tokens, per step bucket,
 * and where in the picture (a grid × grid map per bucket). What lights up is what this model's weights do for this image: the
 * weights to take into a merge for that look. Files: studio/merge/<id>/traces/<renderId>.json (MergeTraceHeader) and .bin
 * (float16 maps, module after module, bucket after bucket, row-major grid × grid).
 */
export type MergeTraceInfo = { status: 'queued' | 'running' | 'complete' | 'failed' | 'cancelled'; error: string | null; createdAt: number; bytes: number | null }
export type MergeTraceModule = {
  /** the module's name in the diffusion model (`blocks.12.mlp.down`, `blocks.12` for the block itself) */
  name: string
  kind: 'linear' | 'block' | 'attention' | 'mlp'
  /** mean ‖output‖ per image token, per bucket */
  energy: number[]
  /** mean ‖output‖ / ‖input‖ per image token, per bucket (a block's: how much it changed the stream, ‖x′ − x‖ / ‖x‖) */
  gain: number[]
  /** index of its maps in the .bin (buckets × grid × grid values each), or -1 when no map could be placed on the picture */
  map: number
}
export type MergeTraceHeader = {
  v: 1
  render: string
  arch: string
  /** map size (grid × grid) and the step buckets the run was split into */
  grid: number
  buckets: number
  steps: number
  width: number
  height: number
  /** the image token grid the maps were pooled from */
  tokens: { h: number; w: number }
  modules: MergeTraceModule[]
}
export type MergeMask = { id: string; phrase: string; source: 'sam' | 'drawn'; createdAt: number }
/** How much each block and element works inside a region against outside it (from a trace's maps and a mask). */
export type MergeRegionStats = { inside: number; outside: number; share: number }
export type MergeRegionAttribution = {
  render: string
  mask: string
  bucket: number | null
  blocks: Record<string, MergeRegionStats>
  cells: Record<string, Record<string, MergeRegionStats>>
}
export type MergeSaveForm = {
  candidate: string; name: string; version: string; description: string; triggerWords: string[]; tags: string[]; baseModel: string; nsfw: boolean
  parts: { model: boolean; textEncoder: boolean; vae: boolean; lora: { rank: number } | null }
  /** render ids used as the saved model's example pictures (at most 4) */
  previews: string[]
  /** ask Weightroom for its fast converted copy (INT8 ConvRot) once saved, where it has a recipe for the family */
  fastCopy: boolean
}
export type MergeSweepSpec =
  | { dimension: 'strength'; values: number[] }          // scales every α of the model component's matrix and default
  | { dimension: 'default'; values: number[] }           // sets the default α
  | { dimension: 'param'; param: string; values: number[] }
  | { dimension: 'preset'; presets: string[] }
// ---- Analysis ------------------------------------------------------------------------------

/**
 * What an analysis measures, streamed tensor by tensor in the merge engine (`AIStudioMergeAnalyze`), `sample` the fraction of
 * each tensor's elements read (1 = all; 0.1 is ten times faster and nearly as telling):
 * - compare: the sources against an anchor (relative difference, cosine) and, with a base, their task vectors (size, pairwise
 *   cosine, sign conflicts): where models differ and where a consensus merge will fight;
 * - decompose: a target model as base + Σ cᵢ·(parentᵢ − base), least squares per tensor (R²): what a merge is made of;
 * - contribution: a candidate against its sources: which source each block ended up closest to.
 */
export type MergeAnalysisSpec =
  | { kind: 'compare'; component: MergeComponent; members: string[]; anchor: string; base: string | null; sample: number }
  | { kind: 'decompose'; component: MergeComponent; target: string; parents: string[]; base: string; sample: number }
  | { kind: 'contribution'; component: MergeComponent; candidate: string; members: string[]; sample: number }
export type MergeAnalysisStatus = 'queued' | 'running' | 'complete' | 'failed' | 'cancelled'
export type MergeAnalysis = {
  id: string
  name: string
  spec: MergeAnalysisSpec
  createdAt: number
  finishedAt: number | null
  status: MergeAnalysisStatus
  progress: { stage: string; value: number; max: number } | null
  error: string | null
  /** The engine's key for the result (its report file), once run. */
  key: string | null
}
/** One tensor's numbers in a compare analysis; maps are keyed by source letter (pair maps by "A|B"). */
export type MergeKeyStats = {
  key: string
  numel: number
  shape: number[]
  /** ‖S‖ per member */
  norms: Record<string, number>
  /** ‖S − anchor‖ / ‖anchor‖ per member other than the anchor */
  rel: Record<string, number>
  /** cos(S, anchor) per member other than the anchor */
  cos: Record<string, number>
  /** ‖S − base‖ / ‖base‖ per member (with a base) */
  tnorm?: Record<string, number>
  /** cos(S₁ − base, S₂ − base) per pair "A|B" (with a base) */
  tcos?: Record<string, number>
  /** the share of elements whose task-vector signs disagree among the members (with a base and two or more members) */
  conflict?: number
}
export type MergeCompareResult = {
  kind: 'compare'; anchor: string; base: string | null; members: string[]; sample: number; seconds: number
  keys: MergeKeyStats[]
  /** whole-model numbers per pair "A|B": cosine of the weights, relative difference, cosine of the task vectors (with a base) */
  pairs: Record<string, { cos: number; rel: number; tcos?: number }>
}
export type MergeDecomposeResult = {
  kind: 'decompose'; target: string; parents: string[]; base: string; sample: number; seconds: number
  /** per tensor: the coefficient of each parent's task vector, how much of the target's own task vector it explains, the rest */
  keys: { key: string; numel: number; coef: Record<string, number>; r2: number; residual: number }[]
  /** the same over the whole model (numel-weighted) */
  overall: { coef: Record<string, number>; r2: number }
}
export type MergeContributionResult = {
  kind: 'contribution'; candidate: string; members: string[]; sample: number; seconds: number
  keys: { key: string; numel: number; rel: Record<string, number>; cos: Record<string, number> }[]
}
export type MergeAnalysisResult = MergeCompareResult | MergeDecomposeResult | MergeContributionResult

// ---- XY plots and the optimizer ------------------------------------------------------------

/**
 * One axis of an XY plot or one dimension of an optimizer run: what it changes on the recipe and to which values.
 * `node` is the graph operation it changes (null: the single operation of a `merge` recipe); `target` names what in it:
 * a band, block or element id (α), a param name, or an input's ref (its weight); presets and methods are names.
 */
export type MergeAxisKind = 'strength' | 'default' | 'band' | 'block' | 'element' | 'param' | 'input-weight' | 'preset' | 'method'
export type MergeAxis = { kind: MergeAxisKind; node: string | null; target: string | null; values: (number | string)[]; label: string }
export type MergePlotStatus = 'running' | 'complete' | 'failed' | 'cancelled'
/** An XY plot: one candidate per cell (the base recipe with the axis values applied), rendered on each of its prompts. */
export type MergePlot = {
  id: string
  name: string
  createdAt: number
  /** The candidate whose recipe the cells start from, or null for the working recipe as it was */
  base: string | null
  x: MergeAxis
  y: MergeAxis | null
  prompts: string[]
  status: MergePlotStatus
  error: string | null
  cells: { x: number; y: number; candidate: string }[]
}
export type MergeOptimizeDimension = { kind: 'band' | 'block' | 'element' | 'param' | 'input-weight'; node: string | null; target: string; min: number; max: number }
export type MergeTrialStatus = 'merging' | 'rendering' | 'judging' | 'done' | 'failed'
/**
 * An optimizer run: rounds of candidates whose dimensions it varies (an evolution strategy that narrows around the best),
 * each merged, rendered on the run's prompts and scored by the picture judge against the goal; the best is kept.
 */
export type MergeOptimization = {
  id: string
  name: string
  createdAt: number
  goal: string
  prompts: string[]
  dimensions: MergeOptimizeDimension[]
  /** candidates in all */
  budget: number
  /** candidates per round */
  population: number
  seed: number
  /** The candidate whose recipe it starts from, or null for the working recipe */
  base: string | null
  status: 'running' | 'stopping' | 'complete' | 'failed' | 'cancelled'
  error: string | null
  trials: { candidate: string; round: number; values: number[]; score: number | null; scores: Record<string, number>; status: MergeTrialStatus; note: string | null }[]
  best: string | null
}

// ---- Presets and the page ------------------------------------------------------------------

/** A weights map the user kept under a name, for one architecture and component (studio/merge/presets.json). */
export type MergePreset = { id: string; name: string; architecture: MergeArchitectureId; component: MergeComponent; weights: MergeWeights; createdAt: number }
export type MergePresetLibrary = { schemaVersion: 1; kind: 'merge-presets'; presets: MergePreset[] }
export type MergeTab = 'build' | 'analyze' | 'test' | 'plot' | 'optimize' | 'candidates'
/** What the weight matrix shows under α: an analysis's per-cell numbers (`metric` of `source`), or nothing. */
export type MergeOverlay = {
  analysis: string | null
  metric: 'rel' | 'cos' | 'conflict' | 'tnorm' | 'coef' | 'r2' | 'activation' | 'region' | null
  source: string | null
  /** a trace overlay: the render whose activations (or, with `mask`, whose activations inside that region) the matrix shows */
  trace?: string | null
  mask?: string | null
  /** with a trace: another traced render the activations are set against */
  baseline?: string | null
}

export type MergeExperiment = {
  schemaVersion: 1
  kind: 'merge-experiment'
  id: string
  name: string
  createdAt: number
  updatedAt: number
  mergeKind: MergeKind
  /** null until the first source is added */
  architecture: MergeArchitectureId | null
  /** The image engine test renders run on (null: none) */
  engine: string | null
  sources: MergeSource[]
  /** Next letter index: letters are never reused */
  nextSource: number
  /** Block ids present per component, discovered from the base source's tensors */
  blocks: Partial<Record<MergeComponent, string[]>>
  recipe: MergeRecipe | null
  candidates: MergeCandidate[]
  tests: { prompts: MergeTestPrompt[]; setup: MergeTestSetup; columns: MergeTestColumn[] }
  saveForm: MergeSaveForm | null
  status: { goal: string; steps: { text: string; done: boolean }[] } | null
  view: {
    candidate: string | null
    compare: [string, string] | null
    /** the page's open tab, the selected graph operation (Build) and what the matrix overlays */
    tab?: MergeTab
    node?: string | null
    overlay?: MergeOverlay
  }
  /** Analyses run on this experiment (their results are files of their own: studio/merge/<id>/analyses/<analysisId>.json) */
  analyses?: MergeAnalysis[]
  plots?: MergePlot[]
  optimizations?: MergeOptimization[]
}
export type MergeLibrary = {
  schemaVersion: 1; kind: 'merge-library'
  experiments: { id: string; name: string; architecture: MergeArchitectureId | null; mergeKind: MergeKind; updatedAt: number; candidates: number }[]
  current: string | null
}
/** Live RAM residency of the merge engine (not stored). */
export type MergeResidency = {
  worker: MergeWorker; available: boolean; budget: number; reserve: number; used: number; hostAvailable: number
  entries: { key: string; tag: string; label: string; bytes: number; lastUsed: number; preview: 'int8' | 'full'; experiment: string | null; candidate: string | null }[]
}
/** The `merge:` model reference a candidate is known by in image engines: `merge:<experimentId>:<candidateId>`. */
export const MERGE_MODEL_PREFIX = 'merge:'
export const mergeModelName = (experiment: string, candidate: string) => `${MERGE_MODEL_PREFIX}${experiment}:${candidate}`
export function parseMergeModelName(name: string): { experiment: string; candidate: string } | null {
  if (!name.startsWith(MERGE_MODEL_PREFIX)) return null
  const [experiment, candidate] = name.slice(MERGE_MODEL_PREFIX.length).split(':')
  return experiment && candidate ? { experiment, candidate } : null
}
