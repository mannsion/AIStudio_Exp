import type { ImageAgentUse } from '~/lib/image-inference/config'
import type { RunParameters } from '~/lib/image-inference/loras'
import type { StoredPicture } from '~/lib/pictures/types'

/**
 * Model Studio · LoRA Forge: the shapes every part codes against. A session renders a concept with
 * LoRAs on a rack, dissects renders into features, traces which LoRA components pushed each feature, collects them into
 * signatures, and forges signatures into new LoRAs. Saving is the user's alone.
 */

/** Qwen-Image 2.1 LoRA targets per transformer block (comfy/ldm/qwen_image21/model.py), in trace row order. */
export const FORGE_MODULES = ['attn.to_q', 'attn.to_k', 'attn.to_v', 'attn.to_out.0', 'img_mlp.gate_up', 'img_mlp.out'] as const
export type ForgeModule = typeof FORGE_MODULES[number] | string
/** Qwen-Image 2.1 has 32 transformer blocks. */
export const FORGE_BLOCKS = 32

export type ForgeMode = 'explore' | 'dissect' | 'trace' | 'forge' | 'hunt'

/** One LoRA in play. `lora` is its ComfyUI loader name (or a forge inbox path for a virtual draft); `blocks` scales each
 * block (FORGE_BLOCKS numbers, null = all 1); `components` switches SVD components per module key
 * (`<block>.<module>` or `global.<module>`: indices that stay on; a module not listed keeps all). */
export type RackLora = {
  lora: string
  sha256: string
  /** the record's display name */
  name: string
  strength: number
  muted: boolean
  blocks: number[] | null
  components: Record<string, number[]> | null
}

/** A session's own setup: its model (empty inherits), steps, size and sampler, and the agent fields it sets (domain/forge-setup.ts). */
export type ForgeSetup = { model: string; steps: number | null; size: string | null; sampler: string | null; agent?: ImageAgentUse }

export type ForgeStatus = { goal: string; steps: { text: string; state: 'todo' | 'doing' | 'done' | 'skipped' }[]; at: number }

/** An explore or hunt task the agent carries across calls (like the scratchpad's try_loras). */
export type ForgeTask =
  | {
    kind: 'explore'; goal: string; budget: number; trials: ExploreTrial[]; pool: string[]; startedAt: number
    /** a mining run: how its LoRAs were picked and whether its best rack is forged into a LoRA when the search ends */
    mine?: ExploreMine
    /** the best render so far, kept through the whole search (older tasks have none) */
    best?: ExploreBest | null
    /** the rack the search started from: put back when it ends with nothing rated (older tasks have none) */
    startRack?: RackLora[]
  }
  | { kind: 'hunt'; hunt: string; startedAt: number }

export type ExploreTrial = { key: string; rack: { sha256: string; strength: number }[]; renders: string[]; score: number | null }

/** The best render of a search so far: the picture, its score and the exact recipe that made it. */
export type ExploreBest = {
  render: string
  score: number
  /** the trial (`ExploreTrial.key`) it came from */
  trial: string
  rack: { sha256: string; name: string; strength: number }[]
  seed: number
  at: number
}

/** A mining run (explore over LoRAs the user picked, to the end, then forged). */
export type ExploreMine = {
  /** how the LoRAs were picked, in words: `all 42 shelf LoRAs`, `shelf matching "ghost in the shell"`, `6 named LoRAs` */
  source: string
  /** forge the best rack into a draft LoRA when the search ends */
  forge: boolean
  /** the forging after the search, once it starts */
  forged?: ExploreForged
}

export type ExploreForged = {
  state: 'running' | 'done' | 'failed'
  /** the draft (ForgeDraft.id) the best rack was mined into */
  draft: string | null
  /** the share of the best render's LoRA push the draft keeps (0…1) */
  coverage: number
  /** the draft's preview on the best render's seed, and its score */
  preview: string | null
  previewScore: number | null
  error: string | null
}

export type SignatureSummary = { id: string; name: string; feature: string; components: number; causal: number | null }

export type ForgeSession = {
  schemaVersion: 1
  kind: 'forge-session'
  id: string
  name: string
  /** the engine line (lines.ts id, e.g. `qwen-image:qwen-image`) */
  line: string
  folder: string | null
  concept: { prompt: string; negative: string }
  setup: ForgeSetup
  rack: RackLora[]
  mode: ForgeMode
  selected: string | null
  task: ForgeTask | null
  lastTask: ForgeTask | null
  status: ForgeStatus | null
  signatures: Signature[]
  drafts: ForgeDraft[]
  createdAt: number
  updatedAt: number
}

export type ForgeRenderStatus = 'queued' | 'running' | 'complete' | 'failed' | 'cancelled'
export type ForgeRenderTag = 'explore' | 'ablation' | 'hunt' | 'preview' | 'manual'

export type ForgeRecipe = {
  prompt: string
  negative: string
  seed: number
  setup: ForgeSetup
  rack: RackLora[]
  /** a forge draft rendered as a virtual LoRA */
  draft?: string
}

export type ForgeRender = {
  schemaVersion: 1
  id: string
  session: string
  recipe: ForgeRecipe
  label: string
  workflow: string | null
  parameters: RunParameters
  image: { width: number; height: number } | null
  status: ForgeRenderStatus
  error: string | null
  scores: { concept: number | null; features: Record<string, number> }
  verdict: string | null
  features: Feature[]
  trace: { file: string; bytes: number; at: number } | null
  tags: ForgeRenderTag[]
  /** The picture's own record (src/lib/pictures): where it came from, its lineage, its vision and judge. Renders from before it read as generated. */
  picture?: StoredPicture
  createdAt: number
  finishedAt: number | null
}

/** The gallery line of a render (index.json). */
export type ForgeRenderSummary = Pick<ForgeRender, 'id' | 'label' | 'status' | 'image' | 'tags' | 'createdAt'> & {
  concept: number | null
  traced: boolean
  features: number
  loras: { name: string; strength: number }[]
  /** why it failed or stopped (older index lines have none) */
  error?: string | null
}

export type Feature = {
  id: string
  name: string
  /** the SAM 3 text prompt that segments it */
  phrase: string
  /** the mask's feature id when segmented (maskImage path), null = the whole image (global features) */
  mask: string | null
  score: number | null
  note: string
}

export type ComponentRef = { sha256: string; block: number | 'global'; module: string; k: number }

export type ComponentEvidence = { inside: number; outside: number; specificity: number; score: number; rho?: number; p?: number; ablation?: number }

export type Signature = {
  id: string
  name: string
  feature: string
  components: { ref: ComponentRef; scale: number; evidence: ComponentEvidence }[]
  source: { render: string } | { hunt: string }
  causal: { delta: number; spread: number; prompts: number } | null
  createdAt: number
}

export type ForgeDraftForm = { name: string; description: string; triggers: string[]; tags: string[]; strength: number; examples: string[] }

export type ForgeDraft = {
  id: string
  parts: { signature: string; scale: number }[]
  extra: { ref: ComponentRef; scale: number }[]
  /** null = exact (one rank per chosen component) */
  rank: number | null
  form: ForgeDraftForm
  previews: string[]
  saved: { record: string; at: number } | null
  createdAt: number
  updatedAt: number
}

/** The header of a trace file (`.json` beside the `.bin`): every array is little-endian f16 at `offset` bytes. */
export type TraceHeader = {
  version: 1
  loras: { sha256: string; name: string; strength: number; modules: { name: string; block: number | 'global'; rank: number }[] }[]
  steps: number
  /** the step index each bucket starts at */
  buckets: number[]
  grid: [number, number]
  /** feature ids in mask order ('' for none) */
  features: string[]
  arrays: TraceArray[]
}

/**
 * Arrays a trace holds (names are fixed):
 *   `push`       [lora, module, step]                 relative push ‖ΔY‖/‖Y‖ of the whole LoRA per module and step
 *   `inside`     [lora, module, k, bucket, feature]   push of component k inside each feature's mask (per masked token)
 *   `outside`    [lora, module, k, bucket]            push of component k outside every mask (per token)
 *   `spatial`    [lora, block, bucket, gy, gx]        push per block on the image grid
 * `module` indexes the flat module list of that LoRA (TraceHeader.loras[l].modules); k runs to that module's rank
 * (padded to the largest rank of the trace).
 */
export type TraceArray = { name: 'push' | 'inside' | 'outside' | 'spatial'; dtype: 'f16'; shape: number[]; offset: number }

/** A trait hunt: many renders rated on one trait, traced, then correlated. */
export type ForgeHunt = {
  schemaVersion: 1
  id: string
  trait: string
  rubric: string
  phrase: string
  prompts: string[]
  heldOut: string[]
  budget: number
  pool: string[]
  renders: string[]
  state: 'running' | 'analyzing' | 'done' | 'stopped' | 'failed'
  result: { signature: string | null; components: { ref: ComponentRef; rho: number; p: number; effect: number }[]; causal: Signature['causal'] } | null
  error: string | null
  createdAt: number
  updatedAt: number
}

/** What a LoRA was found to do, kept per sha256 in the workspace (never written into saved LoRAs). */
export type Fingerprint = {
  schemaVersion: 1
  sha256: string
  name: string
  traits: { feature: string; signature: string; session: string; components: number; score: number; at: number }[]
  updatedAt: number
}

/** The folder tree and lines' defaults (same shape idea as the scratchpad's image library). */
export type ForgeFolder = { id: string; name: string; line: string; parent: string | null; createdAt: number }
export type ForgeLibrary = { schemaVersion: 1; kind: 'forge-library'; folders: ForgeFolder[]; lines: Record<string, { setup: Partial<ForgeSetup> }> }

export type ForgeSessionSummary = Pick<ForgeSession, 'id' | 'name' | 'line' | 'folder' | 'mode' | 'createdAt' | 'updatedAt'> & { renders: number; cover: string | null }

export type ForgeCreate = { name: string; line: string; folder?: string | null; concept?: string }

/** A Save LoRA request (the user's form; the agent may only fill `form`). */
export type ForgeSave = { session: string; draft: string; form: ForgeDraftForm }

/** The spec `AIStudioForgeRuntime` takes (JSON): rack LoRAs as loader names with strengths, block scales and component masks. */
export type ForgeRuntimeSpec = {
  /** `components`: per module the components on (a module not listed keeps all of them, unless `only`: then only the listed
   * modules take part, as a draft's preview does) */
  loras: { name: string; strength: number; blocks?: number[]; only?: boolean; components?: Record<string, number[]>; scales?: Record<string, Record<string, number>> }[]
  trace?: { buckets: number; grid: number; features: string[] }
}

/** The spec `AIStudioForgeCompose` takes (JSON). */
export type ForgeComposeSpec = {
  sources: { name: string; sha256: string }[]
  components: { source: number; module: string; k: number; scale: number }[]
  rank: number | null
  metadata: Record<string, string>
  filename: string
}
