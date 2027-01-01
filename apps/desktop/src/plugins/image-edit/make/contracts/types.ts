import type { RunParameters, LoraStep } from '~/lib/image-inference/loras'
import type { ImageEditChoice } from '~/lib/image-inference/config'
import type { RefineChoice } from '~/lib/image-inference/refine'
import type { FaceChoice } from '~/lib/image-inference/face'
import type { AgentMemory, AgentMessage } from '~/lib/agents/types'
import type { AgentSessionOverrides } from '~/lib/agents/overrides'
import type { StoredPicture } from '~/lib/pictures/types'
import type { CardUse, LoraPolicy, SetupLevel, SetupLevelRef } from '~/lib/picture-setup/types'
import type { JsonValue } from '~/lib/json'

/**
 * Image › Make: image generation in named sessions. A session is a conversation with the image agent plus a gallery of
 * every image it made, on any image engine: its setup (engine, model, LoRAs, …) is a mutable scope the agent and the user
 * change at will, and every image records the engine and setup it was made with. Each image keeps its full record in its
 * own metadata.json; the gallery only shows pictures and links to that record. Folders are plain groupings of sessions
 * (nested); a folder may still set setup fields and rules that its sessions inherit (domain/scopes.ts), and the workspace's
 * picture levels (`pictures.all`, `pictures.engines[engine]`: the per-engine presets) sit above everything.
 *
 * Layout inside the open workspace's store:
 *   scratch/image-library.json                                    folders (ImageLibrary)
 *   scratch/images/<session id>/session.json                      name, folder, concept, own setup, conversation
 *   scratch/images/<session id>/index.json                        gallery catalog (derived; rebuilt from metadata when missing)
 *   scratch/images/<session id>/images/<image id>/image.png
 *   scratch/images/<session id>/images/<image id>/metadata.json   everything about that image
 * Image ids are time-ordered UUIDs (lib/ids.ts), so newest-first is id order.
 */

type Size = { width: number; height: number }

/**
 * One level's image setup (a folder, a session): every field it sets overrides what it inherits, a field left out inherits
 * from the level above (domain/scopes.ts). `engine` picks the image engine (a registry id): a level that picks another
 * engine than the one above starts every engine-bound field over (lib/picture-setup ENGINE_BOUND), so the workspace's
 * preset for that engine applies under it. `model` '' is the engine's default model, `vae` '' the engine's standard VAE,
 * `size` null Auto (the model's native size), `refine` null the engine's default second pass (none for an engine without
 * one) and `{ mode: 'off' }` no second pass, `face` the same for the face pass, `edit` how edits run (the generation setup,
 * or an engine of their own).
 */
export type ScopeConfig = {
  engine?: string
  model?: string
  loras?: LoraStep[]
  /** Set once a stored strength 1 (the old hard default) became null, the LoRA page's recommendation; a 1 typed afterwards stays. */
  loraStrengthFollows?: boolean
  vae?: string | null
  /** '' (or null) the engine's standard text encoder, else an installed file (engines with a text-encoder role) */
  textEncoder?: string | null
  clipSkip?: number | null
  steps?: number | null
  /** ComfyUI sampler, scheduler, CFG and negative prompt (lib/picture-setup); null or absent: the recipe's. */
  sampler?: string | null
  scheduler?: string | null
  cfg?: number | null
  negative?: string | null
  refine?: RefineChoice | null
  face?: FaceChoice | null
  edit?: ImageEditChoice
  size?: Size | null
  /** How much of the model's Weightroom page the agent reads (lib/picture-setup); absent is all of it. */
  modelCard?: CardUse
  /** How much of each LoRA's page the agent reads; absent is all of it. */
  loraCards?: CardUse
  /** The user's own words on how the agent prompts this model from its card; absent or '' is none. */
  cardPrompting?: string
  /** Whether the agent may choose LoRAs, must keep the ones set, or runs without any; absent is its choice. */
  loraPolicy?: LoraPolicy
  /** Workflow parameters by name (lib/picture-setup `params`), each set on its own; absent takes the engine's defaults. */
  params?: Record<string, JsonValue>
}

/** A scope's setup with every field filled in (what it sets, else what it inherits, else the built-in default). */
export type ResolvedScopeConfig = {
  engine: string
  model: string
  loras: LoraStep[]
  vae: string | null
  textEncoder: string | null
  clipSkip: number | null
  steps: number | null
  sampler: string | null
  scheduler: string | null
  cfg: number | null
  negative: string | null
  refine: RefineChoice | null
  face: FaceChoice | null
  edit: ImageEditChoice
  size: Size | null
  modelCard: CardUse
  loraCards: CardUse
  cardPrompting: string
  loraPolicy: LoraPolicy
  params: Record<string, JsonValue>
}

export type SetupField = keyof ResolvedScopeConfig

/** An organizing folder: a plain grouping of sessions and subfolders, which inherit its setup fields and rules. */
export type ImageFolder = {
  id: string
  name: string
  description: string
  /** The folder it is in, or null at the root. */
  parent: string | null
  config: ScopeConfig
  /** Rules for everything in it, highest priority first. */
  rules: SessionRule[]
  /** Ids of rules from above that it turns off for everything in it. */
  hiddenRules: string[]
  createdAt: number
  updatedAt: number
}

/** scratch/image-library.json: the workspace's folders. Absent until the first is made. (Older documents' `lines` are ignored.) */
export type ImageLibrary = {
  schemaVersion: 1
  kind: 'image-library'
  revision: number
  folders: ImageFolder[]
}

/** A level that holds an image setup and rules: a folder or a session. */
export type ScopeKey = { kind: 'folder' | 'session'; id: string }
/** A scope as people read it: "Elves", "Elf rangers". */
export type ScopeRef = ScopeKey & { label: string }

/**
 * How one scope's setup comes together (domain/scopes.ts `scopeSetup`): the levels above it (the workspace's picture levels
 * for the engine in effect, then folders from the outermost), what it sets itself, what it would have without that
 * (`inherited`, with where each field comes from; a field no level sets is the built-in default and has no source) and the
 * result. `engine` is the engine the scope resolves on (its own, else `inheritedEngine`: what the levels above give, else the
 * app's default engine); `inherited` is resolved on `engine` too (a level above that chose another engine contributes only
 * what no engine owns), with `inherited.engine` = `inheritedEngine`.
 */
export type ScopeSetup = {
  engine: string
  inheritedEngine: string
  chain: SetupLevelRef[]
  own: ScopeConfig
  inherited: ResolvedScopeConfig
  sources: Partial<Record<SetupField, SetupLevelRef>>
  effective: ResolvedScopeConfig
}

/** A rule a scope inherits, with the level it comes from; `hidden` when this scope turned it off. */
export type InheritedRule = SessionRule & { from: ScopeRef; hidden: boolean }

/**
 * A scope's rules (domain/scopes.ts `scopeRules`): its own, those it inherits (rules a level above already turned off are
 * gone), the ids it turned off itself, and what applies, highest priority first: its own, then the nearest level's, up to
 * the line's defaults (`from` null for its own).
 */
export type ScopeRules = {
  own: SessionRule[]
  inherited: InheritedRule[]
  hidden: string[]
  effective: (SessionRule & { from: ScopeRef | null })[]
}

/**
 * A scope's setup and rules together, as the UI reads them (getScopeView). `levels` are the Make levels above the scope (its
 * folders, top first) as picture-setup levels; the workspace's picture levels sit above them.
 */
export type ScopeView = { scope: ScopeRef; setup: ScopeSetup; rules: ScopeRules; levels: SetupLevel[] }

export type ImageSettings = {
  steps: number
  /** null picks a new random seed for every generation. */
  seed: number | null
}

export type ImageSession = {
  schemaVersion: 1
  kind: 'image-session'
  id: string
  name: string
  description: string
  tags: string[]
  createdAt: number
  updatedAt: number
  /** Counts edits to the user-facing fields (name, description, concept, tags, settings). */
  revision: number
  /** The folder it sits in, or null (absent) at the root. */
  folder?: string | null
  /** What the session is for, in the user's words: the concept its images explore, the rater judges and learning is about. */
  concept?: string
  /** This session's own image setup (its engine among the fields) over what it inherits from its folders and the workspace's picture levels. A stored `pin` of an older session becomes `config.engine` on read. */
  config?: ScopeConfig
  /** Ids of inherited rules this session turned off. */
  hiddenRules?: string[]
  /** Defaults for new generations; a generation may override them. */
  settings: ImageSettings
  /** The image edits apply to when no other is named. */
  currentImageId: string | null
  /** Why the most recent run ended without an image (failed or cancelled, with its reason); cleared by the next finished image. */
  lastRunEnded?: { status: 'error' | 'cancelled'; error: string | null; at: number } | null
  messages: AgentMessage[]
  memory: AgentMemory
  /** Session-only knowledge the image agent learned (tool learn); absent until it learns something. */
  knowledge?: SessionKnowledge
  /** The user's image rules for this session, highest priority first (/rule add, /rules); absent until one is added. */
  rules?: SessionRule[]
  /** The running loop or learn task, or null when none runs. */
  task?: SessionTask | null
  /**
   * The task as it was when its turn ended (finished, stopped, or the turn ended under it), so a later request can carry on
   * where it left off: a loop or learn call toward the same goal or skill resumes its count, best image and scoreboard.
   */
  lastTask?: SessionTask | null
  /** Session-only overrides of the rendered agent (`/sysprompt`, `/tools`); absent until one is set. */
  overrides?: SessionOverrides
  /** What the user kept and yeeted in the gallery's former Keep/Yeet reviews: still read, no longer written. */
  taste?: SessionTaste
}

/** One image the user judged in a gallery review: kept (it stays) or yeeted (deleted; its record lives on here). */
export type TasteItem = {
  id: string
  label: string
  /** The prompt it was made with, shortened. */
  prompt: string
  /** What it was made with: engine, model and LoRA tree. */
  setup: string
  /** The newest rating it had, or null. */
  score: number | null
  at: number
}

/** The user's taste from gallery reviews (Keep/Yeet): the agent leans toward the keeps and away from the yeets, and the rater counts a repeat of a yeet as a problem. */
export type SessionTaste = { kept: TasteItem[]; yeeted: TasteItem[]; reviews: number; reviewedAt: number | null }

/** One of the user's image rules (/rule add), shown to the agent every turn and checked by the rater. */
export type SessionRule = { id: string; text: string }

/** What a knowledge entry (or applied knowledge) applies to; an empty list in any field means "any". */
export type KnowledgeScope = { engine: string | null; families: string[]; subjects: string[] }

/** A session-only lesson the agent learned (tool learn): what caused the improvement, not the scene it was learned on. */
export type KnowledgeEntry = {
  id: string
  /** What was learned, in a few words: "realistic skin", "hands", "pilot suit". */
  skill: string
  scope: KnowledgeScope
  setup: { model: string | null; loras: LoraStep[] } | null
  /** Prompt phrases that helped (use) or hurt (avoid). */
  prompt: { use: string[]; avoid: string[] }
  /** What made the difference, one line each, with evidence. */
  causes: string[]
  evidence: { score: number; target: number | null; attempts: number; image: string | null; note: string | null }
  /** 'untested': the alignment step invented this combination; a rated attempt confirms or corrects it. */
  status: 'learning' | 'learned' | 'untested'
  updatedAt: number
}

/** Session knowledge (learn, align): every entry whose scope fits a request applies at once (knowledge.ts `applicable`/`appliedKnowledge`). */
export type SessionKnowledge = {
  entries: KnowledgeEntry[]
  revision: number
  /** When the alignment step last rewrote the entries, or null before the first one. */
  alignedAt: number | null
  /** The entries before the most recent change, for undo (/memory); null before any change. */
  previous: KnowledgeEntry[] | null
}

/** A rated image of a task: its score and id. */
export type TaskAttempt = { score: number; image: string }

/**
 * How one setup (engine, model and LoRA tree) did during a rated task, so the agent can tell when the scores stalled
 * and whether another model did better: rated images, best, mean and last score, and images since its best improved.
 */
export type TaskSetupScore = { key: string; label: string; engine: string; model: string | null; images: number; best: number; mean: number; last: number; stale: number }

/**
 * One combination a LoRA search tried: its LoRAs (after the kept ones), the images it made with the search's seeds and
 * their scores. `inert`: its pictures came out byte for byte as without it, so it does nothing on this engine (its weights
 * do not fit); `skipped`: why it was passed over without a picture (a LoRA that sets its own steps, one no longer installed).
 */
export type LoraTrial = { key: string; label: string; loras: LoraStep[]; images: string[]; scores: number[]; mean: number | null; inert?: boolean; skipped?: string }

/** A running loop, learn task or LoRA search (tools loop/learn/try_loras/stop_task). */
export type SessionTask =
  /**
   * count null: an endless loop, until the user stops it (Stop, or stop_task when they say so). `rate`: every image is
   * scored; `learn`: a learning loop, whose scores also teach session knowledge (what moved them), for `subjects`.
   */
  | {
      kind: 'loop'; count: number | null; done: number; goal: string; rate: boolean; learn?: boolean; subjects?: string[]
      best?: TaskAttempt | null
      last?: TaskAttempt | null
      /** Rated images since the best last improved. */
      stale?: number
      setups?: TaskSetupScore[]
      /** The user asked to keep the model, LoRAs and engine: the loop improves through the prompt only. */
      keepSetup?: boolean
      startedAt: number
    }
  | {
      kind: 'learn'; skill: string; target: number; mode: 'auto' | 'manual'; scope: KnowledgeScope; attempts: number
      best: TaskAttempt | null
      /** The previous attempt (attribution compares each attempt with it), or null before the first. */
      last: TaskAttempt | null
      /** The image id waiting for the user's feedback card (manual mode), or null when none waits. */
      awaiting: string | null
      /** Rated attempts since the best last improved. */
      stale?: number
      setups?: TaskSetupScore[]
      /** The user asked to keep the model, LoRAs and engine: the attempts improve through the prompt only. */
      keepSetup?: boolean
      startedAt: number
    }
  /**
   * A LoRA search (try_loras): one combination of the session line's installed LoRAs per step, every one made from the same
   * `prompt` with the same `seeds` so only the LoRAs differ, rated against `goal`. `keep`: LoRAs every combination keeps
   * first (a turbo LoRA that sets the steps, a base the user wants); `candidates`: the LoRAs it tries, best fitting first;
   * count null: until the user stops it. Its winner becomes the session's LoRAs when it ends.
   */
  | {
      kind: 'loras'; goal: string; prompt: string; seeds: number[]; keep: LoraStep[]; candidates: string[]
      trials: LoraTrial[]; count: number | null; done: number
      best?: TaskAttempt | null
      startedAt: number
    }

/** The user's feedback card for a manual learn attempt (submitFeedback). */
export type LearnFeedback = { score: number; right: string; wrong: string }

/** Session-only overrides of the rendered agent (`/sysprompt`, `/tools`): core tools (generate, edit, look) stay locked on. */
export type SessionOverrides = AgentSessionOverrides

/** A verdict on an image against a goal, scored 0–10: the rater's (the turn's model looking at it) or the user's feedback card (`model: 'user'`). */
export type ImageJudgement = {
  goal: string
  score: number
  verdict: string
  strengths: string[]
  problems: string[]
  /** Prompt changes the judge suggests for the model in use. */
  fixes: string[]
  /** provider / model that judged. */
  model: string
  at: number
}

/** How an image came to be: generated, edited from another image, or uploaded from the user's files (no recipe to repeat). */
export type ImageOperation = 'generate' | 'edit' | 'upload'
export type ImageRunStatus = 'running' | 'complete' | 'error' | 'cancelled'

/** What asked for an image: an agent turn (with the user's request) or a direct action in the gallery. */
/** The user's guidance an agent image was made under: the session's concept, the rules in force (inherited ones with their source), the running task's goal. */
export type ImageBrief = { concept: string; rules: string[]; goal: string | null }

export type ImageOrigin =
  /** `request`: the user's words to the agent; `brief`: the guidance in force (absent on images made before it was kept). The agent's own prompt is `prompt`. */
  | { by: 'agent'; request: string | null; messageId: string | null; model: string | null; brief?: ImageBrief }
  | { by: 'user'; action: 'replay' | 'variation' }
  /** Copied in from another picture (`operation: 'upload'`; workflow, prompt and parameters empty); `filename` is the label it was copied under. Where it really came from is in `picture`. */
  | { by: 'upload'; filename: string }

export type ScratchImageFile = { file: 'image.png'; type: 'image/png'; width: number; height: number; bytes: number; sha256: string }

/** metadata.json: the full record of one image, stored beside it. */
export type ScratchImageMetadata = {
  schemaVersion: 1
  kind: 'scratch-image'
  id: string
  session: { id: string; name: string }
  status: ImageRunStatus
  operation: ImageOperation
  /** Short title, e.g. "Neon alley at night, wide". */
  label: string
  /** Descriptive tags from the session: subject, style, mood, … */
  tags: string[]
  /** The image engine (a registry id) the run used: the generation engine, or the edit engine of an edit; a replay or variation repeats its source's. Absent on uploads and on images made before it was recorded. */
  engine?: string
  /** Workflow file under infrastructure/comfyui/workflows. */
  workflow: string
  /** Exact text sent to the model. */
  prompt: string
  /** Exact non-image workflow parameters, including the seed actually used. */
  parameters: RunParameters
  /** The LoRA stack as the tree it was built from; `parameters.loras` keeps the flattened list. */
  loraTree?: LoraStep[]
  /** Edits: the image in this session the edit started from. */
  sourceImageId: string | null
  /** Edits: the second image of this session it took from (an object, person, style or background: "image 2"). */
  referenceImageId?: string | null
  /** Replays (same seed) and variations (new seed): the image repeated. */
  replayOf: string | null
  variationOf: string | null
  origin: ImageOrigin
  /** Set once the image is saved. */
  image: ScratchImageFile | null
  error: string | null
  createdAt: number
  finishedAt: number | null
  /** Verdicts on the image, oldest first. */
  judgements?: ImageJudgement[]
  /** The gallery's former Keep mark: still read from older images, no longer written or shown. */
  kept?: { at: number }
  /** Where the picture came from (origin, lineage) and its vision and judge records; images from before pictures carried metadata have none (`defaultStoredPicture` by operation). */
  picture?: StoredPicture
}

/** One gallery entry (index.json): enough to list, filter and page without opening every metadata file. */
export type ScratchImageSummary = {
  id: string
  sessionId: string
  status: ImageRunStatus
  operation: ImageOperation
  label: string
  tags: string[]
  /** The prompt, shortened for search and display. */
  prompt: string
  sourceImageId: string | null
  width: number | null
  height: number | null
  createdAt: number
  finishedAt: number | null
  /** The latest verdict's score, when it was rated. */
  score?: number
  /** The former Keep mark an older index still carries: read, no longer written or shown. */
  kept?: boolean
  /** The engine the image was made on (metadata `engine`): the gallery's engine tag and filter. */
  engine?: string
  /** The model it was made with (`parameters.model`, or `model_gguf`), when the run named one. */
  model?: string
}

export type ImageSessionSummary = Pick<ImageSession, 'id' | 'name' | 'description' | 'tags' | 'createdAt' | 'updatedAt' | 'currentImageId'> & {
  /** The engine the session itself sets (`config.engine`), null when it follows its folders and the workspace's default. */
  engine: string | null
  folder: string | null
  concept: string
  imageCount: number
  /** Newest finished image, for covers. */
  latestImageId: string | null
  running: boolean
}

/** A page of images, newest first; `nextCursor` continues after the last one. */
export type ScratchImagePage = {
  images: (ScratchImageSummary & { sessionName: string })[]
  nextCursor: string | null
  /** Matching finished images in total (of the snapshot, with `asOf`). */
  total: number
  /** Where the page starts in the list. */
  offset: number
  /** With `asOf`, how many matching images are newer than the snapshot (they arrived since); else 0. */
  newer: number
}

/** Where an image sits in a gallery's list (session-store `locate`), with its neighbours; `index` null when the list does not show it. */
export type ScratchImageLocation = {
  index: number | null
  total: number
  newer: number
  image: (ScratchImageSummary & { sessionName: string }) | null
  /** The newer neighbour. */
  previous: (ScratchImageSummary & { sessionName: string }) | null
  /** The older neighbour. */
  next: (ScratchImageSummary & { sessionName: string }) | null
}

/** A change to a session's user-facing fields (its setup changes through the scope: saveScopeConfig, the agent's tools). */
export type ImageSessionUpdate = {
  sessionId: string
  expectedRevision: number
  name?: string
  description?: string
  concept?: string
  tags?: string[]
  settings?: ImageSettings
}

/** A new session, at the root or in a folder; `engine` sets its own engine (`config.engine`), else it follows its folder and the workspace's default. */
export type ImageSessionCreate = {
  name: string
  engine?: string
  folder?: string | null
  concept?: string
  description?: string
  tags?: string[]
  settings?: ImageSettings
  /** Its own setup and rules from the start (the sessions agent sets them when it is asked to). */
  config?: ScopeConfig
  rules?: SessionRule[]
}
