import type { ControlType } from '../image-inference/control'
import type { RefineSettings } from '../image-inference/refine'
import type { FaceSettings } from '../image-inference/face'
import type { EngineDetail } from '../image-inference/detail'
import type { H3Aspect } from '../video/types'
import type { VisionPipeline } from '../vision/types'
import type { H3Preset } from '../h3/types'

/**
 * The engine core: what an engine is, independent of where it comes from (app/catalog `engines` or a
 * plugin manifest's `engines`) and independent of Weightroom's own vocabulary (families, kinds, formats
 * are copied here in Weightroom's ids so the app never imports Weightroom internals for engine facts).
 * Pure TS, no server imports — usable on client and server. See ./registry.ts for how engines are
 * assembled and read, and ../image-inference/prompting.ts for how an image engine is described to agents.
 */

/** tags: Danbooru-style tags; phrases: short concrete phrases; both comma-joined. prose: one descriptive paragraph. */
export type PromptStyle = 'prose' | 'tags' | 'phrases'

export const PROMPT_STYLES: readonly PromptStyle[] = ['tags', 'phrases', 'prose']

/** Whether prompts in this style are comma-separated pieces (tags or phrases) rather than sentences. */
export const commaSeparated = (style: PromptStyle) => style !== 'prose'


/** How to prompt one model family (a preset doc, resolved with its inheritance). */
export type ImagePreset = {
  id: string
  label: string
  /**
   * What the workspace tree and session chips call the engine line this preset is: an engine's own preset takes the engine's
   * `short` (app/catalog), a family preset its `## Short name` ("Illustrious"), else its label.
   */
  short: string
  /** The preset this one builds on (`## Extends`), or null: the engine line it nests under (src/lib/image-inference/lines.ts). */
  extends: string | null
  /** weightroom family ids it is for: a model whose family lineage contains one uses it. Empty for an engine's own preset. */
  families: string[]
  /** prose: sentences in one paragraph; tags: comma-separated tags. */
  style: PromptStyle
  /** Put in front of every prompt automatically, never repeated. */
  qualityTags: string[]
  /** Always in the negative prompt (engines with guidance). */
  negativeTags: string[]
  /** Workflow parameters every run sends (sampler, scheduler, cfg, clip layer). */
  sampling: Record<string, string | number>
  /** How to write a generation prompt, for the agent. */
  rules: string[]
  /** What the preset doc says about the models it is for, before its first section (their text encoder, how they read prompts). */
  about?: string
  /** A short prompt in the preset's style. */
  example?: string
  /** The prompt length it works best with, for editors: counted in words (prose) or tags. */
  length: { min: number; max: number; note: string }
}

/**
 * ControlNet for an engine (src/lib/image-inference/control.ts): the workflow a request with `control`
 * runs instead of `workflows.generate` (`editWorkflow` instead of `workflows.edit`; absent: the engine's edits take no
 * control), the control types its control model reads, the `models/comfyui.json` stage holding that model, and the
 * model's loader name (`control_model`). `typeParams` adds workflow parameters per control type (a union ControlNet's
 * mode, or another control model and its flags), merged over the defaults.
 */
export type EngineControl = { workflow: string; editWorkflow?: string; types: ControlType[]; stage: string; model: string; typeParams?: Partial<Record<ControlType, Record<string, string | number | boolean>>> }

/**
 * How an engine reads layout boxes (where each thing goes) in its prompt; src/lib/image-inference/layout.ts writes them.
 * `flux3`: a caption citing each element as `<id>`, a space, then a JSON array of rows with 0–1000 boxes (FLUX 3 Image);
 * `moss`: one JSON prompt with centre-origin pixel boxes (MOSS-Image's MOSSImageLayoutPrompt); `vgl`: Bria's structured prompt,
 * whose objects place things in words (FIBO 2.0 reads no numeric boxes).
 */
export type LayoutFormat = 'flux3' | 'moss' | 'vgl'

/** An engine's layout boxes: their format, whether edits take them, the most boxes one picture takes, and workflow parameters a run with a layout adds. */
export type EngineLayout = { format: LayoutFormat; edits: boolean; maxBoxes: number; params?: Record<string, string | number | boolean> }

/**
 * A LoRA an engine's edits add for one purpose (Qwen-Image's camera angles, a mannequin's angle, a pose taken from a mannequin),
 * with the words it was trained on and the pictures it wants. `words` may hold `{{azimuth}}`, `{{elevation}}` and `{{distance}}`,
 * filled from the tables: `azimuths` maps a camera azimuth in degrees (around the subject toward its LEFT, 90 its left profile; QMA's words are the camera's own: "right side view" is the camera swung to its right, which is the subject's left)
 * to the LoRA's words, `elevations` an elevation in degrees. `pictures` is the order the edit is given them in: `source` the
 * subject's picture, `mannequin` the rig's render at the target angle. `sampling` is what the LoRA's card runs it with.
 */
export type EngineHelper = {
  id: string
  label: string
  purpose: 'angle' | 'mannequin-angle' | 'pose-transfer'
  lora: { stage: string; name: string; strength: number }
  words: string
  azimuths?: Record<string, string>
  elevations?: Record<string, string>
  distance?: string
  pictures?: ('source' | 'mannequin')[]
  sampling?: { steps?: number; cfg?: number }
}

/** Edits follow a written instruction on the source image (Qwen edit). */
export type InstructionEditing = {
  mode: 'instruction'
  /** Variant that keeps the source frame (keep_frame), or null when the engine has none. */
  keepFrameWorkflow: string | null
  /** The edit model can read a second image (<image2>). */
  references: boolean
  /**
   * Variant that redraws only a mask's white region itself (its `mask` picture input; FIBO 2.0 greys the region and redraws it),
   * used for a masked edit with no references, guide or layout; absent: a masked edit is a whole edit whose masked part is kept.
   */
  maskWorkflow?: string | null
}

/** Edits re-draw the source image from a complete prompt (img2img) with a denoise strength. */
export type Img2ImgEditing = {
  mode: 'img2img'
  denoise: { min: number; max: number; default: number }
}

/** The engine takes no edits (Ideogram 4 is generate-only): no edit workflow, so no edit tool and no edit planning. */
export type NoEditing = { mode: 'none' }

export type ImageEditing = InstructionEditing | Img2ImgEditing | NoEditing

/** A model family an engine takes, in Weightroom's family ids: `is` exactly that family, `within` it or any descendant. */
export type EngineFamily = { is: string; fit: 'native' | 'compatible' } | { within: string; fit: 'native' | 'compatible' }

/** One kind of file an engine uses (its model, its LoRAs, its VAE, its text encoders…). */
export type EngineModelRole = {
  role: string // 'model' | 'lora' | 'vae' | 'text-encoder' …, unique per engine
  label: string // 'Checkpoint', 'Diffusion model', 'LoRA', 'VAE'
  kinds: string[] // Weightroom kind ids
  families: EngineFamily[]
  formats?: string[] // e.g. ['safetensors']; absent: any
  sources?: string[] // Weightroom source ids it comes from, e.g. ['hf']; absent: any
  folder?: string // ComfyUI loader folder (comfyui engines)
  required?: boolean // the workflows have no default for it (role 'model')
  nameHint?: string // only files whose name contains this token (case-insensitive, between non-alphanumerics or the name's ends) fit the role: one family spanning sizes, an engine running one
  offers?: { stage: string; adult?: boolean }[] // stages of infrastructure/configuration/models/comfyui.json offered as alternative downloads for the role (adult ones only where the workspace allows adult content)
  standardStage?: string // a stage of infrastructure/configuration/models/comfyui.json: role 'vae' the engine's support files (VAE, text encoders); role 'model' the workflow's default model, fetched when a run uses it
}

export type EngineBase = {
  id: string
  /** The engine's full name, "Qwen-Image 2.1" (app/catalog `engines`): the one source of every engine name in the app. */
  label: string
  /** Its abbreviation, "Qwen 2.1": the workspace tree, line chips and its own engine line. */
  short: string
  /** Where its files are placed by Weightroom (a Weightroom target id, e.g. `comfyui/krea2`). */
  target: string
  roles: EngineModelRole[]
  /**
   * The model licence everything made with the engine is under, when the app must show it: its name, a link, and the line the
   * UI shows wherever the engine is named (MiniMax H3's community licence asks that commercial use shows the model's name).
   */
  license?: { name: string; url: string; note: string } | null
  /** 'core' for app/catalog engines, the plugin id for a plugin's engine (set by the registry, never declared). */
  origin: string
}

/**
 * How an image engine runs its models fastest: the models it converts into the format it runs best (a Weightroom variant
 * recipe, `infrastructure/weightroom/packages/core/src/variants.json`: made once beside the model and used from then on),
 * ComfyUI's own cast on load for the models it does not convert, the attention kernel, and the size a run with no size of
 * its own may reach.
 */
export type EnginePerformance = {
  /** the Weightroom variant recipe a run's model is converted by first (`int8-convrot`); a model it cannot convert runs as it is */
  convert?: string
  /** ComfyUI's cast of the model's weights while it loads (UNETLoader `weight_dtype`), for models that are not converted */
  weightDtype?: 'default' | 'fp8_e4m3fn' | 'fp8_e4m3fn_fast' | 'fp8_e5m2'
  /** the attention kernel (ComfyUI's ModelAttentionBackend): Comfy Kitchen's INT8 attention, or PyTorch's */
  attention?: 'pytorch' | 'kitchen'
  /** a run with no size of its own is at most this many megapixels: a model's larger native size is scaled down, its shape kept */
  megapixels?: number
}

export type ComfyImageEngine = EngineBase & {
  runtime: 'comfyui-image'
  clipSkip?: { max: number }
  preferredFamily: string | null
  /** `enhance`: the engine's upscale-and-redraw workflow (Image Edit's enhance), for engines that have one; `edit` is absent when `editing` is 'none' */
  workflows: { generate: string; edit?: string; enhance?: string; /** draws a new picture with up to three reference pictures (Video › Scripts' pictures) */ keyframe?: string }
  editing: ImageEditing
  guidance: boolean
  /**
   * The most prompt tokens the engine's text encoder was made to read (Qwen-Image 2.x: 1,000, its technical report); a
   * longer prompt is sent back to be compressed, never cut (plan.ts `withinPromptCap`). Absent: no cap.
   */
  promptTokens?: number
  /**
   * The shape a run with no size of its own gets: MiniMax H3's canvas of this aspect at the model's own size (`engineSizes`,
   * `sizeAtModelScale`; Qwen-Image "16:9": 2688×1536 at its native 2K), so its pictures become a video's first frame
   * unstretched. Absent: the model's native size.
   */
  defaultAspect?: Exclude<H3Aspect, 'auto'>
  /** the stage of `models/comfyui.json` every run needs (text encoders, VAE) when no VAE role names one */
  support?: string
  performance?: EnginePerformance
  /** ControlNet; absent: the engine runs no control */
  control?: EngineControl
  /** Layout boxes the engine reads in its prompt; absent: none */
  layout?: EngineLayout
  /** LoRAs its edits add for one purpose (camera angles, mannequin angles, pose transfer); absent: none */
  helpers?: EngineHelper[]
  /**
   * The second pass (upscale and a light redraw, src/lib/image-inference/refine.ts) the engine's generate workflow runs: its
   * presence says the engine has one (the workflow declares the `refine_*` parameters), its value is the default a choice that
   * sets none uses. Absent: no second pass.
   */
  refine?: RefineSettings
  /**
   * The face pass (a detector finds the faces of the finished picture and each is redrawn at a size the model draws well,
   * src/lib/image-inference/face.ts) the engine's generate workflow runs after the second pass: its presence says the engine
   * has one (the workflow declares the `face_*` parameters), its value is the default a choice that sets none uses. Absent:
   * no face pass.
   */
  face?: FaceSettings
  /**
   * The detail pass (one body region found from the picture's pose, redrawn from a prompt of its own, optionally held to the
   * picture's own lines or a reference's, src/lib/image-inference/detail.ts): its generate and control workflows declare the
   * `detail_*` parameters, `workflow` redraws a region of a picture already made, and the rest are the defaults. Absent: none.
   */
  detail?: EngineDetail
}

/**
 * How a video engine makes one kind of take in one mode: the model and its stage of `models/comfyui.json` (fetched before
 * the first run that needs it), a LoRA the mode applies (fetched the same way), the steps of a draft and a final, the
 * sampler, and how it runs fastest: the flow shifts, the dense attention kernel and block-sparse attention.
 */
export type VideoTaskSetup = {
  stage: string
  model: string
  lora?: { stage: string; name: string; strength: number }
  steps: { draft: number; final: number }
  sampler: string
  scheduler: string
  /** MiniMaxH3SigmaShift's video and audio flow shifts; the model's own when unset */
  shift?: { video: number; audio: number }
  /** the dense attention kernel: Comfy Kitchen's INT8 attention, or PyTorch's */
  attention: 'pytorch' | 'kitchen'
  /** block-sparse attention: VSA at a keep percent (weights trained for it only), or training-free Sol-Attn at a threshold; `start` is the share of steps that stay dense */
  sparse?: { method: 'vsa' | 'sol-attn'; value: number; start: number }
}

/** One way a video engine makes takes: a shot that starts or ends on a picture (`frames`) and a shot made from reference pictures alone (`references`). */
export type VideoMode = { id: string; label: string; description: string; frames: VideoTaskSetup; references: VideoTaskSetup }

/**
 * A video engine run by ComfyUI's video container (MiniMax H3): a workflow from reference pictures (`generate`) and one for
 * shots that start or end on a picture (`frames`), its models and LoRAs, its support files (text encoder, VAEs) and its
 * modes (the first is the default).
 */
export type ComfyVideoEngine = EngineBase & {
  runtime: 'comfyui-video'
  preferredFamily?: string | null
  workflows: { generate: string; frames?: string }
  /** the stage of `models/comfyui.json` every run needs (text encoder, VAEs) */
  support: string
  modes?: VideoMode[]
  /** The H3 render presets: a full sampling setup for each checkpoint family (`H3Preset`, src/lib/h3/types.ts); Video › Scripts reads them */
  h3Presets?: H3Preset[]
  /** Fun ControlNet: the stage holding its model patch, the patch file the runs load, the control kinds it follows and its version ("2.0"); absent: the engine runs no control */
  control?: { stage: string; patch: string; types: string[]; version: string }
  /** Style embeddings: the stage holding them and their names (`minimaxh3_<name>`, written `embedding:<name>` in the words) */
  embeddings?: { stage: string; names: string[] }
  /** How a checkpoint a run names in place of the mode's runs: `convert`, the Weightroom variant recipe it runs as (made once) */
  performance?: Pick<EnginePerformance, 'convert'>
}

/**
 * An audio engine run by ComfyUI (MiniMax Music 3: a song from a caption and lyrics): its workflow, the stage every run needs
 * (text encoder, audio VAE), the sampling a song runs with unless the session sets its own, and the lengths it makes.
 */
export type ComfyAudioEngine = EngineBase & {
  runtime: 'comfyui-audio'
  workflows: { generate: string }
  /** the stage of `models/comfyui.json` every run needs (text encoder, audio VAE) */
  support: string
  /** KSampler's steps, cfg, sampler and scheduler; the text encoder's own cfg and top-k for the acoustic plan */
  sampling: { steps: number; cfg: number; sampler: string; scheduler: string; encoderCfg: number; topK: number }
  /** the song lengths it makes, in seconds (`max_duration`: the most it runs; the model may end a song earlier) */
  seconds: { min: number; max: number; default: number }
  performance?: Pick<EnginePerformance, 'convert'>
}

export type SoundEngineMode = 'custom' | 'design' | 'clone' | 'design-clone'
export type SoundEngineCapability = 'custom-voice' | 'voice-design' | 'voice-clone' | 'design-clone' | 'dialogue' | 'instruct' | 'x-vector' | 'tokenize'

export type SoundEngineSpeaker = {
  id: string
  label: string
  gender: 'female' | 'male'
  nativeLanguage: string
  dialect?: string
  description: string
}

export type SoundEngineVariant = {
  id: string
  label: string
  short: string
  description: string
  vramGb: number
  modes: SoundEngineMode[]
  /** Whether natural-language `instruct` style/emotion control is supported by this checkpoint scale. */
  instruct: boolean
  /** Weightroom manifest stages (`models/comfyui.json`) required per mode (`custom`, `design`, `clone`, `tokenizer`). */
  stages: Partial<Record<'custom' | 'design' | 'clone' | 'tokenizer', string>>
  /** Default Weightroom view-relative folder paths per mode (`tts/qwen3-tts/...`). */
  defaultModels: Partial<Record<'custom' | 'design' | 'clone' | 'tokenizer', string>>
}

export type SoundEngineSamplingDefaults = {
  doSample: boolean
  temperature: number
  topK: number
  topP: number
  repetitionPenalty: number
  subtalkerDoSample: boolean
  subtalkerTopK: number
  subtalkerTopP: number
  subtalkerTemperature: number
  maxNewTokens: number
  nonStreamingMode: boolean
}

/**
 * A local sound/TTS engine running on Conductor's `engine` lane with models managed by Weightroom (e.g. Qwen3-TTS):
 * declares its Weightroom target and roles (so Weightroom scopes Hugging Face search and lists installed checkpoints),
 * its container engine name, variants (1.7B flagship vs 0.6B lightweight), built-in speakers, languages and defaults.
 */
export type SoundEngine = EngineBase & {
  runtime: 'engine-sound'
  /** Conductor engine container name (`infrastructure/engines/<engine>` → `aistudio-engine-<engine>:local`). */
  engine: string
  /** Preferred Conductor card slot ('fast' | 'other' | 'cpu'). */
  card: 'fast' | 'other' | 'cpu'
  sampleRate: number
  languages: string[]
  speakers: SoundEngineSpeaker[]
  variants: SoundEngineVariant[]
  defaultVariant: string
  capabilities: SoundEngineCapability[]
  defaults: SoundEngineSamplingDefaults
}

export type Engine = ComfyImageEngine | ComfyVideoEngine | ComfyAudioEngine | SoundEngine

/**
 * A vision engine: where things are in a picture (YOLO + DWPose in the vision service). It has no Weightroom roles; it names
 * the compute service that runs it, the stage of `models/comfyui.json` holding its weights and the pipeline the app pushes
 * to the service (`PUT /pipeline`). Not part of `Engine`: image, video and audio code never sees it.
 */
export type VisionEngine = {
  id: string
  label: string
  /** Its abbreviation, like every engine's (app/catalog). */
  short: string
  runtime: 'vision'
  /** the service id (app/services, bootstrap startup.json) that runs the pipeline */
  service: string
  /** the stage of `models/comfyui.json` the weights come from, fetched by Weightroom into the `vision/` view folder */
  stage: string
  pipeline: VisionPipeline
  /** 'core' for app/catalog engines, the plugin id for a plugin's engine (set by the registry, never declared). */
  origin: string
}

/** Convenience accessors derived from roles so existing code keeps reading engine.model/.lora/.vae. */
export type ImageEngine = ComfyImageEngine & {
  model: { kind: string; folder: string; label: string; required: boolean }
  lora: { kind: string; folder: string }
  vae?: { kind: string; folder: string; standardStage: string }
  /** the engine's text-encoder role (FLUX 3 Klein, Moss Image, Anima): a run may load another encoder file than the workflow's own */
  textEncoder?: { kind: string; folder: string; nameHint?: string; offers: { stage: string; adult?: boolean }[] }
  /** the stage every run needs before it is submitted: the declared `support`, else the VAE role's standard stage */
  supportStage?: string
}

/** An audio engine with its roles read out: the model folder, the stage every run needs and the one holding its default model. */
export type AudioEngine = ComfyAudioEngine & {
  model: { kind: string; folder: string; label: string; required: boolean }
  supportStage: string
  /** the stage holding the engine's own model, fetched when a run names none */
  modelStage?: string
}

/** A video engine with its roles read out: the model (checkpoint) and LoRA folders and the stages a run needs. */
export type VideoEngine = ComfyVideoEngine & {
  model: { kind: string; folder: string; label: string; required: boolean }
  lora: { kind: string; folder: string }
  supportStage: string
  /** the stage holding the workflow's default model, fetched when a run names none */
  modelStage?: string
}
