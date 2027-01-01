import type { LoraEntry } from '~/lib/image-inference/loras'
import type { H3Fixed } from '~/lib/video/h3-sampling'
import type { H3AudioRetention, H3Blocking, H3Control, H3ReferenceAudio, H3ReferencePicture, H3ReferenceVideo, H3Retention, H3Task, H3Words } from '~/lib/video/types'

/**
 * Everything MiniMax H3 can take for one generation, as data. `H3Spec` is the full spec of one H3
 * generation (the plan's "shot"); `compileSpec` (compile.ts) turns it into a workflow and its parameters. The shared `H3Clip`
 * (src/lib/video/types.ts) is the subset Video › Scratch uses.
 *
 * Keys in a spec are the caller's media keys (a media item id); the runner gets their bytes and facts by key.
 */

export type { H3AudioRetention, H3Blocking, H3Control, H3ReferenceAudio, H3ReferencePicture, H3ReferenceVideo, H3Retention, H3Task, H3Words }

/** Block-sparse attention with every setting the `BlockSparseAttention` node takes. */
export type H3SparseSettings = {
  /**
   * `sol-attn`: training-free, `value` is tau; `vsa`: FastH3 weights only, `value` is the keep percent; `sla`: SLA-trained weights,
   * `value` is the keep percent; `veda`: the learned Veda predictor (its own node, not `BlockSparseAttention`), `value` is the generated
   * sparsity percent (90 is the trained one), `predictor` the predictor file in `models/veda` and `referenceSparsity` the sparsity on
   * reference tokens (0 keeps references dense, the right choice with reference pictures)
   */
  method: 'sol-attn' | 'vsa' | 'sla' | 'veda'
  value: number
  predictor?: string | null
  referenceSparsity?: number | null
  /** the share of steps it acts on (0–1); before `start` and after `end` attention runs dense */
  start: number
  end: number
  /** H3 only: keep text/reference/audio key-values exact (`exact_kv`), and also run the target-audio query rows dense (`exact_kv_and_rows`, the default), or neither */
  sink: 'exact_kv_and_rows' | 'exact_kv' | 'off'
  /** transformer blocks that always run dense ("0, 1, 47-49"; '' for none) */
  denseBlocks: string
  /** 0–256 extra top-scoring tokens per query block (ignored by vsa) */
  extraTokens: number
  /** sequences shorter than this stay dense (default 12288) */
  minTokens: number
  /** log per shape whether it ran sparse or dense */
  verbose: boolean
}

/** Every sampling setting of one H3 generation. Presets fill these; a shot may override any field. */
export type H3Sampling = {
  /** the checkpoint's loader name in `diffusion_models` (any H3 checkpoint; a bf16, fp16 or fp8 file runs as its INT8 ConvRot copy) */
  model: string
  /** the `models/comfyui.json` stage holding `model` (fetched before the run), or null for a file Weightroom already holds */
  stage: string | null
  /** the LoRA stack, applied in order after the checkpoint; `stage` fetches a pinned LoRA first */
  loras: (LoraEntry & { stage?: string | null })[]
  steps: number
  sampler: string
  scheduler: string
  /** `MiniMaxH3SigmaShift`; null: the model's own (12 video / 3 audio) */
  shift: { video: number; audio: number } | null
  attention: 'kitchen' | 'pytorch'
  sparse: H3SparseSettings | null
  /** how big reference pictures enter the model: scaled to the canvas area (`match`) or up to a 2048 px short edge (`max`) */
  refDetail: 'match' | 'max'
  /** null: the engine's support files */
  files: { textEncoder: string | null; vae: string | null; audioVae: string | null }
  /** SaveVideo's H.264 crf; null: the workflow's default (18) */
  crf: number | null
  /** further `models/comfyui.json` stages a run fetches first (a LightVAE file named in `files.vae`, the Veda predictor, the anti-burn LoRA's stage is on the LoRA itself) */
  stages?: string[]
  /** the fields the user set themselves (a script's video settings): the lines rule and the speed rules leave them as set */
  fixed?: H3Fixed
}

/** A render preset: a full sampling setup for each checkpoint family (catalog `engines[minimax-h3].h3Presets`). */
export type H3Preset = { id: string; label: string; description: string; frames: H3Sampling; references: H3Sampling }

/**
 * A picture or a clip pinned at a frame. A picture pins one frame (`frame` -1 is the last frame); a clip (a video key) pins its
 * frames from `frame` on (trimmed to the 17k+5 grid), with its sound when `sound`.
 */
export type H3Pin = { key: string; frame: number; sound: boolean }

/** An audio clip pinned at a frame (a line to lip-sync, a song, a sound); cropped to the clip. */
export type H3AudioPin = { key: string; frame: number }

/** A reference video with how its tail is cut before it goes in (frames on the 17k+5 grid and a scale; null: sent as it is). */
export type H3SpecVideo = H3ReferenceVideo & { tail: { frames: number; scale: number } | null }

/**
 * The blocking track's own control: a layout control video code makes from the track (one colour per
 * entity, boxes interpolated over the frames, VACE style on white) at `strength` over `start`–`end` of the steps (defaults 0.9,
 * 0–0.7), and a depth control chained after it (`depth`, default strength 0.3): the staged set's depth video, one map per frame
 * (`compileSpec`'s `layout.depthVideo`), or, when the camera is pinned to the set plate (`camera.angle` 'plate'), the plate's depth
 * repeated for every frame; the video wins when both are given. Both need the Fun ControlNet patch; null: no blocking control.
 */
export type H3LayoutControl = { strength: number; start: number; end: number; depth: { strength: number; start: number; end: number } | null }

/** The full spec of one H3 generation: every input on every checkpoint, the words, the sampling and the seed. */
export type H3Spec = {
  /** which checkpoint family runs it: FL2VA (`frames`) or Ref2VA (`references`); the user's switch, never changed for them */
  task: H3Task
  /** the frame count on the 17k+5 grid at 24 fps (107–362 trained; 5–3600 the node takes) */
  frames: number
  width: number
  height: number
  /** the exact first and last frames: inputs of `MiniMaxH3ImageToVideo` on frames, guides at 0 and -1 on references */
  first: string | null
  last: string | null
  /** pictures and clips pinned at frames (either task) */
  pins: H3Pin[]
  /** audio pinned at frames (either task) */
  audioPins: H3AudioPin[]
  /** references only: up to 9 pictures, 3 videos, 3 audio clips, 12 files in all */
  pictures: H3ReferencePicture[]
  videos: H3SpecVideo[]
  audios: H3ReferenceAudio[]
  /**
   * a clip's last `frames` frames (with their sound when `sound`) pinned at frame 0; `latent` names the take's saved AV latent
   * (a media key of its `latent` side file) so the relay node carries the frames as latents instead of a re-encoded clip
   */
  continueFrom: { key: string; frames: number; sound: boolean; latent?: string | null } | null
  control: H3Control | null
  /** the blocking track the shot was planned on (the shot's `blocking`), the source of `layout`'s videos; null or absent: none */
  blocking?: H3Blocking | null
  /** the blocking track's own control (a layout video, and a depth plate when the camera is pinned to it); null: none */
  layout: H3LayoutControl | null
  words: H3Words
  sampling: H3Sampling
  seed: number
}

/** What the validator and the token counter need to know about a media key. */
export type H3MediaFacts = { kind: 'image' | 'video' | 'audio'; width?: number; height?: number; frames?: number; seconds?: number; hasAudio?: boolean }
export type H3MediaLookup = (key: string) => H3MediaFacts | null

/** DiT tokens of one generation by part (`parts` names each input: "reference video 1", "pin @ 120"…). */
export type H3TokenCount = { text: number; keyframes: number; references: number; audio: number; video: number; total: number; parts: { label: string; tokens: number }[] }

/** A spec compiled for ComfyUI (`compileSpec`). */
export type H3Compiled = {
  workflow: 'minimax-h3-fl2va' | 'minimax-h3-ref2va'
  /** every workflow parameter except the uploaded files */
  params: Record<string, string | number | boolean | LoraEntry[]>
  /**
   * uploaded files: workflow parameter (`first`, `guide_3`, `guide_clip_2`, `audio_guide_2`, `ref_4`, `ref_video_1`, `ref_audio_2`, `continue_clip`,
   * `continue_latent`, `control_video`, `control_mask`, `control_mask_video`, `control_source`, `control_depth_plate`, `control_depth_video`) → media key; a key of the form
   * `blocking:layout` names the layout video the runner makes from `spec.blocking` (no pool item)
   */
  files: Record<string, string>
  /** `models/comfyui.json` stages to fetch first: the engine's support stage, the model's, the LoRAs', the control patch's, the embeddings' */
  stages: string[]
  /** the exact prompt H3 gets */
  prompt: string
  tokens: H3TokenCount
  /** hard limits: non-empty means it cannot run */
  problems: string[]
  /** known behaviour, never a block */
  notes: string[]
  /** the words' warnings (speech budget, quoted speech, negatives, empty soundscape) and untrained lengths or sizes */
  warnings: string[]
}

/** One row of the capability table (§3.1), for the UI's help and the agent's docs. */
export type H3Capability = {
  id: string
  label: string
  tasks: H3Task[]
  /** where it lives in ComfyUI */
  node: string
  /** the spec field it fills */
  field: keyof H3Spec | 'words' | 'sampling'
  /** how many the workflows take */
  max: number | null
  help: string
}

/** A template: a partial spec with named holes the user fills from the pool (§3.2). */
export type H3Template = {
  id: string
  label: string
  description: string
  task: H3Task
  /** the holes, in the order the UI asks for them: a role ("first", "last", "pin", "picture", "video", "audio", "control-video", "mask", "source") and a label */
  holes: { id: string; role: 'first' | 'last' | 'pin' | 'picture' | 'video' | 'audio' | 'continue' | 'control-video' | 'mask' | 'source'; label: string; frame?: number | 'mid' | 'end'; use?: H3ReferenceVideo['use'] | H3ReferenceAudio['use'] }[]
  /** what the template sets besides the holes (frames, control type, words skeleton) */
  spec: Partial<Omit<H3Spec, 'sampling' | 'seed'>>
}

/** Machine rates the cost estimator learns from measured takes (src/lib/video/cost.ts). */
export type H3Rates = {
  /** seconds per step per PFLOP of linear work and per PFLOP of attention, by attention kind */
  linear: number
  attention: { kitchen: number; pytorch: number; sparse: number }
  /** fixed seconds per take: encoder, loads, VAE decode, encode, levelling */
  fixed: number
  /** seconds per 100 decoded frames at 1344×768 */
  decodePer100: number
  samples: number
}

/** The installed MiniMax H3 files Video › Scripts offers to pick from. */
export type H3Options = {
  checkpoints: { name: string; title: string; task: 'frames' | 'references' | 'unknown'; format: string; bytes: number | null; installed: boolean; stage: string | null }[]
  /** `nsfw`: the library marks it adult content (only listed while the workspace allows it) */
  loras: { name: string; title: string; trigger: string[]; strength: number | null; steps: number | null; shift: number | null; fit: 'any' | 'full-build' | 'unknown'; page: string | null; nsfw?: boolean }[]
}
