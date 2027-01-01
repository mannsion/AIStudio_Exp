/**
 * Kinds and their ComfyUI folders (data; see docs/compatibility.md §2).
 *
 * `comfyFolderFor` gives the canonical folder weightroom writes new downloads into;
 * `kindFromComfyFolder` accepts every folder name ComfyUI itself reads from, including
 * older aliases (`unet`, `clip`, `animatediff_motion_lora`) and folders that map to the same
 * kind (`ultralytics`). Folder names not in this table give no kind claim (`claimsFromPath`
 * skips them) — this is deliberate for folders weightroom does not classify (custom-node model
 * folders such as `mvadapter`, `unirig`, `ultrashape`, `skintokens`, …) and for `diffusers`,
 * which is a *format* signal, not a kind one.
 */

import type { Kind, KindInfo, LoraVariant } from './types.ts'

export const KINDS: KindInfo[] = [
  { id: 'checkpoint', label: 'Checkpoint', comfyFolder: 'checkpoints' },
  { id: 'diffusion-model', label: 'Diffusion model', comfyFolder: 'diffusion_models' },
  { id: 'lora', label: 'LoRA', comfyFolder: 'loras' },
  { id: 'vae', label: 'VAE', comfyFolder: 'vae' },
  { id: 'text-encoder', label: 'Text encoder', comfyFolder: 'text_encoders' },
  { id: 'clip-vision', label: 'CLIP vision', comfyFolder: 'clip_vision' },
  { id: 'controlnet', label: 'ControlNet', comfyFolder: 'controlnet' },
  { id: 'embedding', label: 'Embedding', comfyFolder: 'embeddings' },
  { id: 'upscaler', label: 'Upscaler', comfyFolder: 'upscale_models' },
  { id: 'ipadapter', label: 'IP-Adapter', comfyFolder: 'ipadapter' },
  { id: 'detector', label: 'Detector', comfyFolder: 'ultralytics' },
  { id: 'segmentation', label: 'Segmentation', comfyFolder: 'sams' },
  { id: 'hypernetwork', label: 'Hypernetwork', comfyFolder: 'hypernetworks' },
  { id: 'style-model', label: 'Style model', comfyFolder: 'style_models' },
  { id: 'gligen', label: 'GLIGEN', comfyFolder: 'gligen' },
  { id: 'photomaker', label: 'PhotoMaker', comfyFolder: 'photomaker' },
  { id: 'motion-module', label: 'Motion module', comfyFolder: 'animatediff_models' },
  { id: 'vae-approx', label: 'VAE (approx)', comfyFolder: 'vae_approx' },
  { id: 'face-restore', label: 'Face restoration', comfyFolder: 'facerestore_models' },
  { id: 'face-analysis', label: 'Face analysis', comfyFolder: 'insightface' },
  { id: 'background-removal', label: 'Background removal', comfyFolder: 'background_removal' },
  { id: 'audio-encoder', label: 'Audio encoder', comfyFolder: 'audio_encoders' },
  { id: 'tts', label: 'Text-to-speech', comfyFolder: 'tts' },
  { id: 'model-patch', label: 'Model patch', comfyFolder: 'model_patches' },
  { id: 'latent-upscaler', label: 'Latent upscaler', comfyFolder: 'latent_upscale_models' },
  { id: 'llm', label: 'LLM', comfyFolder: null },
  { id: 'llm-projector', label: 'LLM projector', comfyFolder: null, ggufArchitectures: ['clip'], filePrefixes: ['mmproj'] },
  { id: 'other', label: 'Other', comfyFolder: null },
]

/** Every ComfyUI folder name (lowercase) that identifies a kind, including aliases. */
const COMFY_FOLDER_ALIASES: Record<string, Kind> = {
  checkpoints: 'checkpoint',
  diffusion_models: 'diffusion-model',
  unet: 'diffusion-model', // older ComfyUI folder name, same kind
  loras: 'lora',
  vae: 'vae',
  text_encoders: 'text-encoder',
  clip: 'text-encoder', // older ComfyUI folder name, same kind
  clip_vision: 'clip-vision',
  controlnet: 'controlnet',
  embeddings: 'embedding',
  upscale_models: 'upscaler',
  ipadapter: 'ipadapter',
  ultralytics: 'detector',
  sams: 'segmentation',
  hypernetworks: 'hypernetwork',
  style_models: 'style-model',
  gligen: 'gligen',
  photomaker: 'photomaker',
  animatediff_models: 'motion-module',
  animatediff_motion_lora: 'lora', // AnimateDiff motion LoRAs are LoRAs, not motion modules
  vae_approx: 'vae-approx',
  facerestore_models: 'face-restore',
  insightface: 'face-analysis',
  background_removal: 'background-removal',
  audio_encoders: 'audio-encoder',
  tts: 'tts',
  model_patches: 'model-patch',
  latent_upscale_models: 'latent-upscaler',
}

/** The kind a GGUF `general.architecture` names on its own (`clip` → an mmproj projector), else null. */
export function kindFromGgufArchitecture(architecture: string): Kind | null {
  const lower = architecture.toLowerCase()
  return KINDS.find((kind) => kind.ggufArchitectures?.includes(lower))?.id ?? null
}

/** The kind a file name's prefix names (`mmproj-…` → an LLM projector), else null. */
export function kindFromFileName(fileName: string): Kind | null {
  const lower = fileName.toLowerCase()
  return KINDS.find((kind) => kind.filePrefixes?.some((prefix) => lower === prefix || new RegExp(`^${prefix}[-_.]`).test(lower)))?.id ?? null
}

export function getKind(id: Kind): KindInfo | undefined {
  return KINDS.find((k) => k.id === id)
}

export function comfyFolderFor(kind: Kind): string | null {
  return getKind(kind)?.comfyFolder ?? null
}

export function kindFromComfyFolder(folder: string): Kind | null {
  return COMFY_FOLDER_ALIASES[folder.toLowerCase()] ?? null
}

/**
 * Civitai's `type` field (exact enum values, confirmed live against
 * `GET /api/v1/models?types=…` 2026-10-05: `Checkpoint`, `LORA`, `LoCon`, `DoRA`,
 * `TextualInversion`, `Hypernetwork`, `Controlnet`, `Upscaler`, `MotionModule`, `VAE`, `Poses`,
 * `Wildcards`, `Workflows`, `AestheticGradient`, `Other`; and the newer `TextEncoder`, `UNet`,
 * `CLIPVision`, `CLIP`, `Detection`, `LLM`, `VisionLanguage`, `ComfyWorkflows` from
 * `GET /api/v1/enums`, each queried live — Civitai's `LLM`/`VisionLanguage` models are the
 * language models image pipelines use as encoders). `LyCORIS` is handled defensively —
 * it is not a value the live API accepts as a `types` filter (confirmed: a 400), so Civitai
 * likely folds LyCORIS variants into `LORA`/`LoCon`/`DoRA` today, but older exports may still
 * carry it.
 */
const CIVITAI_TYPE_TO_KIND: Record<string, { kind: Kind; variant?: LoraVariant }> = {
  checkpoint: { kind: 'checkpoint' },
  lora: { kind: 'lora', variant: 'lora' },
  locon: { kind: 'lora', variant: 'locon' },
  dora: { kind: 'lora', variant: 'dora' },
  lycoris: { kind: 'lora', variant: 'unknown' },
  textualinversion: { kind: 'embedding' },
  vae: { kind: 'vae' },
  controlnet: { kind: 'controlnet' },
  upscaler: { kind: 'upscaler' },
  motionmodule: { kind: 'motion-module' },
  hypernetwork: { kind: 'hypernetwork' },
  unet: { kind: 'diffusion-model' },
  textencoder: { kind: 'text-encoder' },
  clip: { kind: 'text-encoder' },
  clipvision: { kind: 'clip-vision' },
  detection: { kind: 'detector' },
  llm: { kind: 'llm' },
  visionlanguage: { kind: 'llm' },
  comfyworkflows: { kind: 'other' },
  poses: { kind: 'other' },
  wildcards: { kind: 'other' },
  workflows: { kind: 'other' },
  aestheticgradient: { kind: 'other' },
  other: { kind: 'other' },
}

export function kindFromCivitaiType(type: string): { kind: Kind; variant?: LoraVariant } | null {
  return CIVITAI_TYPE_TO_KIND[type.toLowerCase()] ?? null
}

/**
 * What a Hub task (`pipeline_tag`) says the weights are, where it says something weightroom uses:
 * GGUF carries LLMs for llama.cpp and, for ComfyUI-GGUF, quantized diffusion models; a
 * transformers repo is a language model only for a language task (compatibility.md §4, HF card
 * evidence). Tasks not listed (classification, embeddings, …) say nothing.
 */
const HF_TASK_TO_KIND: Record<string, Kind> = {
  'text-to-image': 'diffusion-model',
  'image-to-image': 'diffusion-model',
  'image-text-to-image': 'diffusion-model',
  'text-to-video': 'diffusion-model',
  'image-to-video': 'diffusion-model',
  'image-text-to-video': 'diffusion-model',
  'text-generation': 'llm',
  'image-text-to-text': 'llm',
  'video-text-to-text': 'llm',
  'audio-text-to-text': 'llm',
  'any-to-any': 'llm',
  'text-to-speech': 'tts',
  'text-to-audio': 'tts',
  'audio-to-audio': 'audio-encoder',
}

export function kindFromHfTask(task: string | undefined): Kind | null {
  return task ? HF_TASK_TO_KIND[task] ?? null : null
}
