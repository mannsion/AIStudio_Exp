import type { SoundEngineMode } from '~/lib/engines/types'

/** Acoustic loudness normalization target for generated or processed clips. */
export type SoundNormalize = 'lufs-16' | 'lufs-14' | 'peak' | 'none'
export const SOUND_NORMALIZE_MODES: readonly SoundNormalize[] = ['lufs-16', 'lufs-14', 'peak', 'none']

/** Additional export audio container alongside canonical 24 kHz mono PCM16 WAV. */
export type SoundExportFormat = 'wav' | 'mp3' | 'flac' | 'ogg' | 'm4a'
export const SOUND_EXPORT_FORMATS: readonly SoundExportFormat[] = ['wav', 'mp3', 'flac', 'ogg', 'm4a']

export type SoundSampling = {
  doSample?: boolean
  temperature?: number
  topK?: number
  topP?: number
  repetitionPenalty?: number
  subtalkerDoSample?: boolean
  subtalkerTopK?: number
  subtalkerTopP?: number
  subtalkerTemperature?: number
  maxNewTokens?: number
  nonStreamingMode?: boolean
}

export type SoundPostProcess = {
  normalize?: SoundNormalize
  trimSilence?: boolean
  speed?: number
  fadeInMs?: number
  fadeOutMs?: number
  exportFormat?: SoundExportFormat
}

/** Inheritable setup shared across library defaults -> nested folders -> sessions (just like Image › Make scopes). */
export type SoundScopeConfig = {
  engine?: string
  variant?: string
  /** Optional Weightroom model folder override (e.g. a community fine-tune under `tts/qwen3-tts/...`); empty uses the engine's pinned official stage. */
  model?: string | null
  mode?: SoundEngineMode
  language?: string
  speaker?: string
  voiceId?: string | null
  instruct?: string
  normalize?: SoundNormalize
  trimSilence?: boolean
  sampling?: SoundSampling
}

export type SoundScopeLevel = { label: string; config: SoundScopeConfig; rules?: string[]; hiddenRules?: string[] }

export type SoundFolder = {
  id: string
  name: string
  description: string
  parent: string | null
  setup: SoundScopeConfig
  rules: string[]
  hiddenRules: string[]
  createdAt: number
  updatedAt: number
}

export type SoundLibrary = {
  version: 1
  defaults: SoundScopeConfig
  rules: string[]
  folders: SoundFolder[]
}

/** A reusable voice saved in the Workspace Voice Bank (designed via VoiceDesign, uploaded, or recorded). */
export type SoundVoice = {
  id: string
  name: string
  description: string
  /** Where this voice came from: Qwen3-TTS VoiceDesign, a session clip, or an uploaded/recorded sample. */
  origin: 'design' | 'upload' | 'record' | 'clip'
  engine: string
  /** Exact verbatim transcript spoken in `sample.wav` — required for full ICL voice cloning. */
  refText: string
  /** The VoiceDesign prompt that originally created this voice (if origin === 'design'). */
  designInstruct?: string
  language: string
  tags: string[]
  notes: string
  metrics: SoundAcousticMetrics
  /** Source session/clip if promoted from a Make session. */
  sourceSessionId?: string | null
  sourceClipId?: string | null
  createdAt: number
  updatedAt: number
}

/** Deterministic measurements computed on every sound clip (real WAV/FFmpeg numbers, never guessed). */
export type SoundAcousticMetrics = {
  seconds: number
  sampleRate: number
  channels: number
  peakDbfs: number
  rmsDbfs: number
  lufs: number
  leadingSilenceMs: number
  trailingSilenceMs: number
  clippedSamples: number
  /** 128 normalized peak magnitudes [0..1] for instant interactive SVG waveform rendering. */
  peaks: number[]
  generationSeconds?: number
  rtf?: number
  vramPeakGb?: number
  frames?: number
  codebooks?: number
  frameRateHz?: number
}

export type SoundDialogueCue = {
  index: number
  lineId: string
  speaker: string
  text: string
  startSec: number
  endSec: number
  durationSec: number
}

export type SoundClipOperation = 'custom' | 'design' | 'clone' | 'design-clone' | 'dialogue' | 'stitch' | 'process' | 'tokenize' | 'upload' | 'record'

export type SoundDialogueLineInput = {
  id?: string
  speakerLabel?: string
  mode: 'custom' | 'design' | 'clone'
  variant?: string
  modelPath?: string | null
  text: string
  language?: string
  speaker?: string
  instruct?: string
  voiceId?: string | null
  sourceClipId?: string | null
  refText?: string
  xVectorOnly?: boolean
  pauseAfterMs?: number
  gainDb?: number
  seed?: number | null
  sampling?: SoundSampling
}

export type SoundClipRecipe = {
  engine: string
  variant: string
  modelPath?: string | null
  mode: SoundClipOperation
  text: string
  language?: string
  speaker?: string
  voiceId?: string | null
  voiceName?: string | null
  sourceClipId?: string | null
  instruct?: string
  refText?: string
  xVectorOnly?: boolean
  seed?: number | null
  designSeed?: number | null
  sampling?: SoundSampling
  postprocess?: SoundPostProcess
  dialogueLines?: SoundDialogueLineInput[]
  sourceClipIds?: string[]
  trimStartSec?: number
  trimEndSec?: number
  crossfadeMs?: number
}

export type SoundClipSummary = {
  id: string
  sessionId: string
  label: string
  operation: SoundClipOperation
  engine: string
  variant: string
  text: string
  speakerLabel: string
  language: string
  seconds: number
  lufs: number
  peakDbfs: number
  clippedSamples: number
  peaks: number[]
  seed: number | null
  tags: string[]
  kept: boolean
  exportFormat?: SoundExportFormat | null
  createdAt: number
}

export type SoundClip = SoundClipSummary & {
  recipe: SoundClipRecipe
  metrics: SoundAcousticMetrics
  cues?: SoundDialogueCue[]
  notes?: string
  keptAt?: number | null
  parentClipId?: string | null
}

export type SoundTasteEntry = {
  at: number
  label: string
  operation: SoundClipOperation
  engine: string
  variant: string
  speakerLabel: string
  instruct?: string
  textExcerpt: string
}

export type SoundTaste = {
  kept: SoundTasteEntry[]
  yeeted: SoundTasteEntry[]
}

export type SoundSession = {
  id: string
  name: string
  concept: string
  description: string
  tags: string[]
  folder: string | null
  setup: SoundScopeConfig
  rules: string[]
  hiddenRules: string[]
  currentClipId: string | null
  clipCount: number
  keptCount: number
  taste: SoundTaste
  lastRunEnded?: { status: 'error' | 'cancelled'; error: string | null; at: number } | null
  createdAt: number
  updatedAt: number
}

export type SoundSessionSummary = {
  id: string
  name: string
  concept: string
  description: string
  tags: string[]
  folder: string | null
  engine: string
  variant: string
  clipCount: number
  keptCount: number
  currentClipId: string | null
  updatedAt: number
  createdAt: number
}

export type SoundLiveJob = {
  id: string
  sessionId: string
  operation: SoundClipOperation
  running: boolean
  phase: 'preparing' | 'queued' | 'running' | 'saving' | 'done' | 'error' | 'cancelled'
  stage: string
  progress: { value: number; max: number; unit?: 'bytes' } | null
  startedAt: number
  finishedAt: number | null
  error: string | null
}

/** One Weightroom-installed Qwen3-TTS (or sound engine) model folder discovered dynamically from Weightroom. */
export type InstalledSoundModel = {
  id: string
  name: string
  family: string | null
  kind: string
  /** View-relative path under `/models`, e.g. `tts/qwen3-tts/Qwen3-TTS-12Hz-1.7B-VoiceDesign`. */
  viewPath: string
  sizeBytes: number
  sourceRepo?: string
  official: boolean
  /** Inferred role/capability from Weightroom family (`design` | `custom` | `base` | `tokenizer` | `any`). */
  role: 'design' | 'custom' | 'base' | 'tokenizer' | 'any'
  variantHint: '1.7b' | '0.6b' | null
}

export type SoundEngineStatus = {
  engineId: string
  installed: InstalledSoundModel[]
  stages: Record<string, { present: boolean; title: string; viewPath: string }>
}

export type SoundGenerateInput = {
  sessionId: string
  engine?: string
  variant?: string
  modelPath?: string | null
  cloneModelPath?: string | null
  mode: SoundEngineMode
  text: string
  texts?: string[]
  language?: string
  speaker?: string
  instruct?: string
  voiceId?: string | null
  sourceClipId?: string | null
  refText?: string
  refLanguage?: string
  xVectorOnly?: boolean
  count?: number
  seed?: number | null
  designSeed?: number | null
  sampling?: SoundSampling
  postprocess?: SoundPostProcess
  label?: string
  tags?: string[]
  saveVoice?: { name: string; description?: string; tags?: string[]; notes?: string } | null
}

export type SoundDialogueInput = {
  sessionId: string
  label?: string
  engine?: string
  variant?: string
  lines: SoundDialogueLineInput[]
  crossfadeMs?: number
  seed?: number | null
  sampling?: SoundSampling
  postprocess?: SoundPostProcess
  keepLineClips?: boolean
  tags?: string[]
}

export type SoundProcessInput = {
  sessionId: string
  clipId: string
  label?: string
  trimStartSec?: number
  trimEndSec?: number
  postprocess: SoundPostProcess
}

export type SoundStitchInput = {
  sessionId: string
  label?: string
  clips: { clipId: string; trimStartSec?: number; trimEndSec?: number; pauseAfterMs?: number; gainDb?: number }[]
  crossfadeMs?: number
  postprocess?: SoundPostProcess
}

export type SoundReviewInput = {
  sessionId: string
  keep?: string[]
  unkeep?: string[]
  yeet?: string[]
}
