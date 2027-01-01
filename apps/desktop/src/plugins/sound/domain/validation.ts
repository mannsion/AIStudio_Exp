import type { SoundEngine, SoundEngineMode, SoundEngineVariant } from '~/lib/engines/types'
import type { SoundAcousticMetrics, SoundDialogueLineInput, SoundPostProcess, SoundSampling } from '../contracts/types'
import { SOUND_EXPORT_FORMATS, SOUND_NORMALIZE_MODES } from '../contracts/types'

/**
 * Pure deterministic validation & resolution for Qwen3-TTS (and any SoundEngine):
 * catches invalid mode/variant combinations, missing transcripts, out-of-range sampling values,
 * unknown speakers/languages, and provides reference-audio quality advisories before touching a GPU.
 */

export const SOUND_BOUNDS = {
  temperature: { min: 0.05, max: 2.0 },
  topK: { min: 1, max: 500 },
  topP: { min: 0.05, max: 1.0 },
  repetitionPenalty: { min: 0.8, max: 2.0 },
  maxNewTokens: { min: 64, max: 8192 },
  speed: { min: 0.5, max: 2.0 },
  fadeMs: { min: 0, max: 5000 },
  pauseMs: { min: 0, max: 10000 },
  crossfadeMs: { min: 0, max: 2000 },
  gainDb: { min: -24, max: 18 },
} as const

export function resolveVariant(engine: SoundEngine, requested?: string | null): SoundEngineVariant {
  const key = (requested ?? '').trim().toLowerCase()
  if (!key) return engine.variants.find((v) => v.id === engine.defaultVariant) ?? engine.variants[0]!
  const exact = engine.variants.find((v) => v.id.toLowerCase() === key || v.short.toLowerCase() === key || v.label.toLowerCase() === key)
  if (!exact) throw new Error(`Unknown ${engine.label} variant "${requested}". Available: ${engine.variants.map((v) => `${v.id} (${v.label})`).join(', ')}.`)
  return exact
}

export function resolveSpeaker(engine: SoundEngine, requested: string): string {
  const norm = requested.trim().toLowerCase().replace(/[\s-]+/g, '_')
  const match = engine.speakers.find((s) =>
    s.id.toLowerCase() === norm || s.label.toLowerCase() === requested.trim().toLowerCase() || s.id.toLowerCase().replace(/_/g, '') === norm.replace(/_/g, ''))
  if (!match) {
    throw new Error(`Unknown ${engine.label} speaker "${requested}". Built-in speakers: ${engine.speakers.map((s) => `${s.id} (${s.nativeLanguage})`).join(', ')}.`)
  }
  return match.id
}

const LANGUAGE_ALIASES: Record<string, string> = {
  auto: 'Auto', en: 'English', eng: 'English', zh: 'Chinese', cn: 'Chinese', mandarin: 'Chinese',
  ja: 'Japanese', jp: 'Japanese', ko: 'Korean', kr: 'Korean', de: 'German', fr: 'French',
  ru: 'Russian', pt: 'Portuguese', es: 'Spanish', it: 'Italian',
}

export function resolveLanguage(engine: SoundEngine, requested?: string | null): string {
  const raw = (requested ?? '').trim()
  if (!raw) return 'Auto'
  const mapped = LANGUAGE_ALIASES[raw.toLowerCase()] ?? raw
  const match = engine.languages.find((lang) => lang.toLowerCase() === mapped.toLowerCase())
  if (!match) throw new Error(`Unsupported ${engine.label} language "${requested}". Supported: ${engine.languages.join(', ')}.`)
  return match
}

export function checkSampling(sampling?: SoundSampling | null): SoundSampling {
  if (!sampling) return {}
  const checkRange = (name: string, value: number | undefined, bounds: { min: number; max: number }, integer = false) => {
    if (value === undefined) return
    if (!Number.isFinite(value) || value < bounds.min || value > bounds.max) {
      throw new Error(`${name} must be between ${bounds.min} and ${bounds.max} (got ${value}).`)
    }
    if (integer && !Number.isInteger(value)) throw new Error(`${name} must be a whole number.`)
  }
  checkRange('temperature', sampling.temperature, SOUND_BOUNDS.temperature)
  checkRange('topK', sampling.topK, SOUND_BOUNDS.topK, true)
  checkRange('topP', sampling.topP, SOUND_BOUNDS.topP)
  checkRange('repetitionPenalty', sampling.repetitionPenalty, SOUND_BOUNDS.repetitionPenalty)
  checkRange('subtalkerTemperature', sampling.subtalkerTemperature, SOUND_BOUNDS.temperature)
  checkRange('subtalkerTopK', sampling.subtalkerTopK, SOUND_BOUNDS.topK, true)
  checkRange('subtalkerTopP', sampling.subtalkerTopP, SOUND_BOUNDS.topP)
  checkRange('maxNewTokens', sampling.maxNewTokens, SOUND_BOUNDS.maxNewTokens, true)
  return sampling
}

export function checkPostProcess(post?: SoundPostProcess | null): SoundPostProcess {
  if (!post) return {}
  if (post.normalize && !SOUND_NORMALIZE_MODES.includes(post.normalize)) {
    throw new Error(`normalize must be one of: ${SOUND_NORMALIZE_MODES.join(', ')}.`)
  }
  if (post.exportFormat && !SOUND_EXPORT_FORMATS.includes(post.exportFormat)) {
    throw new Error(`exportFormat must be one of: ${SOUND_EXPORT_FORMATS.join(', ')}.`)
  }
  if (post.speed !== undefined && (!Number.isFinite(post.speed) || post.speed < SOUND_BOUNDS.speed.min || post.speed > SOUND_BOUNDS.speed.max)) {
    throw new Error(`speed must be between ${SOUND_BOUNDS.speed.min}× and ${SOUND_BOUNDS.speed.max}×.`)
  }
  if (post.fadeInMs !== undefined && (!Number.isFinite(post.fadeInMs) || post.fadeInMs < SOUND_BOUNDS.fadeMs.min || post.fadeInMs > SOUND_BOUNDS.fadeMs.max)) {
    throw new Error(`fadeInMs must be between 0 and ${SOUND_BOUNDS.fadeMs.max} ms.`)
  }
  if (post.fadeOutMs !== undefined && (!Number.isFinite(post.fadeOutMs) || post.fadeOutMs < SOUND_BOUNDS.fadeMs.min || post.fadeOutMs > SOUND_BOUNDS.fadeMs.max)) {
    throw new Error(`fadeOutMs must be between 0 and ${SOUND_BOUNDS.fadeMs.max} ms.`)
  }
  return post
}

export function validateGenerationRequest(input: {
  engine: SoundEngine
  variant: SoundEngineVariant
  mode: SoundEngineMode
  text: string
  texts?: string[]
  speaker?: string
  instruct?: string
  hasReference: boolean
  refText?: string
  xVectorOnly?: boolean
  count?: number
  maxTakes: number
  maxTextChars: number
  maxInstructChars: number
  sampling?: SoundSampling
  postprocess?: SoundPostProcess
}): { speaker?: string } {
  const { engine, variant, mode } = input
  if (!variant.modes.includes(mode)) {
    const capable = engine.variants.filter((v) => v.modes.includes(mode)).map((v) => v.id)
    throw new Error(`${engine.label} ${variant.label} does not support "${mode}" mode.${capable.length ? ` Switch variant to ${capable.join(' or ')}.` : ''}`)
  }
  const allTexts = input.texts?.length ? input.texts : [input.text]
  for (const item of allTexts) {
    const trimmed = item.trim()
    if (!trimmed) throw new Error('Text to speak cannot be empty.')
    if (trimmed.length > input.maxTextChars) throw new Error(`Text is ${trimmed.length} characters (limit ${input.maxTextChars}). Split into dialogue lines or shorter clips.`)
  }
  const instruct = (input.instruct ?? '').trim()
  if (instruct.length > input.maxInstructChars) {
    throw new Error(`Voice instruction is ${instruct.length} characters (limit ${input.maxInstructChars}).`)
  }
  if (mode === 'custom' && instruct && !variant.instruct) {
    throw new Error(`${engine.label} ${variant.label} does not support natural-language instruction control on CustomVoice. Switch variant to 1.7b or clear instruct.`)
  }
  if ((mode === 'design' || mode === 'design-clone') && !instruct) {
    throw new Error('Voice Design requires a voice description in instruct (gender, age, timbre, pacing, emotion).')
  }
  let speaker: string | undefined
  if (mode === 'custom') {
    if (!input.speaker?.trim()) throw new Error(`CustomVoice requires a speaker (${engine.speakers.map((s) => s.id).join(', ')}).`)
    speaker = resolveSpeaker(engine, input.speaker)
  }
  if (mode === 'clone') {
    if (!input.hasReference) throw new Error('Voice Clone needs a saved Voice Bank voice or a session clip as reference audio.')
    if (!input.xVectorOnly && !(input.refText ?? '').trim()) {
      throw new Error('Full ICL voice cloning requires refText (the exact transcript of the reference audio). Provide refText or enable xVectorOnly for transcript-free / cross-lingual cloning.')
    }
  }
  const count = input.count ?? 1
  if (!Number.isInteger(count) || count < 1 || count > input.maxTakes) {
    throw new Error(`count must be a whole number from 1 to ${input.maxTakes}.`)
  }
  checkSampling(input.sampling)
  checkPostProcess(input.postprocess)
  return { speaker }
}

export function validateDialogueLines(
  engine: SoundEngine,
  defaultVariant: SoundEngineVariant,
  lines: readonly SoundDialogueLineInput[],
  bounds: { maxLines: number; maxTextChars: number; maxInstructChars: number },
): void {
  if (!lines.length) throw new Error('Dialogue needs at least one line.')
  if (lines.length > bounds.maxLines) throw new Error(`Dialogue holds at most ${bounds.maxLines} lines (got ${lines.length}).`)
  for (const [index, line] of lines.entries()) {
    const at = `Line ${index + 1}`
    if (!line.text?.trim()) throw new Error(`${at}: text cannot be empty.`)
    if (line.text.trim().length > bounds.maxTextChars) throw new Error(`${at}: text exceeds ${bounds.maxTextChars} characters.`)
    const variant = line.variant ? resolveVariant(engine, line.variant) : defaultVariant
    if (line.mode === 'custom') {
      if (!line.speaker?.trim()) throw new Error(`${at}: CustomVoice line needs a speaker.`)
      resolveSpeaker(engine, line.speaker)
      if (line.instruct?.trim() && !variant.instruct) throw new Error(`${at}: ${variant.label} ignores instruct on CustomVoice; use 1.7b.`)
    } else if (line.mode === 'design') {
      if (!line.instruct?.trim()) throw new Error(`${at}: VoiceDesign line needs a voice description in instruct.`)
      if (line.instruct.trim().length > bounds.maxInstructChars) throw new Error(`${at}: instruct exceeds ${bounds.maxInstructChars} characters.`)
    } else if (line.mode === 'clone') {
      if (!line.voiceId && !line.sourceClipId) throw new Error(`${at}: clone line needs voiceId or sourceClipId.`)
    }
    if (line.language) resolveLanguage(engine, line.language)
    if (line.pauseAfterMs !== undefined && (line.pauseAfterMs < SOUND_BOUNDS.pauseMs.min || line.pauseAfterMs > SOUND_BOUNDS.pauseMs.max)) {
      throw new Error(`${at}: pauseAfterMs must be between 0 and ${SOUND_BOUNDS.pauseMs.max} ms.`)
    }
    if (line.gainDb !== undefined && (line.gainDb < SOUND_BOUNDS.gainDb.min || line.gainDb > SOUND_BOUNDS.gainDb.max)) {
      throw new Error(`${at}: gainDb must be between ${SOUND_BOUNDS.gainDb.min} and ${SOUND_BOUNDS.gainDb.max} dB.`)
    }
    checkSampling(line.sampling)
  }
}

/** Deterministic reference-audio advisories for Qwen3-TTS voice cloning (shown in UI and returned to Bit). */
export function cloneReferenceAdvisories(metrics: Pick<SoundAcousticMetrics, 'seconds' | 'clippedSamples' | 'peakDbfs' | 'leadingSilenceMs' | 'trailingSilenceMs'>): string[] {
  const notes: string[] = []
  if (metrics.seconds < 2.0) notes.push(`Reference is short (${metrics.seconds.toFixed(1)} s): Qwen3-TTS clones cleanest from 3–12 seconds of continuous speech.`)
  else if (metrics.seconds > 20.0) notes.push(`Reference is long (${metrics.seconds.toFixed(1)} s): trimming to a clean 5–12 second phrase improves clone focus and speed.`)
  if (metrics.clippedSamples > 10) notes.push(`Reference clips (${metrics.clippedSamples} clipped samples at ${metrics.peakDbfs.toFixed(1)} dBFS): artifacts may carry into the clone.`)
  if (metrics.peakDbfs < -26) notes.push(`Reference is very quiet (peak ${metrics.peakDbfs.toFixed(1)} dBFS): normalize it first for cleaner cloning.`)
  return notes
}
