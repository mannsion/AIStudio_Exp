import type { MediaLoudness, MediaProbe, MediaSize } from '../../contracts/api.ts'
import { SpecError } from './names.ts'

/** Pure spec -> FFmpeg argv (no I/O). `-hide_banner -nostats -progress pipe:1 -y` are added by the runner. */
export type BuildContext = {
  /** The job's scratch folder; every name resolves inside it. */
  dir: string
  /** One probe per input, in `specInputs` order (needed for `every` sheets, trims from the end, progress totals). */
  probes?: MediaProbe[]
  /** A font file for sheet labels and titles; labels are skipped (titles refused) when absent. */
  fontFile?: string
}

export type Plan = {
  args: string[]
  /** Output scratch names, known up front. */
  outputs: string[]
  /** Outputs that are numbered by FFmpeg (`<prefix>-%d.<ext>`): the runner collects them after the run. */
  collect?: { prefix: string; ext: string }
  totalFrames: number | null
}

/** The sample rate every sound the service writes runs at. */
export const AUDIO_RATE = 48000

/** Seconds and other times in filter options, to the millisecond. */
export const num = (value: number) => String(Number(value.toFixed(3)))

/** Factors where three decimals would drift (speed, tempo). */
export const fine = (value: number) => String(Number(value.toFixed(6)))

export function positive(value: unknown, what: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) throw new SpecError(`${what} must be a positive number.`)
  return value
}

export function nonNegative(value: unknown, what: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) throw new SpecError(`${what} must be a number of 0 or more.`)
  return value
}

/** A finite number (an integer when asked) within `min`..`max`. */
export function within(value: unknown, min: number, max: number, what: string, integer = false): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max || (integer && !Number.isInteger(value))) {
    throw new SpecError(`${what} must be ${integer ? 'an integer' : 'a number'} from ${min} to ${max}.`)
  }
  return value
}

export function checkSize(size: MediaSize, what: string) {
  for (const key of ['width', 'height'] as const) {
    if (!Number.isInteger(size?.[key]) || size[key] < 1 || size[key] > 16384) throw new SpecError(`${what} ${key} must be an integer from 1 to 16384.`)
  }
}

export function checkLoudness(loudness: unknown) {
  const value = loudness as { integrated?: unknown; truePeak?: unknown } | null
  const inside = (number: unknown, min: number, max: number) => typeof number === 'number' && Number.isFinite(number) && number >= min && number <= max
  if (!value || !inside(value.integrated, -36, -5) || !inside(value.truePeak, -9, 0)) throw new SpecError('loudness is { integrated: -36 to -5 LUFS, truePeak: -9 to 0 dBTP }.')
}

/** EBU R128 loudness normalization of one stereo stream, back at the output rate (loudnorm works at 192 kHz inside). */
export const loudnormFilter = (loudness: MediaLoudness) => `loudnorm=I=${num(loudness.integrated)}:TP=${num(loudness.truePeak)}:LRA=11,aresample=${AUDIO_RATE}`

/** A colour for a filter option: `#RRGGBB[AA]` / `0xRRGGBB[AA]` or a plain colour name; nothing else gets into a filter string. */
export function colorArg(value: unknown, what: string): string {
  if (typeof value === 'string') {
    const hex = /^(?:#|0x)([0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/.exec(value)
    if (hex) return `0x${hex[1]!.toLowerCase()}`
    if (/^[a-zA-Z]{3,24}$/.test(value)) return value.toLowerCase()
  }
  throw new SpecError(`${what} must be a hex colour (#RRGGBB) or a colour name.`)
}

/** Escapes a path or text for use as a single-level filter option value (quoted by the caller). */
export function filterEscape(value: string): string {
  return value.replace(/\\/g, '\\\\').replace(/:/g, '\\:').replace(/'/g, "\\'")
}

/**
 * Escapes free text for an option value inside a `-filter_complex` graph. FFmpeg unescapes it twice, once as a filtergraph
 * description (where `[ ] , ; =` and the quote and backslash are special) and once as the filter's own options (`:`), so the
 * options level is escaped first and the graph level over it.
 */
export function graphEscape(value: string): string {
  return value.replace(/[\\':]/g, (char) => `\\${char}`).replace(/[\\'[\],;=]/g, (char) => `\\${char}`)
}

/** Scale to fit inside the box, aspect kept (even sides for video encoders when `even`). */
export function fitScale(size: MediaSize, even = false): string {
  return `scale=${size.width}:${size.height}:force_original_aspect_ratio=decrease${even ? ':force_divisible_by=2' : ''}`
}

export function frameCount(probe: MediaProbe | undefined): number | null {
  const video = probe?.video
  if (!video) return null
  if (video.frames !== null && video.frames > 0) return video.frames
  return video.fps > 0 && probe ? Math.round((probe.durationMs / 1000) * video.fps) : null
}

/** The audio codec arguments of a film or sound file written at the service's rate (Opus for .webm, AAC otherwise). */
export function filmAudioArgs(output: string): string[] {
  return ['-c:a', output.toLowerCase().endsWith('.webm') ? 'libopus' : 'aac', '-b:a', '192k', '-ar', String(AUDIO_RATE), '-ac', '2']
}
