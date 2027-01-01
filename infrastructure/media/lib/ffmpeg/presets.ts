import type { MediaCodec, MediaQuality } from '../../contracts/api.ts'
import { SpecError } from './names.ts'

type Preset = { encoder: string; quality: string[]; extra?: string[] }

/** Codec x quality -> encoder arguments. h264: final crf 16 slow, proxy crf 23 veryfast, intermediate crf 8 medium. */
export const presets: Record<MediaCodec, Record<MediaQuality, Preset>> = {
  h264: {
    final: { encoder: 'libx264', quality: ['-crf', '16', '-preset', 'slow'] },
    proxy: { encoder: 'libx264', quality: ['-crf', '23', '-preset', 'veryfast'] },
    intermediate: { encoder: 'libx264', quality: ['-crf', '8', '-preset', 'medium'] },
  },
  hevc: {
    final: { encoder: 'libx265', quality: ['-crf', '18', '-preset', 'slow'], extra: ['-x265-params', 'log-level=error'] },
    proxy: { encoder: 'libx265', quality: ['-crf', '26', '-preset', 'veryfast'], extra: ['-x265-params', 'log-level=error'] },
    intermediate: { encoder: 'libx265', quality: ['-crf', '10', '-preset', 'medium'], extra: ['-x265-params', 'log-level=error'] },
  },
  av1: {
    final: { encoder: 'libsvtav1', quality: ['-crf', '24', '-preset', '5'] },
    proxy: { encoder: 'libsvtav1', quality: ['-crf', '38', '-preset', '10'] },
    intermediate: { encoder: 'libsvtav1', quality: ['-crf', '12', '-preset', '6'] },
  },
}

/** The highest `crf` each encoder takes (x264 and x265 0-51, SVT-AV1 0-63). */
export const MAX_CRF: Record<MediaCodec, number> = { h264: 51, hevc: 51, av1: 63 }

/** The tags an mp4 or mov file keeps without `use_metadata_tags`; any other key needs it to be written. */
export const MP4_TAGS = new Set([
  'title', 'artist', 'album_artist', 'composer', 'album', 'date', 'comment', 'genre', 'copyright', 'grouping', 'lyrics', 'description',
  'synopsis', 'show', 'episode_id', 'network', 'keywords',
])

const FASTSTART = new Set(['mp4', 'm4v', 'mov'])

export function extension(name: string): string {
  const dot = name.lastIndexOf('.')
  return dot < 0 ? '' : name.slice(dot + 1).toLowerCase()
}

export type EncodeOptions = {
  /** Replaces the quality preset's `-crf`. */
  crf?: number
  /** Write tags outside `MP4_TAGS` into an mp4 or mov (`+use_metadata_tags`). */
  metadataTags?: boolean
}

/** Video encoder arguments for an output file: always yuv420p, +faststart for mp4/mov, hvc1 tag for HEVC in mp4. */
export function videoEncodeArgs(codec: MediaCodec, quality: MediaQuality, output: string, options: EncodeOptions = {}): string[] {
  const codecPresets = presets[codec]
  if (!codecPresets) throw new SpecError(`Unknown codec "${codec}".`)
  const preset = codecPresets[quality]
  if (!preset) throw new SpecError(`Unknown quality "${quality}".`)
  const ext = extension(output)
  if (!ext) throw new SpecError(`Output "${output}" needs a file extension.`)
  let tuning = preset.quality
  if (options.crf !== undefined) {
    if (!Number.isInteger(options.crf) || options.crf < 0 || options.crf > MAX_CRF[codec]) throw new SpecError(`crf must be an integer from 0 to ${MAX_CRF[codec]} for ${codec}.`)
    tuning = preset.quality.map((value, index) => (preset.quality[index - 1] === '-crf' ? String(options.crf) : value))
  }
  const args = ['-c:v', preset.encoder, ...tuning, ...(preset.extra ?? []), '-pix_fmt', 'yuv420p']
  if (codec === 'hevc' && FASTSTART.has(ext)) args.push('-tag:v', 'hvc1')
  if (FASTSTART.has(ext)) args.push('-movflags', options.metadataTags ? '+faststart+use_metadata_tags' : '+faststart')
  return args
}
