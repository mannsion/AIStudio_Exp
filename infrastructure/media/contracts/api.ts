/**
 * The media service's HTTP contract. Dependency-free: the service, Conductor's `media` engine plugin
 * and the desktop app (type-only) import it. Private behind the gateway at `<gateway>/media`; no auth (like ComfyUI).
 *
 * Scratch files belong to one job id and live until deleted:
 *   PUT    /files/:job/:name     body = the file (streamed) → { name, size }
 *   GET    /files/:job/:name     the file (streamed; Range supported)
 *   DELETE /files/:job           every scratch file of the job → { deleted: number }
 * Jobs:
 *   POST   /jobs                 MediaJobRequest → MediaJobStatus (idempotent by id)
 *   GET    /jobs/:id             MediaJobStatus
 *   GET    /jobs/:id/events      SSE `status` events (MediaJobStatus JSON) on every change until it ends
 *   POST   /jobs/:id/cancel      MediaJobStatus
 *   GET    /health               { ok: true, ffmpeg: string }
 * `lipsync` runs Rhubarb Lip Sync 1.14 instead of FFmpeg; its cues come back on the status and in its output file.
 */

/** A scratch file of the job, by name (no folders, no `..`). */
export type MediaFileName = string

export type MediaSize = { width: number; height: number }
export type MediaCodec = 'h264' | 'hevc' | 'av1'
/** `proxy`: fast, smaller (previews, the player); `final`: high quality for delivery; `intermediate`: near-lossless. */
export type MediaQuality = 'proxy' | 'final' | 'intermediate'

export type MediaProbe = {
  durationMs: number
  /** The first video stream; null for audio-only or images. */
  video: { codec: string; width: number; height: number; fps: number; frames: number | null; pixelFormat: string } | null
  audio: { codec: string; channels: number; sampleRate: number; durationMs: number | null } | null
  sizeBytes: number
  format: string
}

/** One clip of an assembly, in order. Trims are frame-exact at the clip's own rate. */
export type MediaClip = {
  input: MediaFileName
  /** Frames dropped from the start (1 drops the boundary frame a clip shares with the one before it). */
  trimStartFrames?: number
  trimEndFrames?: number
  /**
   * How the clip meets the previous one: `cut` (default), or `dissolve`: the clip starts `overlapFrames` output frames before
   * the previous one ends and the two crossfade over them, picture (`xfade`) and sound (`acrossfade`). For a continuation
   * whose opening frames repeat the previous clip's tail (H3 draws them again, never exactly), so the join has no jump.
   */
  transition?: 'cut' | 'dissolve' | 'xfade' | 'dip'
  /** `dissolve`, `xfade` and `dip`: the frames the two clips share (at least 1, fewer than either clip keeps). */
  overlapFrames?: number
  /** `xfade`: the FFmpeg xfade transition (`fade`, `wipeleft`, `slideup`, `circleopen`, `pixelize`, `zoomin`…; `MEDIA_XFADES` lists what the build takes). */
  xfade?: string
  /** `dip`: through black or white (the first half fades out, the second fades in). */
  dipColor?: 'black' | 'white'
  /** The sound's crossfade curve at this join (FFmpeg `acrossfade` curve names; default `tri`). */
  audioCurve?: string
  /** Playback speed, 0.25 to 4 (picture `setpts`, sound `atempo` steps keeping pitch); the clip's output length follows. */
  speed?: number
  /** Frames its last frame is held after it ends (picture `tpad` clone, sound silence). */
  freezeEndFrames?: number
  /** The clip's own sound gain in dB (-60 to 24). */
  gainDb?: number
  /** J and L cuts: its sound starts this many output frames before its picture (negative) or after it (positive), within the neighbours' lengths. */
  audioOffsetFrames?: number
}

/** A separate audio track mixed under the clips' own sound (music, ambience, voice-over, effects). */
export type MediaAudioTrack = {
  kind: 'dialogue' | 'music' | 'effects' | 'ambience' | 'voiceover'
  /** The track's gain in dB (-60 to 24). */
  gainDb?: number
  /** Pieces of audio (or the sound of videos) placed on the film's timeline. */
  clips: { input: MediaFileName; startMs: number; inMs?: number; outMs?: number; gainDb?: number; fadeInMs?: number; fadeOutMs?: number }[]
  /** Ducked under the clips' own sound (`sidechaincompress`): `amountDb` of reduction while it plays (0 to 40). */
  duck?: { amountDb: number }
}

/** A text card or lower third drawn over the film (`drawtext` with the service's bundled font). */
export type MediaTitle = { text: string; startMs: number; endMs: number; position: 'center' | 'lower-third' | 'top'; size: number; color: string; fadeMs?: number }

/** The xfade transitions the service accepts (FFmpeg 7.1's set). */
export const MEDIA_XFADES = [
  'fade', 'fadeblack', 'fadewhite', 'fadegrays', 'fadefast', 'fadeslow', 'dissolve', 'pixelize', 'distance', 'radial', 'zoomin',
  'wipeleft', 'wiperight', 'wipeup', 'wipedown', 'wipetl', 'wipetr', 'wipebl', 'wipebr',
  'slideleft', 'slideright', 'slideup', 'slidedown', 'smoothleft', 'smoothright', 'smoothup', 'smoothdown',
  'circlecrop', 'rectcrop', 'circleopen', 'circleclose', 'vertopen', 'vertclose', 'horzopen', 'horzclose',
  'diagtl', 'diagtr', 'diagbl', 'diagbr', 'hlslice', 'hrslice', 'vuslice', 'vdslice', 'hblur', 'squeezeh', 'squeezev',
  'hlwind', 'hrwind', 'vuwind', 'vdwind', 'coverleft', 'coverright', 'coverup', 'coverdown', 'revealleft', 'revealright', 'revealup', 'revealdown',
] as const

/** What `analyze` measured: loudness (EBU R128), silences and scene changes, in seconds. */
export type MediaAnalysis = {
  durationMs: number
  loudness: { integrated: number; truePeak: number; range: number } | null
  silences: [number, number][]
  sceneChanges: number[]
}

/** Rhubarb Lip Sync's mouth shapes: A–F the basic six (Preston Blair), G, H and X (idle) the extended ones. */
export type MediaMouthShape = 'A' | 'B' | 'C' | 'D' | 'E' | 'F' | 'G' | 'H' | 'X'
export const MEDIA_MOUTH_SHAPES: readonly MediaMouthShape[] = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'X']

/** What `lipsync` read: one mouth shape per span of the sound, in seconds, in order and back to back. */
export type MediaLipsync = { durationMs: number; cues: { start: number; end: number; shape: MediaMouthShape }[] }

export type MediaJobSpec =
  | { op: 'probe'; input: MediaFileName }
  | {
    op: 'frames'
    input: MediaFileName
    /** Times in seconds, or one frame every `every` seconds. */
    at: number[] | { every: number }
    /** Each frame scaled to fit inside this box (aspect kept). */
    size?: MediaSize
    /** One contact sheet instead of separate frames: tiles left to right, top to bottom. */
    sheet?: { columns: number; label?: boolean }
    /** Output name prefix: `<prefix>-<n>.png`, or `<prefix>.png` for a sheet. */
    output: string
  }
  | { op: 'thumbnail'; input: MediaFileName; at: number; size: MediaSize; output: MediaFileName }
  | { op: 'transcode'; input: MediaFileName; fps?: number; size?: MediaSize; codec: MediaCodec; quality: MediaQuality; output: MediaFileName }
  /** The clip's sound brought to `loudness` (EBU R128 loudnorm, re-encoded AAC at 48 kHz), its picture copied untouched; a clip without sound is copied. */
  | { op: 'normalize'; input: MediaFileName; loudness: MediaLoudness; output: MediaFileName }
  | {
    op: 'assemble'
    clips: MediaClip[]
    /** Output frame rate; clips at another rate are conformed (frames repeated or dropped, never blended). */
    fps: number
    /** Output size; clips are scaled to fit and padded (letterboxed) when their aspect differs. */
    size: MediaSize
    codec: MediaCodec
    quality: MediaQuality
    audio?: MediaAudioTrack[]
    /** `none` (default): the film is silent. `keep`: each clip's own audio is cut with its video (clips without audio get silence). */
    clipAudio?: 'none' | 'keep'
    /** Length-preserving dip fade at each cut, 0 to 2000 ms (default 0). */
    audioFadeMs?: number
    /** The film's sound brought to this loudness after the cuts (EBU R128 loudnorm); absent: left as the clips are. */
    loudness?: MediaLoudness
    /** Text cards and lower thirds. */
    titles?: MediaTitle[]
    /** Fade in from black at the start and out to black at the end (picture and sound), in frames. */
    fadeInFrames?: number
    fadeOutFrames?: number
    /** `crf` overrides the quality preset's (h264/hevc 0–51). */
    crf?: number
    /** Metadata tags written into the file (`title`, `comment`, `description`…; e.g. that it is machine-generated with MiniMax H3). */
    metadata?: Record<string, string>
    output: MediaFileName
  }
  /**
   * Still frames to a silent video: the PNGs in order, one output frame each at `fps` (frames are never dropped, repeated or blended);
   * `size` scales each to fit and pads it (centred). An .mp4; codec and quality as `transcode`. At most 1000 frames.
   */
  | { op: 'sequence'; frames: MediaFileName[]; fps: number; size?: MediaSize; codec: MediaCodec; quality: MediaQuality; output: MediaFileName }
  /** Loudness (`ebur128`), silences (`silencedetect`, `silenceDb` default -45, `silenceMs` default 400) and scene changes (`scdet`, `sceneThreshold` default 10) of a clip or audio file; the result is in the status's `analysis`. */
  | { op: 'analyze'; input: MediaFileName; silenceDb?: number; silenceMs?: number; sceneThreshold?: number }
  /** A waveform picture of the sound (`showwavespic`). */
  | { op: 'waveform'; input: MediaFileName; size: MediaSize; color?: string; output: MediaFileName }
  /** A piece of a file's sound as its own file (m4a, or wav when the name says so): `fromMs`–`toMs`, gain, fades, optionally levelled. */
  | { op: 'audio'; input: MediaFileName; fromMs: number; toMs: number; gainDb?: number; fadeInMs?: number; fadeOutMs?: number; loudness?: MediaLoudness; output: MediaFileName }
  /**
   * Mouth shapes of speech (Rhubarb Lip Sync 1.14) from a WAV (or Ogg Vorbis): `dialog` is the spoken text (up to 2000 characters),
   * which guides recognition; `recognizer` `pocketSphinx` (default, English) or `phonetic` (any language). The result is the
   * status's `lipsync` and the JSON file `output` (a MediaLipsync).
   */
  | { op: 'lipsync'; input: MediaFileName; dialog?: string; recognizer?: 'pocketSphinx' | 'phonetic'; output: MediaFileName }

/** An EBU R128 loudness target: integrated loudness in LUFS (-36 to -5) and the true peak ceiling in dBTP (-9 to 0). */
export type MediaLoudness = { integrated: number; truePeak: number }

export type MediaJobRequest = { id: string; spec: MediaJobSpec }

export type MediaJobState = 'queued' | 'running' | 'done' | 'failed' | 'cancelled'

export type MediaProgress = { frame: number; totalFrames: number | null; outTimeMs: number; speed: number | null }

export type MediaJobStatus = {
  id: string
  state: MediaJobState
  op: MediaJobSpec['op']
  progress: MediaProgress | null
  /** The files the job wrote (scratch names), in order. */
  outputs: { name: MediaFileName; size: number; mime: string }[]
  /** `probe` jobs: the result. */
  probe?: MediaProbe
  /** `analyze` jobs: the result. */
  analysis?: MediaAnalysis
  /** `lipsync` jobs: the result. */
  lipsync?: MediaLipsync
  /** A failed job's reason, with FFmpeg's last stderr lines. */
  error?: string
  startedAt: number | null
  finishedAt: number | null
}
