import { MEDIA_XFADES, type MediaAudioTrack, type MediaClip, type MediaJobSpec, type MediaProbe, type MediaTitle } from '../../contracts/api.ts'
import { AUDIO_RATE, type BuildContext, checkLoudness, checkSize, colorArg, filmAudioArgs, fine, frameCount, graphEscape, loudnormFilter, num, type Plan, positive, within } from './common.ts'
import { SpecError, validateName } from './names.ts'
import { MP4_TAGS, videoEncodeArgs } from './presets.ts'
import { tempoSteps } from './sound.ts'

type AssembleSpec = Extract<MediaJobSpec, { op: 'assemble' }>

const XFADES = new Set<string>(MEDIA_XFADES)

/** The curve names FFmpeg 7.1's `acrossfade` and `afade` take (`nofade` keeps both sounds whole over the overlap). */
export const AUDIO_CURVES = [
  'nofade', 'tri', 'qsin', 'esin', 'hsin', 'log', 'ipar', 'qua', 'cub', 'squ', 'cbr', 'par', 'exp', 'iqsin', 'ihsin', 'dese', 'desi', 'losi', 'sinc',
  'isinc', 'quat', 'quatr', 'qsin2', 'hsin2',
] as const
const CURVES = new Set<string>(AUDIO_CURVES)

const TRANSITIONS = new Set(['cut', 'dissolve', 'xfade', 'dip'])
const TRACK_KINDS = new Set(['dialogue', 'music', 'effects', 'ambience', 'voiceover'])
const POSITIONS = new Set(['center', 'lower-third', 'top'])
/** The longest filter graph a command line takes (one argument is capped at 128 KiB on Linux). */
const MAX_GRAPH_CHARS = 120000
const METADATA_KEY = /^[A-Za-z][A-Za-z0-9_-]{0,63}$/

/** Joins that overlap the two clips' pictures: a dissolve, an xfade or a dip. */
const blends = (clip: MediaClip | undefined) => clip?.transition === 'dissolve' || clip?.transition === 'xfade' || clip?.transition === 'dip'

/** The overlap is a crossfade of the sound for a dissolve or an xfade; a dip fades the sound out and in instead. */
const crossfades = (clip: MediaClip) => clip.transition === 'dissolve' || clip.transition === 'xfade'

/** The picture transition a join runs: `fade` (dissolve), the named xfade, or through black or white. */
const xfadeName = (clip: MediaClip) => clip.transition === 'xfade' ? clip.xfade! : clip.transition === 'dip' ? (clip.dipColor === 'white' ? 'fadewhite' : 'fadeblack') : 'fade'

// ---- validation

function validateClip(clip: MediaClip, index: number): void {
  if (!clip || typeof clip !== 'object') throw new SpecError('Every clip needs an input.')
  validateName(clip.input, 'clip input')
  if (clip.trimStartFrames !== undefined && (!Number.isInteger(clip.trimStartFrames) || clip.trimStartFrames < 0)) throw new SpecError('trimStartFrames must be an integer of 0 or more.')
  if (clip.trimEndFrames !== undefined && (!Number.isInteger(clip.trimEndFrames) || clip.trimEndFrames < 0)) throw new SpecError('trimEndFrames must be an integer of 0 or more.')
  const transition = clip.transition ?? 'cut'
  if (!TRANSITIONS.has(transition)) throw new SpecError('transition must be "cut", "dissolve", "xfade" or "dip".')
  if (blends(clip)) {
    if (index === 0) throw new SpecError(`The first clip has nothing to ${transition} from.`)
    if (!Number.isInteger(clip.overlapFrames) || clip.overlapFrames! < 1) throw new SpecError(`A ${transition} needs overlapFrames, an integer of 1 or more.`)
  } else if (clip.overlapFrames !== undefined) throw new SpecError('overlapFrames is only for a dissolve, xfade or dip.')
  if (transition === 'xfade') {
    if (typeof clip.xfade !== 'string' || !XFADES.has(clip.xfade)) throw new SpecError(`xfade must be one of the FFmpeg xfade transitions (fade, wipeleft, slideup, circleopen, pixelize, zoomin…), not "${clip.xfade}".`)
  } else if (clip.xfade !== undefined) throw new SpecError('xfade is only for transition "xfade".')
  if (transition === 'dip') {
    if (clip.dipColor !== undefined && clip.dipColor !== 'black' && clip.dipColor !== 'white') throw new SpecError('dipColor must be "black" or "white".')
  } else if (clip.dipColor !== undefined) throw new SpecError('dipColor is only for transition "dip".')
  if (clip.audioCurve !== undefined) {
    if (!blends(clip)) throw new SpecError('audioCurve is only for a dissolve, xfade or dip.')
    if (!CURVES.has(clip.audioCurve)) throw new SpecError(`audioCurve must be one of the FFmpeg curves (${AUDIO_CURVES.join(', ')}).`)
  }
  if (clip.speed !== undefined) within(clip.speed, 0.25, 4, 'speed')
  if (clip.freezeEndFrames !== undefined) within(clip.freezeEndFrames, 0, 100000, 'freezeEndFrames', true)
  if (clip.gainDb !== undefined) within(clip.gainDb, -60, 24, 'gainDb')
  if (clip.audioOffsetFrames !== undefined) within(clip.audioOffsetFrames, -100000, 100000, 'audioOffsetFrames', true)
}

function validateTrack(track: MediaAudioTrack, index: number): void {
  const what = `audio track ${index + 1}`
  if (!track || typeof track !== 'object') throw new SpecError(`${what} is not an object.`)
  if (!TRACK_KINDS.has(track.kind)) throw new SpecError(`${what} kind must be dialogue, music, effects, ambience or voiceover.`)
  if (track.gainDb !== undefined) within(track.gainDb, -60, 24, `${what} gainDb`)
  if (!Array.isArray(track.clips) || !track.clips.length) throw new SpecError(`${what} needs at least one clip.`)
  if (track.clips.length > 256) throw new SpecError(`${what} has more than 256 clips.`)
  for (const clip of track.clips) {
    validateName(clip?.input, `${what} clip input`)
    within(clip.startMs, 0, 1e9, `${what} startMs`)
    if (clip.inMs !== undefined) within(clip.inMs, 0, 1e9, `${what} inMs`)
    if (clip.outMs !== undefined) {
      within(clip.outMs, 0, 1e9, `${what} outMs`)
      if (clip.outMs <= (clip.inMs ?? 0)) throw new SpecError(`${what} outMs must be after inMs.`)
    }
    if (clip.gainDb !== undefined) within(clip.gainDb, -60, 24, `${what} clip gainDb`)
    if (clip.fadeInMs !== undefined) within(clip.fadeInMs, 0, 1e9, `${what} fadeInMs`)
    if (clip.fadeOutMs !== undefined) within(clip.fadeOutMs, 0, 1e9, `${what} fadeOutMs`)
    if (clip.outMs !== undefined && (clip.fadeInMs ?? 0) + (clip.fadeOutMs ?? 0) > clip.outMs - (clip.inMs ?? 0)) throw new SpecError(`${what} fades are longer than the piece.`)
  }
  if (track.duck !== undefined) within(track.duck?.amountDb, 0, 40, `${what} duck amountDb`)
}

function validateTitle(title: MediaTitle, index: number): void {
  const what = `title ${index + 1}`
  if (!title || typeof title !== 'object') throw new SpecError(`${what} is not an object.`)
  if (typeof title.text !== 'string' || !title.text.trim() || title.text.length > 500) throw new SpecError(`${what} text must be 1 to 500 characters.`)
  if ([...title.text].some((char) => char !== '\n' && (char < ' ' || char === '\u007f'))) throw new SpecError(`${what} text has a control character (only a line break is allowed).`)
  within(title.startMs, 0, 1e9, `${what} startMs`)
  within(title.endMs, 0, 1e9, `${what} endMs`)
  if (title.endMs <= title.startMs) throw new SpecError(`${what} endMs must be after startMs.`)
  if (!POSITIONS.has(title.position)) throw new SpecError(`${what} position must be center, lower-third or top.`)
  within(title.size, 8, 600, `${what} size`)
  colorArg(title.color, `${what} color`)
  if (title.fadeMs !== undefined) {
    within(title.fadeMs, 0, 1e9, `${what} fadeMs`)
    if (title.fadeMs * 2 > title.endMs - title.startMs) throw new SpecError(`${what} fades are longer than the title.`)
  }
}

/** Throws a SpecError for anything wrong in an assemble spec itself (names, ranges, combinations); lengths need probes, so those wait for the plan. */
export function validateAssemble(spec: AssembleSpec): void {
  if (spec.loudness !== undefined) checkLoudness(spec.loudness)
  if (spec.clipAudio !== undefined && spec.clipAudio !== 'none' && spec.clipAudio !== 'keep') throw new SpecError('clipAudio must be "none" or "keep".')
  if (spec.audioFadeMs !== undefined) within(spec.audioFadeMs, 0, 2000, 'audioFadeMs')
  if (!Array.isArray(spec.clips) || !spec.clips.length) throw new SpecError('assemble needs at least one clip.')
  spec.clips.forEach(validateClip)
  if (spec.audio !== undefined) {
    if (!Array.isArray(spec.audio) || spec.audio.length > 16) throw new SpecError('audio is a list of up to 16 tracks.')
    spec.audio.forEach(validateTrack)
    if (spec.audio.reduce((sum, track) => sum + track.clips.length, 0) > 512) throw new SpecError('The audio tracks have more than 512 clips in all.')
    if (spec.audio.some((track) => track.duck && track.duck.amountDb > 0) && spec.clipAudio !== 'keep') throw new SpecError('A ducked track needs the clips\' sound to listen to: set clipAudio to "keep".')
  }
  if (spec.titles !== undefined) {
    if (!Array.isArray(spec.titles) || spec.titles.length > 64) throw new SpecError('titles is a list of up to 64 titles.')
    spec.titles.forEach(validateTitle)
  }
  if (spec.fadeInFrames !== undefined) within(spec.fadeInFrames, 0, 100000, 'fadeInFrames', true)
  if (spec.fadeOutFrames !== undefined) within(spec.fadeOutFrames, 0, 100000, 'fadeOutFrames', true)
  if (spec.metadata !== undefined) {
    const entries = spec.metadata && typeof spec.metadata === 'object' && !Array.isArray(spec.metadata) ? Object.entries(spec.metadata) : null
    if (!entries || entries.length > 32) throw new SpecError('metadata is an object of up to 32 tags.')
    for (const [key, value] of entries) {
      if (!METADATA_KEY.test(key)) throw new SpecError(`Invalid metadata key "${key}": a letter, then letters, digits, "_" or "-" (64 at most).`)
      if (typeof value !== 'string' || value.length > 4000 || value.includes('\u0000')) throw new SpecError(`metadata "${key}" must be text of up to 4000 characters.`)
    }
  }
  positive(spec.fps, 'fps')
  checkSize(spec.size, 'size')
  validateName(spec.output, 'output')
  videoEncodeArgs(spec.codec, spec.quality, spec.output, encodeOptions(spec))
}

function encodeOptions(spec: AssembleSpec): { crf?: number; metadataTags?: boolean } {
  return {
    ...spec.crf !== undefined && { crf: spec.crf },
    ...spec.metadata && Object.keys(spec.metadata).some((key) => !MP4_TAGS.has(key.toLowerCase())) && { metadataTags: true },
  }
}

// ---- the picture

/**
 * One clip's picture: trim, optional speed, conform to the output rate, an optional held last frame, fit and pad. With sound,
 * joins or tracks every segment must hold exactly the frames the rest of the graph counts on (`exact`); `kept` is the clip's
 * output frames (its played frames `play` plus the held `freezeEndFrames`), null when the frame count is unknown.
 */
function clipChain(clip: MediaClip, probe: MediaProbe | undefined, spec: AssembleSpec, exact: boolean): { chain: string; kept: number | null; play: number | null } {
  const start = clip.trimStartFrames ?? 0
  const endTrim = clip.trimEndFrames ?? 0
  const speed = clip.speed ?? 1
  const hold = clip.freezeEndFrames ?? 0
  const source = frameCount(probe)
  let end: number | null = null
  if (endTrim > 0) {
    if (source === null) throw new SpecError(`Cannot trim the end of "${clip.input}": its frame count is unknown.`)
    end = source - endTrim
    if (end <= start) throw new SpecError(`Trims leave no frames in "${clip.input}".`)
  }
  const trim = start > 0 || end !== null
    ? [`trim=${[start > 0 ? `start_frame=${start}` : '', end !== null ? `end_frame=${end}` : ''].filter(Boolean).join(':')}`, 'setpts=PTS-STARTPTS']
    : ['setpts=PTS-STARTPTS']
  let play: number | null = null
  const rate = probe?.video?.fps
  if (source !== null && rate) play = Math.round(((end ?? source) - start) / rate / speed * spec.fps)
  const kept = play === null ? null : play + hold
  // `fps` again after the trim: it states the constant rate the trim leaves unknown, which `xfade` (FFmpeg 7.1) requires.
  // `tpad` adds one spare frame (or the held ones and a spare) so the trim to `kept` never comes up a frame short.
  const pin = kept !== null && (exact || hold > 0)
    ? [`tpad=stop_mode=clone:stop=${1 + hold}`, `trim=end_frame=${kept}`, 'setpts=PTS-STARTPTS', `fps=${num(spec.fps)}`]
    : hold > 0 ? [`tpad=stop_mode=clone:stop=${hold}`] : []
  const chain = [
    ...trim,
    ...(speed !== 1 ? [`setpts=PTS/${fine(speed)}`] : []),
    `fps=${num(spec.fps)}`,
    ...pin,
    `scale=${spec.size.width}:${spec.size.height}:force_original_aspect_ratio=decrease`,
    `pad=${spec.size.width}:${spec.size.height}:(ow-iw)/2:(oh-ih)/2`,
    'setsar=1',
    'format=yuv420p',
  ].join(',')
  return { chain, kept, play }
}

// ---- the clips' sound

type Fade = { seconds: number; curve: string }

/**
 * Where one clip's sound starts and ends in the film's joined sound, in output frames from the start of its picture: all of it, but
 * for a dip, which cuts at the middle of the overlap with a fade out and in of half of it (a dissolve or an xfade keeps both whole
 * and `acrossfade` blends them). A plain cut dips by `audioFadeMs` at each end where another clip joins.
 */
type Edge = { from: number; to: number; fadeIn: Fade | null; fadeOut: Fade | null }

function soundEdge(spec: AssembleSpec, index: number, kept: number): Edge {
  const clip = spec.clips[index]!
  const next = spec.clips[index + 1]
  const cutFade: Fade | null = (spec.audioFadeMs ?? 0) > 0 ? { seconds: spec.audioFadeMs! / 1000, curve: 'tri' } : null
  let from = 0
  let fadeIn: Fade | null = null
  if (index > 0) {
    if (clip.transition === 'dip') {
      from = clip.overlapFrames! / 2
      fadeIn = { seconds: from / spec.fps, curve: clip.audioCurve ?? 'tri' }
    } else if (!blends(clip)) fadeIn = cutFade
  }
  let to = kept
  let fadeOut: Fade | null = null
  if (next) {
    if (next.transition === 'dip') {
      to = kept - next.overlapFrames! / 2
      fadeOut = { seconds: next.overlapFrames! / 2 / spec.fps, curve: next.audioCurve ?? 'tri' }
    } else if (!blends(next)) fadeOut = cutFade
  }
  return { from, to, fadeIn, fadeOut }
}

/**
 * `atempo` takes no planar samples, so FFmpeg converts around it, and with `loudnorm` (which only runs at 192 kHz) later in the
 * graph it may move the sample rate up to there right after it: the sample counts of the `apad` and `atrim` that follow then mean
 * a quarter of the time and the film's sound is cut short. Pinning the segment back to the service's format right after the
 * tempo keeps every count at 48 kHz.
 */
const PINNED = `aformat=sample_fmts=fltp:sample_rates=${AUDIO_RATE}:channel_layouts=stereo`

/** A mix of delayed pieces can hand on a first timestamp that is not 0, which the filters after it and the encoder cannot place: number the samples again. */
const RENUMBER = 'asetpts=N/SR/TB'

const curveArg = (curve: string) => curve === 'tri' ? '' : `:curve=${curve}`

/** Silence of `samples` samples (for a clip with no sound, its held tail, or the slot of a clip whose sound is placed elsewhere). */
const silence = (duration: number, samples: number, tail: string) => `anullsrc=r=${AUDIO_RATE}:cl=stereo:d=${num(duration + 0.1)},atrim=end_sample=${samples},${tail}`

/**
 * One clip's own sound from `from` to `to` frames (of its picture), as filters: the source's sound at the clip's speed and gain,
 * its held tail silent, padded and cut to exactly `to - from` frames.
 */
function soundBody(spec: AssembleSpec, index: number, probe: MediaProbe, play: number, from: number, to: number): string[] {
  const clip = spec.clips[index]!
  const samples = Math.round((to - from) / spec.fps * AUDIO_RATE)
  const hold = clip.freezeEndFrames ?? 0
  const speed = clip.speed ?? 1
  const start = (clip.trimStartFrames ?? 0) / (probe.video?.fps || spec.fps)
  const sourceAt = start + from * speed / spec.fps
  // the sound after the clip's last played frame is silence while it holds, so it is cut where the played frames end
  const heard = hold > 0 && to > play ? Math.round((play - from) / spec.fps * AUDIO_RATE) : null
  return [
    `[${index}:a:0]aresample=${AUDIO_RATE}`,
    'aformat=sample_fmts=fltp:channel_layouts=stereo',
    'asetpts=PTS-STARTPTS',
    ...(sourceAt > 0 ? [`atrim=start=${num(sourceAt)}`, 'asetpts=PTS-STARTPTS'] : []),
    ...(speed !== 1 ? [...tempoSteps(speed), 'asetpts=PTS-STARTPTS', PINNED] : []),
    ...(clip.gainDb ? [`volume=${num(clip.gainDb)}dB`] : []),
    ...(heard !== null ? [`apad=whole_len=${heard}`, `atrim=end_sample=${heard}`, `apad=whole_len=${samples}`] : [`apad=whole_len=${samples}`, `atrim=end_sample=${samples}`]),
  ]
}

const fadeFilters = (duration: number, fadeIn: Fade | null, fadeOut: Fade | null) => {
  const inSeconds = fadeIn ? Math.min(fadeIn.seconds, duration / 2) : 0
  const outSeconds = fadeOut ? Math.min(fadeOut.seconds, duration / 2) : 0
  return [
    ...(inSeconds > 0 ? [`afade=t=in:d=${num(inSeconds)}${curveArg(fadeIn!.curve)}`] : []),
    ...(outSeconds > 0 ? [`afade=t=out:st=${num(duration - outSeconds)}:d=${num(outSeconds)}${curveArg(fadeOut!.curve)}`] : []),
  ]
}

/** Whether a clip's sound is moved against its picture (`audioOffsetFrames`): it is then left out of the joined sound and placed by `placedSound`. */
const moved = (clip: MediaClip, probe: MediaProbe | undefined) => (clip.audioOffsetFrames ?? 0) !== 0 && Boolean(probe?.audio)

/**
 * One clip's audio segment of the joined sound: its own sound between `edge.from` and `edge.to` (silence when it has none, or in
 * its held tail, or when its sound is moved), dipped at the cuts.
 */
function soundSegment(spec: AssembleSpec, index: number, probe: MediaProbe, kept: number, play: number): string {
  const clip = spec.clips[index]!
  const edge = soundEdge(spec, index, kept)
  const length = edge.to - edge.from
  if (length < 1) throw new SpecError(`The dips leave no sound in "${clip.input}".`)
  const duration = length / spec.fps
  const tail = `${RENUMBER}[a${index}]`
  const hold = clip.freezeEndFrames ?? 0
  if (!probe.audio || moved(clip, probe) || (hold > 0 && edge.from >= play)) return silence(duration, Math.round(duration * AUDIO_RATE), tail)
  return [...soundBody(spec, index, probe, play, edge.from, edge.to), ...fadeFilters(duration, edge.fadeIn, edge.fadeOut), tail].join(',')
}

/**
 * A clip's sound moved against its picture by `audioOffsetFrames` (negative: it starts before its picture, a J cut; positive: it
 * starts after it and runs on over the next clip, an L cut): the whole of its own sound, rigidly, placed on the film's timeline at
 * its picture's start plus the offset. It stays within the clips beside its own (not before the start of the previous clip's
 * picture or past the end of the next one's) and the film; the sound it leaves is silence in the joined sound. Faded at its edges
 * by `audioFadeMs`, and mixed with what plays there.
 */
function placedSound(spec: AssembleSpec, index: number, probe: MediaProbe, kept: number, play: number, starts: number[], kepts: number[], frames: number, label: string): string | null {
  const clip = spec.clips[index]!
  const begin = starts[index]! + clip.audioOffsetFrames!
  const finish = begin + kept
  const lower = index > 0 ? starts[index - 1]! : 0
  const upper = Math.min(frames, index < spec.clips.length - 1 ? starts[index + 1]! + kepts[index + 1]! : frames)
  const from = Math.max(begin, lower)
  const to = Math.min(finish, upper)
  if (to <= from) return null
  const duration = (to - from) / spec.fps
  const cut = from > begin || to < finish
  const edgeFade: Fade | null = (spec.audioFadeMs ?? 0) > 0 ? { seconds: spec.audioFadeMs! / 1000, curve: 'tri' } : null
  return [
    ...soundBody(spec, index, probe, play, 0, kept),
    ...(cut ? [`atrim=start=${fine((from - begin) / spec.fps)}:end=${fine((to - begin) / spec.fps)}`, 'asetpts=PTS-STARTPTS'] : []),
    ...fadeFilters(duration, edgeFade, edgeFade),
    ...(from > 0 ? [`adelay=${num(from / spec.fps * 1000)}:all=1`] : []),
    RENUMBER,
  ].join(',') + label
}

// ---- tracks, titles, fades

/**
 * How a ducked track's `amountDb` becomes a `sidechaincompress`: ratio 2 to 20 by the amount, the threshold set so the track drops
 * by that much while dialogue at about -18 dBFS RMS (a take levelled to -16 LUFS) plays, measured within half a dB from 3 to 40 dB
 * on FFmpeg's compressor (its RMS detector leans toward the peaks, so the reference sits 2 dB above the dialogue). A compressor,
 * so louder dialogue ducks more and quieter less.
 */
const DUCK_REFERENCE_DB = -16

function duckFilter(amountDb: number): string {
  const ratio = Math.min(20, Math.max(2, 1 + amountDb / 2))
  const excess = amountDb / (1 - 1 / ratio)
  const threshold = Math.min(1, Math.max(0.000977, 10 ** ((DUCK_REFERENCE_DB - excess) / 20)))
  return `sidechaincompress=threshold=${Number(threshold.toPrecision(3))}:ratio=${Number(ratio.toFixed(2))}:attack=20:release=400:makeup=1`
}

/** One piece of a track: cut from its file, gained, faded, then delayed to its place on the film's timeline. */
function trackClipChain(clip: MediaAudioTrack['clips'][number], input: number, probe: MediaProbe | undefined, label: string): string {
  if (probe && !probe.audio) throw new SpecError(`"${clip.input}" has no sound for an audio track.`)
  const from = (clip.inMs ?? 0) / 1000
  const sourceLength = probe ? (probe.audio?.durationMs ?? probe.durationMs) / 1000 : null
  const length = clip.outMs !== undefined ? clip.outMs / 1000 - from : sourceLength === null ? null : sourceLength - from
  const fadeIn = (clip.fadeInMs ?? 0) / 1000
  const fadeOut = (clip.fadeOutMs ?? 0) / 1000
  if (fadeOut > 0 && length === null) throw new SpecError(`Cannot fade out "${clip.input}": its length is unknown.`)
  return [
    `[${input}:a:0]aresample=${AUDIO_RATE}`,
    'aformat=sample_fmts=fltp:channel_layouts=stereo',
    'asetpts=PTS-STARTPTS',
    ...(from > 0 || clip.outMs !== undefined
      ? [`atrim=${[from > 0 ? `start=${num(from)}` : '', clip.outMs !== undefined ? `end=${num(clip.outMs / 1000)}` : ''].filter(Boolean).join(':')}`, 'asetpts=PTS-STARTPTS']
      : []),
    ...(clip.gainDb ? [`volume=${num(clip.gainDb)}dB`] : []),
    ...(fadeIn > 0 ? [`afade=t=in:d=${num(fadeIn)}`] : []),
    ...(fadeOut > 0 ? [`afade=t=out:st=${num(Math.max(0, length! - fadeOut))}:d=${num(fadeOut)}`] : []),
    ...(clip.startMs > 0 ? [`adelay=${num(clip.startMs)}:all=1`] : []),
  ].join(',') + label
}

/**
 * The separate tracks mixed with the clips' sound into `out`: each track's clips mixed on its own timeline and padded to the
 * film, ducked by `sidechaincompress` keyed on a copy of the clips' sound when asked, then everything summed with `amix`
 * (`normalize=0`: levels are the ones the spec says). Tracks that duck play whole when no clip has sound to listen to.
 */
function mixTracks(spec: AssembleSpec, ctx: BuildContext, parts: string[], sound: string | null, frames: number | null, out: string): void {
  const tracks = spec.audio!
  if (frames === null) throw new SpecError('Audio tracks need every clip length (probe the clips first).')
  const samples = Math.round(frames / spec.fps * AUDIO_RATE)
  const ducks = sound ? tracks.filter((track) => (track.duck?.amountDb ?? 0) > 0).length : 0
  let main = sound
  const keys: string[] = []
  if (sound && ducks > 0) {
    keys.push(...Array.from({ length: ducks }, (_, key) => `[key${key}]`))
    parts.push(`${sound}asplit=${ducks + 1}[amain]${keys.join('')}`)
    main = '[amain]'
  }
  let input = spec.clips.length
  let key = 0
  const mixed: string[] = []
  tracks.forEach((track, index) => {
    const pieces = track.clips.map((clip, piece) => {
      const label = `[t${index}c${piece}]`
      parts.push(trackClipChain(clip, input, ctx.probes?.[input], label))
      input++
      return label
    })
    const filters = [
      ...(pieces.length > 1 ? [`amix=inputs=${pieces.length}:normalize=0:duration=longest`] : []),
      ...(track.gainDb ? [`volume=${num(track.gainDb)}dB`] : []),
      PINNED,
      `apad=whole_len=${samples}`,
      `atrim=end_sample=${samples}`,
      RENUMBER,
    ]
    parts.push(`${pieces.join('')}${filters.join(',')}[t${index}]`)
    const amount = track.duck?.amountDb ?? 0
    if (sound && amount > 0) {
      parts.push(`[t${index}]${keys[key]}${duckFilter(amount)}[t${index}d]`)
      key++
      mixed.push(`[t${index}d]`)
    } else mixed.push(`[t${index}]`)
  })
  const sources = [...main ? [main] : [], ...mixed]
  parts.push(`${sources.join('')}${sources.length === 1 ? '' : `amix=inputs=${sources.length}:normalize=0:duration=first,`}${RENUMBER}${out}`)
}

/** `drawtext` for one title: where it sits, its colour and size, and an alpha ramp for its fades, gated to its own time. */
function titleFilter(title: MediaTitle, fontFile: string): string {
  const size = Math.round(title.size)
  const start = title.startMs / 1000
  const end = title.endMs / 1000
  const fade = (title.fadeMs ?? 0) / 1000
  const shadow = Math.max(1, Math.round(size / 24))
  const place = title.position === 'center'
    ? 'x=(w-text_w)/2:y=(h-text_h)/2'
    : title.position === 'top' ? 'x=(w-text_w)/2:y=h*0.08' : `x=w*0.07:y=h-text_h-h*0.12:box=1:boxcolor=0x000000@0.55:boxborderw=${Math.round(size * 0.4)}`
  const alpha = fade > 0 ? `:alpha='if(lt(t,${num(start + fade)}),(t-${num(start)})/${num(fade)},if(lt(t,${num(end - fade)}),1,(${num(end)}-t)/${num(fade)}))'` : ''
  return [
    `drawtext=fontfile=${graphEscape(fontFile)}`,
    `text=${graphEscape(title.text.trim())}`,
    'expansion=none',
    `fontsize=${size}`,
    `fontcolor=${colorArg(title.color, 'color')}`,
    place,
    `shadowx=${shadow}:shadowy=${shadow}:shadowcolor=0x000000@0.6`,
  ].join(':') + `${alpha}:enable='between(t,${num(start)},${num(end)})'`
}

// ---- the plan

/** Output arguments for the file's tags: only what the spec gives (the first input's own tags are dropped), keys validated. */
function metadataArgs(metadata: Record<string, string> | undefined): string[] {
  const entries = Object.entries(metadata ?? {})
  return entries.length ? ['-map_metadata', '-1', ...entries.flatMap(([key, value]) => ['-metadata', `${key}=${value}`])] : []
}

export function assemblePlan(spec: AssembleSpec, ctx: BuildContext): Plan {
  const n = spec.clips.length
  const keep = spec.clipAudio === 'keep'
  if (keep && (!ctx.probes || ctx.probes.length < n)) throw new SpecError('clipAudio needs probes')
  const tracks = spec.audio ?? []
  const titles = spec.titles ?? []
  if (titles.length && !ctx.fontFile) throw new SpecError('Titles need a font, and this service has none (MEDIA_FONT).')
  const withAudio = keep && spec.clips.some((_, i) => ctx.probes?.[i]?.audio)
  const audioOut = withAudio || tracks.length > 0
  const shifted = withAudio && spec.clips.some((clip, i) => moved(clip, ctx.probes?.[i]))
  // a join that blends builds the film join by join; plain cuts are one concat
  const pairwise = spec.clips.some((clip, i) => i > 0 && blends(clip))
  // a join counts its frames, and moved sounds, tracks and fades their place, so every segment holds exactly the frames it is counted as
  const exact = withAudio || pairwise || tracks.length > 0
  const fadeIn = spec.fadeInFrames ?? 0
  const fadeOut = spec.fadeOutFrames ?? 0
  const vStages = [titles.length ? 'title' : '', fadeIn || fadeOut ? 'fade' : ''].filter(Boolean)
  const aStages = audioOut ? [shifted ? 'shift' : '', tracks.length ? 'mix' : '', spec.loudness ? 'loud' : '', fadeIn || fadeOut ? 'fade' : ''].filter(Boolean) : []
  const vJoined = vStages.length ? '[vcut]' : '[out]'
  const aJoined = aStages.length ? '[acat]' : '[aout]'

  const args: string[] = []
  const parts: string[] = []
  const joined: string[] = []
  const kepts: number[] = []
  const plays: number[] = []
  let total: number | null = 0
  spec.clips.forEach((clip, i) => {
    args.push('-i', `${ctx.dir}/${clip.input}`)
    const probe = ctx.probes?.[i]
    const { chain, kept, play } = clipChain(clip, probe, spec, exact)
    parts.push(`[${i}:v:0]${chain}[v${i}]`)
    joined.push(`[v${i}]`)
    if (withAudio) {
      if (kept === null || play === null || !probe) throw new SpecError(`Cannot cut the audio of "${clip.input}": its frame count is unknown.`)
      parts.push(soundSegment(spec, i, probe, kept, play))
      joined.push(`[a${i}]`)
    }
    if (kept === null && pairwise) throw new SpecError(`Cannot join: the frame count of "${clip.input}" is unknown.`)
    kepts.push(kept ?? 0)
    plays.push(play ?? 0)
    total = total === null || kept === null ? null : total + kept
  })
  for (const track of tracks) for (const clip of track.clips) args.push('-i', `${ctx.dir}/${clip.input}`)

  let frames: number | null = total
  if (!pairwise) {
    parts.push(withAudio ? `${joined.join('')}concat=n=${n}:v=1:a=1${vJoined}${aJoined}` : `${joined.join('')}concat=n=${n}:v=1:a=0${vJoined}`)
  } else frames = joinParts(spec, parts, kepts, withAudio, vJoined, aJoined)

  // what follows the cuts: moved sounds, tracks under the sound, the film's loudness, then fades; titles, then fades on the picture
  let sound: string | null = withAudio ? aJoined : null
  const aLeft = [...aStages]
  const aLabel = (name: string) => {
    aLeft.shift()
    return aLeft.length ? `[a${name}]` : '[aout]'
  }
  if (shifted) {
    if (frames === null) throw new SpecError('A moved sound needs every clip length (probe the clips first).')
    const starts = filmStarts(spec, kepts)
    const placed: string[] = []
    spec.clips.forEach((clip, i) => {
      if (!moved(clip, ctx.probes?.[i])) return
      const label = `[s${i}]`
      const chain = placedSound(spec, i, ctx.probes![i]!, kepts[i]!, plays[i]!, starts, kepts, frames!, label)
      if (!chain) return
      parts.push(chain)
      placed.push(label)
    })
    const label = aLabel('shift')
    parts.push(placed.length ? `${sound}${placed.join('')}amix=inputs=${placed.length + 1}:normalize=0:duration=first,${RENUMBER}${label}` : `${sound}${RENUMBER}${label}`)
    sound = label
  }
  if (tracks.length) {
    const label = aLabel('mix')
    mixTracks(spec, ctx, parts, sound, frames, label)
    sound = label
  }
  if (audioOut && spec.loudness) {
    const label = aLabel('loud')
    parts.push(`${sound}${loudnormFilter(spec.loudness)}${label}`)
    sound = label
  }
  if (audioOut && (fadeIn || fadeOut)) {
    if (frames === null) throw new SpecError('Fades need every clip length (probe the clips first).')
    if (fadeIn + fadeOut > frames) throw new SpecError('The fade in and out are longer than the film.')
    const label = aLabel('fade')
    const filters = [
      ...(fadeIn ? [`afade=t=in:st=0:d=${num(fadeIn / spec.fps)}`] : []),
      ...(fadeOut ? [`afade=t=out:st=${num((frames - fadeOut) / spec.fps)}:d=${num(fadeOut / spec.fps)}`] : []),
    ]
    parts.push(`${sound}${filters.join(',')}${label}`)
    sound = label
  }
  let video = vJoined
  if (titles.length) {
    const label = vStages.length > 1 ? '[vtitle]' : '[out]'
    parts.push(`${video}${titles.map((title) => titleFilter(title, ctx.fontFile!)).join(',')}${label}`)
    video = label
  }
  if (fadeIn || fadeOut) {
    if (frames === null) throw new SpecError('Fades need every clip length (probe the clips first).')
    if (fadeIn + fadeOut > frames) throw new SpecError('The fade in and out are longer than the film.')
    const filters = [
      ...(fadeIn ? [`fade=t=in:s=0:n=${fadeIn}`] : []),
      ...(fadeOut ? [`fade=t=out:s=${frames - fadeOut}:n=${fadeOut}`] : []),
    ]
    parts.push(`${video}${filters.join(',')}[out]`)
  }

  const graph = parts.join(';')
  // one argument is capped at 128 KiB on Linux (MAX_ARG_STRLEN): say so instead of letting the spawn fail
  if (graph.length > MAX_GRAPH_CHARS) throw new SpecError(`The film is too big for one FFmpeg command (${n} clips, ${graph.length} characters of filters): assemble it in parts and join the parts.`)
  args.push(
    '-filter_complex', graph,
    '-map', '[out]', ...(audioOut ? [] : ['-an']),
    ...videoEncodeArgs(spec.codec, spec.quality, spec.output, encodeOptions(spec)),
    ...(audioOut ? ['-map', '[aout]', ...filmAudioArgs(spec.output)] : []),
    ...metadataArgs(spec.metadata),
    `${ctx.dir}/${spec.output}`,
  )
  return { args, outputs: [spec.output], totalFrames: frames }
}

/** The frame of the film each clip's picture starts at: one after the other, a blend starting its clip `overlapFrames` early. */
function filmStarts(spec: AssembleSpec, kepts: number[]): number[] {
  const starts: number[] = []
  let at = 0
  spec.clips.forEach((clip, i) => {
    if (i > 0) at += kepts[i - 1]! - (blends(clip) ? clip.overlapFrames! : 0)
    starts.push(at)
  })
  return starts
}

/**
 * The film built join by join, in order: a cut by `concat`, a blend by `xfade` over the clip's `overlapFrames` starting that many
 * frames before the joined part ends. The sound follows: `acrossfade` for a dissolve or xfade, a plain `concat` for a cut and a
 * dip, whose segments already end and start where `soundEdge` put them. Returns the film's frames.
 */
function joinParts(spec: AssembleSpec, parts: string[], kepts: number[], withAudio: boolean, vOut: string, aOut: string): number {
  const n = spec.clips.length
  let video = '[v0]'
  let audio = '[a0]'
  let frames = kepts[0]!
  const opening = withAudio ? soundEdge(spec, 0, kepts[0]!) : null
  let heard = opening ? opening.to - opening.from : 0
  spec.clips.forEach((clip, i) => {
    if (i === 0) return
    const kept = kepts[i]!
    const last = i === n - 1
    const nextVideo = last ? vOut : `[vj${i}]`
    const nextAudio = last ? aOut : `[aj${i}]`
    const edge = withAudio ? soundEdge(spec, i, kept) : null
    const length = edge ? edge.to - edge.from : 0
    if (blends(clip)) {
      const overlap = clip.overlapFrames!
      if (overlap >= kept || overlap >= frames) throw new SpecError(`The ${clip.transition} into "${clip.input}" is longer than a clip it joins.`)
      const duration = overlap / spec.fps
      parts.push(`${video}[v${i}]xfade=transition=${xfadeName(clip)}:duration=${num(duration)}:offset=${num((frames - overlap) / spec.fps)}${nextVideo}`)
      if (edge && crossfades(clip)) {
        if (overlap >= length || overlap >= heard) throw new SpecError(`The dips around "${clip.input}" leave less sound than the ${clip.transition} into it overlaps.`)
        const curve = clip.audioCurve ?? 'tri'
        parts.push(`${audio}[a${i}]acrossfade=d=${num(duration)}:c1=${curve}:c2=${curve}${nextAudio}`)
        heard += length - overlap
      } else if (edge) {
        parts.push(`${audio}[a${i}]concat=n=2:v=0:a=1${nextAudio}`)
        heard += length
      }
      frames += kept - overlap
    } else {
      // `concat` leaves its output on a 1/1000000 time base, which a following `xfade` refuses next to a clip's 1/fps: `fps` restores it
      const feedsBlend = !last && blends(spec.clips[i + 1])
      parts.push(`${video}[v${i}]concat=n=2:v=1:a=0${feedsBlend ? `,fps=${num(spec.fps)}` : ''}${nextVideo}`)
      if (edge) {
        parts.push(`${audio}[a${i}]concat=n=2:v=0:a=1${nextAudio}`)
        heard += length
      }
      frames += kept
    }
    video = nextVideo
    audio = nextAudio
  })
  return frames
}
