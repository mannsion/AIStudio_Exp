import type { MediaAnalysis, MediaJobSpec } from '../../contracts/api.ts'
import { AUDIO_RATE, type BuildContext, checkLoudness, checkSize, colorArg, fine, frameCount, loudnormFilter, num, type Plan, within } from './common.ts'
import { SpecError, validateName } from './names.ts'
import { extension } from './presets.ts'

/** The ops that read a file's sound (and picture) rather than assemble one: `analyze`, `waveform` and `audio`. */
export type SoundSpec = Extract<MediaJobSpec, { op: 'analyze' | 'waveform' | 'audio' }>

/** Analysis defaults: silence below -45 dB for at least 400 ms, a scene change at an `scdet` score of 10. */
export const ANALYZE_DEFAULTS = { silenceDb: -45, silenceMs: 400, sceneThreshold: 10 }

export function validateSound(spec: SoundSpec): void {
  validateName(spec.input, 'input')
  switch (spec.op) {
    case 'analyze':
      if (spec.silenceDb !== undefined) within(spec.silenceDb, -120, 0, 'silenceDb')
      if (spec.silenceMs !== undefined) within(spec.silenceMs, 1, 600000, 'silenceMs')
      if (spec.sceneThreshold !== undefined) within(spec.sceneThreshold, 0, 100, 'sceneThreshold')
      return
    case 'waveform':
      validateName(spec.output, 'output')
      if (extension(spec.output) !== 'png') throw new SpecError('A waveform is a picture: its output must be a .png file.')
      checkSize(spec.size, 'size')
      if (spec.color !== undefined) colorArg(spec.color, 'color')
      return
    case 'audio': {
      validateName(spec.output, 'output')
      if (!['m4a', 'wav'].includes(extension(spec.output))) throw new SpecError('An audio output must be a .m4a (AAC) or .wav file.')
      within(spec.fromMs, 0, 1e9, 'fromMs')
      within(spec.toMs, 0, 1e9, 'toMs')
      if (spec.toMs <= spec.fromMs) throw new SpecError('toMs must be after fromMs.')
      if (spec.gainDb !== undefined) within(spec.gainDb, -60, 24, 'gainDb')
      if (spec.fadeInMs !== undefined) within(spec.fadeInMs, 0, 1e9, 'fadeInMs')
      if (spec.fadeOutMs !== undefined) within(spec.fadeOutMs, 0, 1e9, 'fadeOutMs')
      if ((spec.fadeInMs ?? 0) + (spec.fadeOutMs ?? 0) > spec.toMs - spec.fromMs) throw new SpecError('The fades are longer than the piece.')
      if (spec.loudness !== undefined) checkLoudness(spec.loudness)
      return
    }
  }
}

/**
 * One pass over the file for everything `analyze` reports: `ebur128` (loudness, summary only), `silencedetect` and `scdet` log to
 * stderr, which the runner collects for `parseAnalysis`; the filtered streams go to the null muxer. Without a probe both
 * streams are assumed; with one, a file with no sound gets no loudness or silences and one with no picture no scene changes.
 */
function analyzePlan(spec: Extract<SoundSpec, { op: 'analyze' }>, ctx: BuildContext): Plan {
  const probe = ctx.probes?.[0]
  const hasSound = probe ? Boolean(probe.audio) : true
  const hasPicture = probe ? Boolean(probe.video) : true
  if (!hasSound && !hasPicture) throw new SpecError(`"${spec.input}" has no sound or picture to analyze.`)
  const silenceDb = spec.silenceDb ?? ANALYZE_DEFAULTS.silenceDb
  const silenceMs = spec.silenceMs ?? ANALYZE_DEFAULTS.silenceMs
  const threshold = spec.sceneThreshold ?? ANALYZE_DEFAULTS.sceneThreshold
  const graph: string[] = []
  const maps: string[] = []
  if (hasSound) {
    graph.push(`[0:a:0]ebur128=peak=true:framelog=quiet,silencedetect=noise=${num(silenceDb)}dB:duration=${num(silenceMs / 1000)}[a]`)
    maps.push('-map', '[a]')
  }
  if (hasPicture) {
    graph.push(`[0:v:0]scdet=threshold=${num(threshold)}[v]`)
    maps.push('-map', '[v]')
  }
  return {
    args: ['-i', `${ctx.dir}/${spec.input}`, '-filter_complex', graph.join(';'), ...maps, '-f', 'null', '-'],
    outputs: [],
    totalFrames: frameCount(probe),
  }
}

/** A picture of the sound: mixed down to mono, one `showwavespic` frame at the size and colour asked. */
function waveformPlan(spec: Extract<SoundSpec, { op: 'waveform' }>, ctx: BuildContext): Plan {
  const probe = ctx.probes?.[0]
  if (probe && !probe.audio) throw new SpecError(`"${spec.input}" has no sound to draw.`)
  const color = colorArg(spec.color ?? 'white', 'color')
  return {
    args: [
      '-i', `${ctx.dir}/${spec.input}`,
      '-filter_complex', `[0:a:0]aformat=channel_layouts=mono,showwavespic=s=${spec.size.width}x${spec.size.height}:colors=${color}[wave]`,
      '-map', '[wave]', '-frames:v', '1', '-update', '1',
      `${ctx.dir}/${spec.output}`,
    ],
    outputs: [spec.output],
    totalFrames: 1,
  }
}

/** A piece of a file's sound as its own file: cut, gain, optionally levelled, then the fades (so they start and end in silence). */
function audioPlan(spec: Extract<SoundSpec, { op: 'audio' }>, ctx: BuildContext): Plan {
  const probe = ctx.probes?.[0]
  if (probe && !probe.audio) throw new SpecError(`"${spec.input}" has no sound to cut.`)
  const length = (spec.toMs - spec.fromMs) / 1000
  const fadeIn = (spec.fadeInMs ?? 0) / 1000
  const fadeOut = (spec.fadeOutMs ?? 0) / 1000
  const filters = [
    `atrim=start=${num(spec.fromMs / 1000)}:end=${num(spec.toMs / 1000)}`,
    'asetpts=PTS-STARTPTS',
    ...(spec.gainDb ? [`volume=${num(spec.gainDb)}dB`] : []),
    ...(spec.loudness ? [loudnormFilter(spec.loudness)] : []),
    ...(fadeIn > 0 ? [`afade=t=in:d=${num(fadeIn)}`] : []),
    ...(fadeOut > 0 ? [`afade=t=out:st=${num(length - fadeOut)}:d=${num(fadeOut)}`] : []),
  ]
  const wav = extension(spec.output) === 'wav'
  return {
    args: [
      '-i', `${ctx.dir}/${spec.input}`,
      '-map', '0:a:0', '-vn', '-af', filters.join(','),
      ...(wav ? ['-c:a', 'pcm_s16le'] : ['-c:a', 'aac', '-b:a', '192k']), '-ar', String(AUDIO_RATE),
      `${ctx.dir}/${spec.output}`,
    ],
    outputs: [spec.output],
    totalFrames: null,
  }
}

export function soundPlan(spec: SoundSpec, ctx: BuildContext): Plan {
  switch (spec.op) {
    case 'analyze':
      return analyzePlan(spec, ctx)
    case 'waveform':
      return waveformPlan(spec, ctx)
    case 'audio':
      return audioPlan(spec, ctx)
  }
}

/** ebur128 prints `-inf` for digital silence; JSON has no infinity, so a floor stands in. */
const FLOOR_DB = -120

const decibels = (text: string) => {
  const value = text === '-inf' ? Number.NEGATIVE_INFINITY : Number(text)
  return Number.isFinite(value) ? value : FLOOR_DB
}

/**
 * The `analyze` run's stderr as a MediaAnalysis. The three filters log in their own words, in no fixed order between them:
 * `silencedetect` (`silence_start: 1.5`, `silence_end: 3.2 | silence_duration: 1.7`), `scdet` (`lavfi.scd.score: 30.1,
 * lavfi.scd.time: 1`) and the `ebur128` summary block (`I:` LUFS, `LRA:` LU, the true peak `Peak:` dBFS). A silence still open at
 * the end (an FFmpeg that does not close it) runs to the end of the file.
 */
export function parseAnalysis(stderr: string, durationMs: number): MediaAnalysis {
  const silences: [number, number][] = []
  const sceneChanges: number[] = []
  let open: number | null = null
  for (const line of stderr.split(/\r?\n|\r/)) {
    const start = /silence_start:\s*(-?\d+(?:\.\d+)?)/.exec(line)
    if (start) {
      open = Math.max(0, Number(start[1]))
      continue
    }
    const end = /silence_end:\s*(-?\d+(?:\.\d+)?)/.exec(line)
    if (end && open !== null) {
      silences.push([open, Math.max(open, Number(end[1]))])
      open = null
      continue
    }
    const scene = /lavfi\.scd\.time:\s*(-?\d+(?:\.\d+)?)/.exec(line)
    if (scene) sceneChanges.push(Math.max(0, Number(scene[1])))
  }
  if (open !== null && durationMs / 1000 > open) silences.push([open, durationMs / 1000])

  let loudness: MediaAnalysis['loudness'] = null
  const summary = stderr.lastIndexOf('Summary:')
  if (summary >= 0) {
    const block = stderr.slice(summary)
    const integrated = /Integrated loudness:\s*I:\s*(-?\d+(?:\.\d+)?|-inf)\s*LUFS/.exec(block)
    const range = /Loudness range:\s*LRA:\s*(-?\d+(?:\.\d+)?)\s*LU/.exec(block)
    const peak = /(?:True|Sample) peak:\s*Peak:\s*(-?\d+(?:\.\d+)?|-inf)\s*dBFS/.exec(block)
    if (integrated) loudness = { integrated: decibels(integrated[1]!), truePeak: peak ? decibels(peak[1]!) : FLOOR_DB, range: range ? Number(range[1]) : 0 }
  }
  return { durationMs, loudness, silences, sceneChanges }
}

/** Tempo steps for `atempo` (each factor within 0.5-2, whose product is `speed`), so 4x is 2 then 2 and 0.3x is 0.5 then 0.6. */
export function tempoSteps(speed: number): string[] {
  const steps: number[] = []
  let rest = speed
  while (rest > 2) {
    steps.push(2)
    rest /= 2
  }
  while (rest < 0.5) {
    steps.push(0.5)
    rest *= 2
  }
  if (!steps.length || Math.abs(rest - 1) > 1e-9) steps.push(rest)
  return steps.map((step) => `atempo=${fine(step)}`)
}
