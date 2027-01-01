import type { MediaJobSpec } from '../../contracts/api.ts'
import { assemblePlan, validateAssemble } from './assemble.ts'
import {
  type BuildContext,
  checkLoudness,
  checkSize,
  filmAudioArgs,
  filterEscape,
  fitScale,
  frameCount,
  loudnormFilter,
  nonNegative,
  num,
  type Plan,
  positive,
} from './common.ts'
import { SpecError, validateName } from './names.ts'
import { videoEncodeArgs } from './presets.ts'
import { soundPlan, validateSound } from './sound.ts'
import { sequencePlan, validateSequence } from './sequence.ts'
import { validateLipsync } from '../rhubarb/lipsync.ts'

export type { BuildContext, Plan }
export { fitScale, frameCount }

export function specInputs(spec: MediaJobSpec): string[] {
  if (spec.op === 'sequence') return [...spec.frames]
  if (spec.op !== 'assemble') return [spec.input]
  return [...spec.clips.map((clip) => clip.input), ...(spec.audio ?? []).flatMap((track) => (track.clips ?? []).map((clip) => clip.input))]
}

/** Throws a SpecError for anything wrong in the spec itself (names, audio, ranges). */
export function validateSpec(spec: MediaJobSpec): void {
  if (!spec || typeof spec !== 'object') throw new SpecError('Missing spec.')
  switch (spec.op) {
    case 'probe':
      validateName(spec.input, 'input')
      return
    case 'frames': {
      validateName(spec.input, 'input')
      validateName(`${spec.output}-1.png`, 'output prefix')
      if (Array.isArray(spec.at)) {
        if (!spec.at.length) throw new SpecError('frames needs at least one timestamp.')
        spec.at.forEach((t) => nonNegative(t, 'timestamp'))
      } else positive(spec.at?.every, 'every')
      if (spec.size) checkSize(spec.size, 'size')
      if (spec.sheet && (!Number.isInteger(spec.sheet.columns) || spec.sheet.columns < 1)) throw new SpecError('sheet.columns must be an integer of 1 or more.')
      return
    }
    case 'thumbnail':
      validateName(spec.input, 'input')
      validateName(spec.output, 'output')
      nonNegative(spec.at, 'at')
      checkSize(spec.size, 'size')
      return
    case 'transcode':
      validateName(spec.input, 'input')
      validateName(spec.output, 'output')
      if (spec.fps !== undefined) positive(spec.fps, 'fps')
      if (spec.size) checkSize(spec.size, 'size')
      videoEncodeArgs(spec.codec, spec.quality, spec.output)
      return
    case 'normalize':
      validateName(spec.input, 'input')
      validateName(spec.output, 'output')
      checkLoudness(spec.loudness)
      return
    case 'assemble':
      validateAssemble(spec)
      return
    case 'sequence':
      validateSequence(spec)
      return
    case 'analyze':
    case 'waveform':
    case 'audio':
      validateSound(spec)
      return
    case 'lipsync':
      validateLipsync(spec)
      return
    default:
      throw new SpecError(`Unknown op "${(spec as { op?: string }).op}".`)
  }
}

function label(fontFile: string | undefined, text: string): string | null {
  if (!fontFile) return null
  return `drawtext=fontfile=${filterEscape(fontFile)}:text='${text}':fontcolor=white:fontsize=18:box=1:boxcolor=black@0.6:boxborderw=4:x=6:y=6`
}

function framesPlan(spec: Extract<MediaJobSpec, { op: 'frames' }>, ctx: BuildContext): Plan {
  const input = `${ctx.dir}/${spec.input}`
  const fit = spec.size ? fitScale(spec.size) : null
  const sheet = spec.sheet
  if (Array.isArray(spec.at)) {
    const times = spec.at
    if (!sheet) {
      const args = times.flatMap((t) => ['-ss', num(t), '-i', input])
      const outputs: string[] = []
      times.forEach((_, i) => {
        const name = `${spec.output}-${i + 1}.png`
        outputs.push(name)
        args.push('-map', `${i}:v:0`, ...(fit ? ['-vf', fit] : []), '-frames:v', '1', `${ctx.dir}/${name}`)
      })
      return { args, outputs, totalFrames: times.length }
    }
    const args = times.flatMap((t) => ['-ss', num(t), '-i', input])
    // each seeked input gives exactly one frame: concat plays its inputs whole, so without the trim every tile came from the first
    const branches = times.map((t, i) => {
      const chain = ['trim=end_frame=1', 'setpts=PTS-STARTPTS', ...(fit ? [fit] : []), 'setsar=1']
      const text = sheet.label ? label(ctx.fontFile, `${num(t)}s`) : null
      if (text) chain.push(text)
      return `[${i}:v:0]${chain.join(',')}[v${i}]`
    })
    const rows = Math.ceil(times.length / sheet.columns)
    const joined = times.map((_, i) => `[v${i}]`).join('')
    const graph = `${branches.join(';')};${joined}concat=n=${times.length}:v=1:a=0,tile=${sheet.columns}x${rows}[sheet]`
    const name = `${spec.output}.png`
    args.push('-filter_complex', graph, '-map', '[sheet]', '-frames:v', '1', `${ctx.dir}/${name}`)
    return { args, outputs: [name], totalFrames: 1 }
  }
  const every = spec.at.every
  const chain = [`fps=1/${num(every)}`]
  if (fit) chain.push(fit)
  if (!sheet) {
    const ext = 'png'
    return {
      args: ['-i', input, '-vf', chain.join(','), '-start_number', '1', `${ctx.dir}/${spec.output}-%d.${ext}`],
      outputs: [],
      collect: { prefix: spec.output, ext },
      totalFrames: null,
    }
  }
  const probe = ctx.probes?.[0]
  if (!probe) throw new SpecError('A contact sheet with "every" needs the input duration (probe first).')
  const count = Math.max(1, Math.ceil(probe.durationMs / 1000 / every))
  chain.push('setsar=1')
  const text = sheet.label ? label(ctx.fontFile, '%{pts\\:hms}') : null
  if (text) chain.push(text)
  chain.push(`tile=${sheet.columns}x${Math.ceil(count / sheet.columns)}`)
  const name = `${spec.output}.png`
  return { args: ['-i', input, '-vf', chain.join(','), '-frames:v', '1', `${ctx.dir}/${name}`], outputs: [name], totalFrames: 1 }
}

function normalizePlan(spec: Extract<MediaJobSpec, { op: 'normalize' }>, ctx: BuildContext): Plan {
  const probe = ctx.probes?.[0]
  const audio = Boolean(probe?.audio)
  return {
    args: [
      '-i', `${ctx.dir}/${spec.input}`,
      '-map', '0:v:0?', ...(audio ? ['-map', '0:a:0', '-af', loudnormFilter(spec.loudness), ...filmAudioArgs(spec.output)] : ['-an']),
      '-c:v', 'copy', '-movflags', '+faststart',
      `${ctx.dir}/${spec.output}`,
    ],
    outputs: [spec.output],
    totalFrames: frameCount(probe),
  }
}

function transcodePlan(spec: Extract<MediaJobSpec, { op: 'transcode' }>, ctx: BuildContext): Plan {
  const filters: string[] = []
  if (spec.fps) filters.push(`fps=${num(spec.fps)}`)
  if (spec.size) filters.push(fitScale(spec.size, true))
  const probe = ctx.probes?.[0]
  const source = frameCount(probe)
  let totalFrames = source
  if (source !== null && spec.fps && probe?.video?.fps) totalFrames = Math.round(source * spec.fps / probe.video.fps)
  return {
    args: [
      '-i', `${ctx.dir}/${spec.input}`,
      '-map', '0:v:0', '-an',
      ...(filters.length ? ['-vf', filters.join(',')] : []),
      ...videoEncodeArgs(spec.codec, spec.quality, spec.output),
      `${ctx.dir}/${spec.output}`,
    ],
    outputs: [spec.output],
    totalFrames,
  }
}

/** The FFmpeg plan for a spec; `probe` has no plan (it runs ffprobe). */
export function buildPlan(spec: MediaJobSpec, ctx: BuildContext): Plan {
  validateSpec(spec)
  switch (spec.op) {
    case 'frames':
      return framesPlan(spec, ctx)
    case 'thumbnail':
      return {
        args: [
          // no seek at 0: FFmpeg 7.1 seeking a still (an uploaded JPEG) to 0 decodes no frame at all, and 0 needs no seek
          ...(spec.at > 0 ? ['-ss', num(spec.at)] : []), '-i', `${ctx.dir}/${spec.input}`,
          '-map', '0:v:0', '-vf', fitScale(spec.size), '-frames:v', '1', '-update', '1', '-q:v', '2',
          `${ctx.dir}/${spec.output}`,
        ],
        outputs: [spec.output],
        totalFrames: 1,
      }
    case 'transcode':
      return transcodePlan(spec, ctx)
    case 'normalize':
      return normalizePlan(spec, ctx)
    case 'assemble':
      return assemblePlan(spec, ctx)
    case 'sequence':
      return sequencePlan(spec, ctx)
    case 'analyze':
    case 'waveform':
    case 'audio':
      return soundPlan(spec, ctx)
    case 'lipsync':
      throw new SpecError('lipsync runs Rhubarb, not FFmpeg (lipsyncPlan).')
    default:
      throw new SpecError('probe runs ffprobe, not FFmpeg.')
  }
}

