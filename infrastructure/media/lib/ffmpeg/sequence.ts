import type { MediaJobSpec } from '../../contracts/api.ts'
import { type BuildContext, checkSize, num, type Plan, positive } from './common.ts'
import { SpecError, validateName } from './names.ts'
import { extension, videoEncodeArgs } from './presets.ts'

type SequenceSpec = Extract<MediaJobSpec, { op: 'sequence' }>

/** The most frames one `sequence` takes: each is its own input, so argv and open decoders grow with them. */
export const MAX_SEQUENCE_FRAMES = 1000

export function validateSequence(spec: SequenceSpec): void {
  if (!Array.isArray(spec.frames) || !spec.frames.length) throw new SpecError('sequence needs at least one frame.')
  if (spec.frames.length > MAX_SEQUENCE_FRAMES) throw new SpecError(`sequence takes at most ${MAX_SEQUENCE_FRAMES} frames.`)
  for (const frame of spec.frames) {
    validateName(frame, 'frame')
    if (extension(frame) !== 'png') throw new SpecError(`Frame "${frame}" must be a .png.`)
  }
  validateName(spec.output, 'output')
  if (extension(spec.output) !== 'mp4') throw new SpecError(`Output "${spec.output}" must be an .mp4.`)
  positive(spec.fps, 'fps')
  if (spec.size) checkSize(spec.size, 'size')
  videoEncodeArgs(spec.codec, spec.quality, spec.output)
}

/**
 * Frames to a video, one output frame per picture in order: each PNG is an input (one frame), `concat` joins them, `setpts`
 * places frame n at n/fps and the output runs at fps (no frame dropped, repeated or blended). With `size` each frame is
 * scaled to fit and padded (centred); the picture is padded to even sides for yuv420p.
 */
export function sequencePlan(spec: SequenceSpec, ctx: BuildContext): Plan {
  const fit = spec.size
    ? [`scale=${spec.size.width}:${spec.size.height}:force_original_aspect_ratio=decrease`, `pad=${spec.size.width}:${spec.size.height}:(ow-iw)/2:(oh-ih)/2`]
    : []
  const branches = spec.frames.map((_, i) => `[${i}:v:0]${[...fit, 'setsar=1'].join(',')}[f${i}]`)
  const joined = spec.frames.map((_, i) => `[f${i}]`).join('')
  const fps = num(spec.fps)
  const graph = `${branches.join(';')};${joined}concat=n=${spec.frames.length}:v=1:a=0,setpts=N/(${fps}*TB),pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p[out]`
  return {
    args: [
      ...spec.frames.flatMap((frame) => ['-i', `${ctx.dir}/${frame}`]),
      '-filter_complex', graph, '-map', '[out]', '-an', '-r', fps, '-frames:v', String(spec.frames.length),
      ...videoEncodeArgs(spec.codec, spec.quality, spec.output),
      `${ctx.dir}/${spec.output}`,
    ],
    outputs: [spec.output],
    totalFrames: spec.frames.length,
  }
}
