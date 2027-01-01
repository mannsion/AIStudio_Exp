import { tailOnGrid } from '~/lib/h3'
import { H3_FPS } from '~/lib/video/h3'
import { currentAgentTurn } from '../agents/turn-context'
import { media } from '../media/client'

/**
 * A clip's tail as a reference video or a continuation: the last frames of a
 * take on H3's 17k+5 grid, scaled down, with their sound when asked. A reference video costs 1,008 DiT tokens per latent frame
 * at 1344×768, so 124 whole frames are 37k tokens a step; the same tail at 56 frames and half size is about 4k. The cut goes
 * through the media service's `assemble` (frame-exact, like `videoTail` in `src/server/video/h3.ts`, which this does not
 * replace), and the file goes into the shot with no `last` of its own, so the shared runner never cuts it again.
 *
 * The model keeps a clip's HEAD and drops the rest, so a tail cut here is the only way a continuation or a
 * reference ends where its take ends: `tailAssertion` states that every cut keeps the clip's last frames.
 */

/** A reference clip needs at least this many frames (H3 takes 5 and up). */
const MIN_FRAMES = 5
/** A voice reference's head: longer voices leak mumble into the lead-in, so a timbre reference is cut to this. */
export const REFERENCE_VOICE_SECONDS = 4

export type ReferenceTailHooks = {
  workspaceId: string
  /** The run's own job id: this cut's media jobs are named from it. */
  jobId: string
  parentId?: string | null
  signal: AbortSignal
  /** Names this cut's media jobs among the run's (`ref-1`, `continue`); default `tail`. */
  step?: string
  /** The media service (default: the app's client); tests replace it. */
  service?: Pick<typeof media, 'run' | 'download' | 'cleanup'>
}

/** A side scaled and rounded to the nearest multiple of 32, at least 32: H3 encodes in blocks of 32 pixels. */
export const scaledSide = (side: number, scale: number): number => Math.max(32, Math.round((side * scale) / 32) * 32)

/** A media job's id: the media service takes letters, digits, "_", "-" and "." only (and a run's own id may hold colons). */
export function mediaStepId(jobId: string, step: string): string {
  const id = `${jobId.replace(/[^A-Za-z0-9_.-]+/g, '-')}-${step}`.slice(0, 200)
  return /^[A-Za-z0-9_]/.test(id) ? id : `j${id}`.slice(0, 200)
}

/**
 * The frames a tail keeps, asserted. A tail of `count` frames of a clip of `total` is the clip's LAST `count` frames, so the cut starts
 * `total - count` frames in (the media service's `trimStartFrames`). Throws when the count is not one a cut can keep: below the
 * minimum, not whole, or more than the clip has (a cut could then only start before the clip does).
 */
export function tailAssertion(total: number, count: number): { trimStartFrames: number; keptFrames: number } {
  if (!Number.isInteger(total) || !Number.isInteger(count)) throw new Error(`A tail's frame counts are whole numbers; ${total} and ${count} are not.`)
  if (count < MIN_FRAMES) throw new Error(`A reference tail needs at least ${MIN_FRAMES} frames; ${count} is too few.`)
  if (count > total) throw new Error(`A tail of ${count} frames cannot come from a clip of ${total}: it would start before the clip does.`)
  return { trimStartFrames: total - count, keptFrames: count }
}

/**
 * The last `tailOnGrid(input.frames)` frames of the clip (fewer when the clip is shorter: the most frames on the grid it has),
 * scaled by `input.scale` with both sides rounded to multiples of 32, as an H.264 file with the sound of those frames when
 * `input.audio`. The media service probes the clip first (its frame count and size), then cuts. Opens a continuation
 * (`scale` 1, 22 frames) and cuts a reference video's tail.
 */
export async function referenceTail(
  source: { bytes: Uint8Array; name: string },
  input: { frames: number; scale: number; audio: boolean },
  hooks: ReferenceTailHooks,
): Promise<Uint8Array> {
  if (!Number.isFinite(input.scale) || input.scale <= 0 || input.scale > 4) throw new Error(`A reference tail's scale is above 0 and at most 4; ${input.scale} is not.`)
  if (!Number.isFinite(input.frames) || input.frames < MIN_FRAMES) throw new Error(`A reference tail needs at least ${MIN_FRAMES} frames; ${input.frames} is too few.`)
  const service = hooks.service ?? media
  const step = hooks.step ?? 'tail'
  const file = `source${/\.[a-z0-9]{2,4}$/i.exec(source.name)?.[0] ?? '.mp4'}`
  const probeId = mediaStepId(hooks.jobId, `${step}-probe`)
  const cutId = mediaStepId(hooks.jobId, step)
  const options = (jobId: string) => ({ workspaceId: hooks.workspaceId, jobId, parentId: hooks.parentId ?? currentAgentTurn(), signal: hooks.signal })
  try {
    const { probe } = await service.run({ op: 'probe', input: file }, [{ name: file, bytes: source.bytes }], options(probeId))
    const video = probe?.video
    if (!video) throw new Error('The clip to cut has no picture.')
    const total = video.frames ?? Math.round((probe.durationMs / 1000) * (video.fps || H3_FPS))
    if (total < MIN_FRAMES) throw new Error(`The clip has ${total} frames; a reference needs at least ${MIN_FRAMES}.`)
    const count = tailOnGrid(Math.min(input.frames, total))
    const { trimStartFrames } = tailAssertion(total, count)
    await service.run({
      op: 'assemble', clips: [{ input: file, trimStartFrames }], fps: H3_FPS,
      size: { width: scaledSide(video.width, input.scale), height: scaledSide(video.height, input.scale) },
      codec: 'h264', quality: 'intermediate', clipAudio: input.audio ? 'keep' : 'none', output: 'tail.mp4',
    }, [{ name: file, bytes: source.bytes }], options(cutId))
    return new Uint8Array(await new Response(await service.download(cutId, 'tail.mp4')).arrayBuffer())
  } finally {
    await Promise.all([service.cleanup(probeId), service.cleanup(cutId)])
  }
}

/**
 * A voice reference's head: the first `seconds` of the sound as a WAV, through the media service's `audio` op (a 15 ms fade at the cut,
 * so it does not click). A timbre is taken from the start of a voice; a long reference brings mumble into the lead-in, so the runner
 * sends this instead of the whole file unless the reference says "keep whole".
 */
export async function referenceVoice(source: { bytes: Uint8Array; name: string }, input: { seconds: number }, hooks: ReferenceTailHooks): Promise<Uint8Array> {
  if (!Number.isFinite(input.seconds) || input.seconds <= 0) throw new Error(`A voice reference's head is some seconds above 0; ${input.seconds} is not.`)
  const service = hooks.service ?? media
  const step = hooks.step ?? 'voice'
  const file = `source${/\.[a-z0-9]{2,4}$/i.exec(source.name)?.[0] ?? '.wav'}`
  const cutId = mediaStepId(hooks.jobId, step)
  try {
    await service.run({ op: 'audio', input: file, fromMs: 0, toMs: Math.round(input.seconds * 1000), fadeOutMs: 15, output: 'voice.wav' }, [{ name: file, bytes: source.bytes }], {
      workspaceId: hooks.workspaceId, jobId: cutId, parentId: hooks.parentId ?? currentAgentTurn(), signal: hooks.signal,
    })
    return new Uint8Array(await new Response(await service.download(cutId, 'voice.wav')).arrayBuffer())
  } finally {
    await service.cleanup(cutId)
  }
}
