import type { VisionRecord, VisionResult } from '~/lib/vision/types'
import type { MediaJobSpec } from '../../../../../infrastructure/media/contracts/api'
import { currentAgentTurn } from '../agents/turn-context'
import { decodeRgba } from '../cutout/raster'
import { media } from '../media/client'
import { VISION_OFF } from './attach'

/** One moment of the 2 fps vision track over a take: the frame, its time and what vision found (people with their boxes and face points, objects). */
export type TrackFrame = { frame: number; at: number; luminance: number; vision: VisionRecord | null }

/**
 * A take's vision track: the take read at two frames a second through the media service's `frames` op
 * (each frame fits a 1024-pixel box, the size the vision pipeline reads at), each frame's mean brightness and vision's reading of it.
 * Callers measure the track against the blocking; nothing here decides.
 */

/** The track's default rate: two frames a second. */
const TRACK_FPS = 2
/** Each frame fits a box this size. */
const TRACK_EDGE = 1024
/** The media input's name and the frames' output prefix (`track-1.png` is the first frame, at time 0). */
const INPUT = 'clip.mp4'
const PREFIX = 'track'
/** The engine a reading is recorded under. */
const ENGINE = 'take-check'

export type TrackOptions = {
  workspaceId: string
  jobId: string
  signal: AbortSignal
  /** the frames read a second (2 by default) */
  fps?: number
  /** the take's own frame rate: a frame's number is its time times this, so the track counts the take's frames */
  clipFps: number
  /** told after each frame is read: how many are done of how many */
  progress?: (done: number, total: number) => void
  /** the media service (default: the app's client); tests replace it */
  media?: Pick<typeof media, 'run' | 'download' | 'cleanup'>
  /** vision's reading of one picture (default: `analyzePicture` under the signal); tests replace it */
  analyze?: (png: Uint8Array) => Promise<VisionResult>
}

/**
 * Reads a take into its vision track: one `TrackFrame` per sampled frame, in time order. A failed media job, or a frame the codec cannot
 * decode, throws; vision's own failures are kept in the frame's record. The media job's scratch files are cleaned up either way.
 */
export async function trackTake(clip: Uint8Array, options: TrackOptions): Promise<TrackFrame[]> {
  const { workspaceId, jobId, signal, clipFps } = options
  const service = options.media ?? media
  const analyze = options.analyze ?? analyzeWithVision(signal)
  const fps = options.fps ?? TRACK_FPS
  const spec: MediaJobSpec = { op: 'frames', input: INPUT, at: { every: 1 / fps }, size: { width: TRACK_EDGE, height: TRACK_EDGE }, output: PREFIX }
  const numbered = new RegExp(`^${PREFIX}-(\\d+)\\.png$`)
  try {
    const result = await service.run(spec, [{ name: INPUT, bytes: clip }], { workspaceId, jobId, parentId: currentAgentTurn(), signal })
    const files = result.outputs.flatMap((output) => {
      const match = numbered.exec(output.name)
      return match ? [{ name: output.name, n: Number(match[1]) }] : []
    }).sort((a, b) => a.n - b.n)
    const track: TrackFrame[] = []
    for (const file of files) {
      signal.throwIfAborted()
      const at = Math.round(((file.n - 1) / fps) * 1000) / 1000
      const png = await bytesOf(await service.download(jobId, file.name))
      track.push({ frame: Math.round(at * clipFps), at, luminance: luminanceOf(png), vision: await readingOf(png, analyze, signal) })
      options.progress?.(track.length, files.length)
    }
    return track
  } finally {
    await service.cleanup(jobId)
  }
}

const bytesOf = async (stream: ReadableStream<Uint8Array>) => new Uint8Array(await new Response(stream).arrayBuffer())

/** A frame's mean brightness, 0 (black) to 1 (white): the luma (0.299 R + 0.587 G + 0.114 B) of every pixel, averaged. */
function luminanceOf(png: Uint8Array): number {
  const picture = decodeRgba(png)
  if (!picture) throw new Error('A frame of the take could not be read.')
  const { data, width, height } = picture
  let sum = 0
  for (let at = 0; at < data.length; at += 4) sum += (data[at]! * 0.299 + data[at + 1]! * 0.587 + data[at + 2]! * 0.114) / 255
  return width * height ? sum / (width * height) : 0
}

/** Vision's reading of one frame as a record: what came back, or why it did not (vision off, or the analysis failed). */
async function readingOf(png: Uint8Array, analyze: (png: Uint8Array) => Promise<VisionResult>, signal: AbortSignal): Promise<VisionRecord> {
  try {
    const result = await analyze(png)
    return { version: 1, state: 'ready', at: Date.now(), engine: ENGINE, result }
  } catch (error) {
    if (signal.aborted) throw error
    const message = error instanceof Error && error.message ? error.message : 'The analysis failed.'
    return message === VISION_OFF
      ? { version: 1, state: 'unavailable', at: Date.now(), reason: message }
      : { version: 1, state: 'failed', at: Date.now(), engine: ENGINE, error: message }
  }
}

/** Vision's reading of one picture without storing it (src/server/vision), under the take's signal. */
const analyzeWithVision = (signal: AbortSignal) => async (png: Uint8Array): Promise<VisionResult> => {
  const { analyzePicture } = await import('~/server/vision')
  return await analyzePicture(png, { signal })
}
