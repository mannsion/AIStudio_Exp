import type { MediaProbe } from '../../contracts/api.ts'

type Stream = Record<string, unknown>

function rate(value: unknown): number {
  if (typeof value !== 'string') return 0
  const [a, b] = value.split('/').map(Number)
  if (!Number.isFinite(a)) return 0
  if (b === undefined) return a
  return b ? a / b : 0
}

const toNumber = (value: unknown, fallback = 0) => {
  const n = Number(value)
  return Number.isFinite(n) ? n : fallback
}

/** `ffprobe -print_format json -show_format -show_streams` -> MediaProbe. */
export function parseProbe(json: { streams?: Stream[]; format?: Stream }): MediaProbe {
  const streams = json.streams ?? []
  const format = json.format ?? {}
  const video = streams.find((s) => s.codec_type === 'video' && !(s.disposition as Stream | undefined)?.attached_pic) ?? null
  const audio = streams.find((s) => s.codec_type === 'audio') ?? null
  const frames = video ? toNumber(video.nb_frames, NaN) : NaN
  const fps = video ? rate(video.avg_frame_rate) || rate(video.r_frame_rate) : 0
  const seconds = toNumber(format.duration, toNumber(video?.duration, 0))
  return {
    durationMs: Math.round(seconds * 1000),
    video: video
      ? {
        codec: String(video.codec_name ?? ''),
        width: toNumber(video.width),
        height: toNumber(video.height),
        fps,
        frames: Number.isFinite(frames) && frames > 0 ? frames : null,
        pixelFormat: String(video.pix_fmt ?? ''),
      }
      : null,
    audio: audio
      ? { codec: String(audio.codec_name ?? ''), channels: toNumber(audio.channels),
        sampleRate: toNumber(audio.sample_rate),
        durationMs: Number.isFinite(Number(audio.duration)) && audio.duration !== undefined ? Math.round(Number(audio.duration) * 1000) : null,
      }
      : null,
    sizeBytes: toNumber(format.size),
    format: String(format.format_name ?? ''),
  }
}

/** `bin` is the ffprobe command (a path, or a path plus leading arguments). */
export async function probeFile(bin: string[], path: string): Promise<MediaProbe> {
  const [cmd, ...lead] = bin
  const proc = Bun.spawn([cmd, ...lead, '-v', 'error', '-print_format', 'json', '-show_format', '-show_streams', path], {
    stdout: 'pipe',
    stderr: 'pipe',
  })
  const [stdout, stderr, code] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ])
  if (code !== 0) {
    const tail = stderr.trim().split('\n').slice(-5).join('\n')
    throw new Error(`ffprobe failed: ${tail}`)
  }
  return parseProbe(JSON.parse(stdout))
}
