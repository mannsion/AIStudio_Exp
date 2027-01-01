import type { MediaProgress } from '../../contracts/api.ts'

export const BASE_ARGS = ['-hide_banner', '-nostats', '-progress', 'pipe:1', '-y']
export const STDERR_LINES = 40
/** The most stderr an `analyze` run keeps whole (its filters log findings there); anything past it is dropped. */
export const STDERR_COLLECT_CHARS = 16 * 1024 * 1024
export const CANCEL_GRACE_MS = 3000

/** Parses `-progress pipe:1` key=value lines; a block ends at `progress=continue|end`. */
export class ProgressParser {
  #block: Record<string, string> = {}
  #rest = ''

  constructor(private readonly totalFrames: number | null = null) {}

  /** Feeds a text chunk; returns one progress per completed block. `ended` marks the `progress=end` block. */
  feed(chunk: string): { progress: MediaProgress; ended: boolean }[] {
    const results: { progress: MediaProgress; ended: boolean }[] = []
    const lines = (this.#rest + chunk).split('\n')
    this.#rest = lines.pop() ?? ''
    for (const raw of lines) {
      const line = raw.trim()
      const eq = line.indexOf('=')
      if (eq < 1) continue
      const key = line.slice(0, eq)
      const value = line.slice(eq + 1).trim()
      if (key !== 'progress') {
        this.#block[key] = value
        continue
      }
      results.push({ progress: this.#toProgress(), ended: value === 'end' })
      this.#block = {}
    }
    return results
  }

  #toProgress(): MediaProgress {
    const b = this.#block
    const frame = Number.parseInt(b.frame ?? '0', 10)
    // out_time_ms is microseconds despite its name (as is out_time_us).
    const micros = Number(b.out_time_us ?? b.out_time_ms ?? 0)
    const speed = Number.parseFloat((b.speed ?? '').replace('x', ''))
    return {
      frame: Number.isFinite(frame) ? frame : 0,
      totalFrames: this.totalFrames,
      outTimeMs: Number.isFinite(micros) && micros > 0 ? Math.round(micros / 1000) : 0,
      speed: Number.isFinite(speed) ? speed : null,
    }
  }
}

export type RunResult = {
  code: number
  stderrTail: string
  /** All of stderr, when the run asked to collect it (`analyze`). */
  stderr?: string
}
export type RunHandle = {
  /** Asks FFmpeg to stop (`q` on stdin), then SIGKILLs after the grace period. */
  cancel: () => void
  done: Promise<RunResult>
}

/** `bin` is the ffmpeg command (a path, or a path plus leading arguments). */
export function startFfmpeg(
  bin: string[],
  args: string[],
  options: { totalFrames?: number | null; onProgress?: (progress: MediaProgress) => void; graceMs?: number; collectStderr?: boolean } = {},
): RunHandle {
  const [cmd, ...lead] = bin
  const child = Bun.spawn([cmd, ...lead, ...BASE_ARGS, ...args], { stdin: 'pipe', stdout: 'pipe', stderr: 'pipe' })
  const parser = new ProgressParser(options.totalFrames ?? null)
  const decoder = new TextDecoder()
  const tail: string[] = []
  const whole: string[] = []
  let wholeChars = 0
  let killTimer: ReturnType<typeof setTimeout> | undefined

  const readOut = (async () => {
    for await (const chunk of child.stdout) {
      for (const { progress } of parser.feed(decoder.decode(chunk, { stream: true }))) options.onProgress?.(progress)
    }
  })()
  const readErr = (async () => {
    let rest = ''
    for await (const chunk of child.stderr) {
      const lines = (rest + decoder.decode(chunk, { stream: true })).split(/\r?\n|\r/)
      rest = lines.pop() ?? ''
      for (const line of lines) {
        if (!line.trim()) continue
        tail.push(line)
        if (options.collectStderr && wholeChars < STDERR_COLLECT_CHARS) {
          whole.push(line)
          wholeChars += line.length + 1
        }
      }
      if (tail.length > STDERR_LINES) tail.splice(0, tail.length - STDERR_LINES)
    }
    if (rest.trim()) {
      tail.push(rest)
      if (options.collectStderr) whole.push(rest)
    }
  })()

  const done = (async () => {
    const code = await child.exited
    clearTimeout(killTimer)
    await Promise.allSettled([readOut, readErr])
    return { code, stderrTail: tail.slice(-STDERR_LINES).join('\n'), ...options.collectStderr && { stderr: whole.join('\n') } }
  })()

  return {
    done,
    cancel() {
      try {
        child.stdin.write('q')
        child.stdin.end()
      } catch { /* already closed */ }
      killTimer = setTimeout(() => {
        try {
          child.kill('SIGKILL')
        } catch { /* already exited */ }
      }, options.graceMs ?? CANCEL_GRACE_MS)
    },
  }
}

/** The first line of `ffmpeg -version`, e.g. "ffmpeg version 7.1.1". */
export async function ffmpegVersion(bin: string[]): Promise<string> {
  const [cmd, ...lead] = bin
  const proc = Bun.spawn([cmd, ...lead, '-version'], { stdout: 'pipe', stderr: 'ignore' })
  const [stdout, code] = await Promise.all([new Response(proc.stdout).text(), proc.exited])
  if (code !== 0) throw new Error('ffmpeg -version failed')
  return stdout.split('\n')[0].trim()
}
