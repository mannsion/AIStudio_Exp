/** Environment-driven settings; `FFMPEG_BIN` / `FFPROBE_BIN` may be a path or a JSON array (command plus leading arguments, used by tests). */
function command(name: string, fallback: string): string[] {
  const value = process.env[name]?.trim()
  if (!value) return [fallback]
  if (value.startsWith('[')) {
    const parsed = JSON.parse(value)
    if (!Array.isArray(parsed) || !parsed.length || parsed.some((part) => typeof part !== 'string')) throw new Error(`${name} must be a JSON array of strings.`)
    return parsed
  }
  return [value]
}

function integer(name: string, fallback: number): number {
  const value = Number.parseInt(process.env[name] ?? '', 10)
  return Number.isInteger(value) && value > 0 ? value : fallback
}

export type MediaConfig = {
  port: number
  bind: string
  scratchDir: string
  parallel: number
  ffmpeg: string[]
  ffprobe: string[]
  /** `RHUBARB_BIN` (a path or a JSON array, like `FFMPEG_BIN`); absent: `rhubarb` on PATH. */
  rhubarb?: string[]
  fontFile: string | null
  retentionMs: number
}

export function loadConfig(): MediaConfig {
  return {
    port: integer('MEDIA_PORT', 8791),
    bind: process.env.MEDIA_BIND ?? '0.0.0.0',
    scratchDir: process.env.SCRATCH_DIR ?? '/scratch',
    parallel: integer('MEDIA_PARALLEL', 2),
    ffmpeg: command('FFMPEG_BIN', 'ffmpeg'),
    ffprobe: command('FFPROBE_BIN', 'ffprobe'),
    rhubarb: command('RHUBARB_BIN', 'rhubarb'),
    fontFile: process.env.MEDIA_FONT ?? '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    retentionMs: 24 * 60 * 60 * 1000,
  }
}
