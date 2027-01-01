import { MEDIA_MOUTH_SHAPES, type MediaJobSpec, type MediaLipsync, type MediaMouthShape } from '../../contracts/api.ts'
import { SpecError, validateName } from '../ffmpeg/names.ts'

/**
 * The `lipsync` op: Rhubarb Lip Sync 1.14 (`rhubarb` on PATH, or `RHUBARB_BIN`). Pure: the spec check, the argv, the dialog file's
 * name and text, and the readers of what Rhubarb prints (its JSON on stdout, its machine-readable events on stderr).
 */

export type LipsyncSpec = Extract<MediaJobSpec, { op: 'lipsync' }>
export type LipsyncPlan = { args: string[]; dialog: { name: string; text: string } | null; output: string }

export const DIALOG_MAX_CHARS = 2000
const RECOGNIZERS = ['pocketSphinx', 'phonetic']

/** The dialog file beside the output: `speech.json` → `speech.dialog.txt`. */
export const dialogName = (output: string) => `${output.replace(/\.json$/i, '')}.dialog.txt`

export function validateLipsync(spec: LipsyncSpec): void {
  validateName(spec.input, 'input')
  validateName(spec.output, 'output')
  if (!/\.json$/i.test(spec.output)) throw new SpecError('lipsync output must be a .json file.')
  if (!/\.(wav|ogg)$/i.test(spec.input)) throw new SpecError('lipsync input must be a .wav or .ogg file.')
  if (spec.dialog !== undefined && (typeof spec.dialog !== 'string' || spec.dialog.length > DIALOG_MAX_CHARS)) throw new SpecError(`dialog must be text of at most ${DIALOG_MAX_CHARS} characters.`)
  if (spec.recognizer !== undefined && !RECOGNIZERS.includes(spec.recognizer)) throw new SpecError(`recognizer must be one of ${RECOGNIZERS.join(', ')}.`)
  validateName(dialogName(spec.output), 'dialog file')
}

/** `rhubarb -f json [-d dialog.txt] [-r phonetic] --machineReadable -q input.wav`; the cues come on stdout. */
export function lipsyncPlan(spec: LipsyncSpec, dir: string): LipsyncPlan {
  validateLipsync(spec)
  const text = spec.dialog?.replace(/\r\n?/g, '\n').trim() ?? ''
  const dialog = text ? { name: dialogName(spec.output), text: `${text}\n` } : null
  return {
    args: [
      '-f', 'json', ...(dialog ? ['-d', `${dir}/${dialog.name}`] : []), ...(spec.recognizer ? ['-r', spec.recognizer] : []),
      '--machineReadable', '-q', `${dir}/${spec.input}`,
    ],
    dialog,
    output: spec.output,
  }
}

const isShape = (value: unknown): value is MediaMouthShape => typeof value === 'string' && (MEDIA_MOUTH_SHAPES as readonly string[]).includes(value)

/** Rhubarb's JSON (`metadata.duration`, `mouthCues: [{ start, end, value }]`) → MediaLipsync; throws on anything else. */
export function parseRhubarb(stdout: string): MediaLipsync {
  let data: { metadata?: { duration?: unknown }; mouthCues?: unknown }
  try {
    data = JSON.parse(stdout)
  } catch {
    throw new Error('Rhubarb printed no JSON.')
  }
  if (!Array.isArray(data?.mouthCues)) throw new Error('Rhubarb\'s JSON has no mouthCues.')
  const cues: MediaLipsync['cues'] = []
  for (const [index, cue] of (data.mouthCues as { start?: unknown; end?: unknown; value?: unknown }[]).entries()) {
    const { start, end, value } = cue ?? {}
    if (typeof start !== 'number' || typeof end !== 'number' || !Number.isFinite(start) || !Number.isFinite(end) || end < start || start < 0) throw new Error(`Rhubarb cue ${index} has no valid times.`)
    if (!isShape(value)) throw new Error(`Rhubarb cue ${index} has an unknown mouth shape "${String(value)}".`)
    if (cues.length && start < cues[cues.length - 1].end - 1e-6) throw new Error(`Rhubarb cue ${index} starts before the one before it ends.`)
    cues.push({ start, end, shape: value })
  }
  const duration = typeof data.metadata?.duration === 'number' && Number.isFinite(data.metadata.duration) ? data.metadata.duration : cues.at(-1)?.end ?? 0
  return { durationMs: Math.round(duration * 1000), cues }
}

/** The reason of a `failure` event among Rhubarb's machine-readable stderr lines; null when it reported none. */
export function rhubarbFailure(stderr: string): string | null {
  for (const line of stderr.split(/\r?\n/).reverse()) {
    if (!line.trim().startsWith('{')) continue
    try {
      const event = JSON.parse(line) as { type?: unknown; reason?: unknown }
      if (event.type === 'failure') return typeof event.reason === 'string' && event.reason.trim() ? event.reason.trim() : 'Rhubarb failed.'
    } catch { /* not an event */ }
  }
  return null
}
