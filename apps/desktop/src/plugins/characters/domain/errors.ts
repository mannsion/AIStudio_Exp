/**
 * What the user reads when a worker job fails. A message written as a sentence (words separated by spaces, ending in a full stop,
 * question or exclamation mark) is shown as it is; a bare exception, a traceback or anything else is not an explanation, so the user
 * reads that the worker stopped with an internal error in the op, and the worker's own text goes to the step's log. Pure.
 */

const RAW = /Traceback \(most recent call last\)|File "[^"]*", line \d+|^\s*[A-Za-z_][\w.]*(Error|Exception|Warning)\b\s*:?|\b(KeyError|IndexError|ValueError|TypeError|AttributeError|RuntimeError|AssertionError|ZeroDivisionError)\b/

export function isSentence(text: string): boolean {
  const trimmed = text.trim()
  if (!trimmed || RAW.test(trimmed)) return false
  return /^\S+(\s+\S+)+[.!?]["')\]]?$/.test(trimmed) && /^[A-Z0-9"'(]/.test(trimmed)
}

/** The message to show and, when it is not the worker's own, the worker's text to keep in the log. */
export function workerFailure(op: string, raw: string): { message: string; log: string | null } {
  return isSentence(raw) ? { message: raw.trim(), log: null } : { message: `The anatomy worker stopped with an internal error in ${op}.`, log: raw.trim() || null }
}

/** The lines of a tool's own banner and bookkeeping (ffmpeg's version, build and stream listing, its closing "Error splitting the argument list" after the option it names, the retained job's folder), which say nothing of what went wrong. */
const BANNER = /^(ffmpeg version|\s*built with|\s*configuration:|\s*lib[a-z]+\s+\d|\s*Copyright|Input #|Output #|\s*Stream #|\s*Metadata:|\s*Duration:|\s*Stream mapping|\s*Press \[q\]|\s*\d+ warnings? generated|Error splitting the argument list)/i
const RETAINED = /\s*Retained job \S+ at .*$/s

/**
 * What the user reads when an engine job fails: the last meaningful line of what it said (a tool's banner and the retained job's folder left
 * out), as a sentence naming the engine, and the whole text for the step's log. A line that already is a sentence is shown as it is.
 */
export function engineFailure(engine: string, raw: string): { message: string; log: string } {
  const log = raw.trim()
  const lines = log.replace(RETAINED, '').split('\n').map((line) => line.trim()).filter((line) => line && !BANNER.test(line))
  const last = (lines.at(-1) ?? '').slice(0, 300)
  if (!last) return { message: `The ${engine} engine stopped without saying why.`, log }
  return { message: isSentence(last) ? last : `The ${engine} engine stopped: ${last}${/[.!?]$/.test(last) ? '' : '.'}`, log }
}
