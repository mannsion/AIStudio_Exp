/**
 * What a take's run said in the worker's log, read back into its record. ComfyUI keeps its last writes
 * to stdout and stderr in memory (`GET /internal/logs/raw`: entries of `{ t, m }`); the app reads them right after a run ends and
 * keeps the lines of that run alone (`runLogSegment`: after its "got prompt", up to its "Prompt executed"). With `sparse_verbose` the
 * core `BlockSparseAttention` node logs once per shape whether it ran sparse ("sparse producer path: N tokens, …", "sparse (shape),
 * sinks …") or dense ("dense (N tokens): reason", "no H3 layout for this call; running dense"); the Veda node ends its run with a
 * summary ("Attention calls: N sparse; full attention: …") or says it did not run. `sparseVerdict` turns the segment into the take's
 * record: `ran` when a sparse line is seen (a run dense outside its start/end window and sparse inside counts as ran), `dense` when
 * only dense lines are, `unknown` when the run says nothing (verbose off, or the lines already gone from the buffer).
 */

/** Whether the sparse attention kernel ran in a take's run, as its log says. */
export type SparseVerdict = 'ran' | 'dense' | 'unknown'

/** One entry of ComfyUI's log buffer: one write to its stdout or stderr. */
export type ComfyLogEntry = { m: string }

const ANSI = /\u001b\[[0-9;]*[A-Za-z]/g

/**
 * The lines of ComfyUI's log entries: the writes joined (a line often arrives as its text and then its newline), colour codes dropped,
 * a carriage return ending a line like a newline (progress bars redraw with one).
 */
export function logLinesOf(entries: readonly ComfyLogEntry[]): string[] {
  return entries.map((entry) => entry.m).join('').replace(ANSI, '').split(/\r\n|\n|\r/).map((line) => line.trim()).filter(Boolean)
}

/**
 * The lines of the run that ended last: after its "got prompt" (or from the start of the buffer, when that line is gone), up to and
 * including its "Prompt executed in". Read right after a run, before another run's lines pile on. Without a "Prompt executed" line
 * (the run ended otherwise), everything after the last "got prompt".
 */
export function runLogSegment(lines: readonly string[]): string[] {
  const ended = lines.findLastIndex((line) => /\bPrompt executed in\b/.test(line))
  const stop = ended < 0 ? lines.length : ended + 1
  let start = 0
  for (let index = stop - 1; index >= 0; index--) {
    if (/\bgot prompt\b/.test(lines[index]!)) { start = index + 1; break }
  }
  return lines.slice(start, stop)
}

/** The lines that say the sparse kernel ran: BlockSparseAttention's producer and consumer paths, Veda's summary with sparse calls. */
const RAN = [/BlockSparseAttention: sparse producer path/, /BlockSparseAttention: sparse \(/, /Attention calls: [1-9]\d* sparse/]
/** The lines that say attention ran dense: BlockSparseAttention's dense reasons, Veda's summary with no sparse call or its "did not run" warning. */
const DENSE = [/BlockSparseAttention: dense\b/, /BlockSparseAttention: .*running dense/, /Attention calls: 0 sparse/, /Veda did not run/]

/** What a run's log lines say about its sparse attention kernel: `ran`, `dense`, or `unknown` when they say nothing. */
export function sparseVerdict(lines: readonly string[]): SparseVerdict {
  if (lines.some((line) => RAN.some((pattern) => pattern.test(line)))) return 'ran'
  if (lines.some((line) => DENSE.some((pattern) => pattern.test(line)))) return 'dense'
  return 'unknown'
}
