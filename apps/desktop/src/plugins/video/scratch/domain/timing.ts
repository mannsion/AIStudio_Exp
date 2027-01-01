import { H3_FPS, H3_SECONDS, H3_WORDS_PER_SECOND, h3Frames, isCameraMoveSentence } from '~/lib/video/h3'
import type { H3Words } from '~/lib/video/types'
import type { ScriptEvent } from '../contracts/types'
import { isWardrobeSentence, sentencesOf } from './story'

/**
 * How long a row's events take in real time, at natural speed (Video › Scratch): a row runs as long as what happens in it, never
 * squeezed into a fixed length and never stretched over one. Pure; the script's checks, laying out and Bit's row warnings share it.
 */

/** A plain action: a reach, a turn, picking something up, sitting down. */
export const ACTION_SECONDS = 3
/** An action that travels (crosses a room, climbs the stairs) or is held (keeps stirring, waits). */
export const LONG_ACTION_SECONDS = 5
/** A garment coming off or going on: an action of its own, one garment at a time. */
export const GARMENT_SECONDS = 4
/** The breath after a line before the next thing happens. */
export const BREATH_SECONDS = 0.5
/** A cut: a beat for the new view to land. */
export const CUT_SECONDS = 1

/** Words of an action that travels. */
const TRAVEL = /\b(walk(?:s|ed|ing)?|cross(?:es|ed|ing)?|strides?|strode|striding|runs?|ran|running|climb\w*|wander\w*|paces?|paced|pacing|across|the length of|all the way|(?:down|up|along) the (?:hall|hallway|corridor|street|stairs|steps|hill|path|road|aisle)|to the (?:other|far) (?:side|end))\b/i
/** Words of an action that is held for a while. */
const HELD = /\b(keeps?|kept|continues?|continued|waits?|waited|lingers?|lingered|for a (?:moment|while|few seconds)|one by one|in turn|gradually)\b/i

/** The quiet before the first words and the first action: one second, two on a continued row (the row above's tail replays there). */
export const quietStart = (continued: boolean) => continued ? 2 : 1
/** The quiet second at the end, so nothing is cut off where the next row starts. */
export const QUIET_END = 1

/** One action's seconds: a plain one about 3 s, a move across a room or a held one 5 s, and 4 s for each garment it takes off or puts on. */
export function actionSeconds(text: string, garments = 0): number {
  const base = TRAVEL.test(text) || HELD.test(text) ? LONG_ACTION_SECONDS : ACTION_SECONDS
  return Math.max(base, garments * GARMENT_SECONDS)
}

const wordCount = (text: string) => text.trim() ? text.trim().split(/\s+/).length : 0

/** One line's seconds: its words at 2.5 a second and a breath. */
export const lineSeconds = (words: string) => wordCount(words) ? wordCount(words) / H3_WORDS_PER_SECOND + BREATH_SECONDS : 0

/** The parts of a row's time: the quiet, the actions, the lines and the cuts, in seconds, and their sum. */
export type RowTime = { quiet: number; actions: number; lines: number; cuts: number; total: number }

/**
 * How long a script row's events take: each action its seconds (`garmentsIn` says how many garments an action's words change),
 * each line its words and a breath, each cut a beat, and the quiet at the start (two seconds on a continued row) and the end.
 */
export function eventsTime(events: readonly ScriptEvent[], continued: boolean, garmentsIn: (text: string) => number = () => 0): RowTime {
  let actions = 0
  let lines = 0
  let cuts = 0
  for (const event of events) {
    if (event.kind === 'action') actions += actionSeconds(event.text, garmentsIn(event.text))
    else if (event.kind === 'line') lines += lineSeconds(event.words)
    else cuts += CUT_SECONDS
  }
  const quiet = quietStart(continued) + QUIET_END
  return { quiet, actions, lines, cuts, total: quiet + actions + lines + cuts }
}

/**
 * How long a string row's words take, read from its shots: every sentence that does something is an action (not shot 1's first
 * sentence on a continued row, which says where everyone is; not a camera move; not a sentence that only says what someone
 * wears), each later shot a cut, every line its words. A hand-written prompt is not read (null).
 */
export function wordsTime(words: Pick<H3Words, 'shots' | 'lines' | 'raw'>, continued: boolean): RowTime | null {
  if (words.raw !== null && words.raw.trim()) return null
  let actions = 0
  for (const [index, shot] of words.shots.entries()) {
    const sentences = sentencesOf(shot.text).filter((sentence) => !isCameraMoveSentence(sentence) && !isWardrobeSentence(sentence))
    for (const [at, sentence] of sentences.entries()) {
      if (index === 0 && at === 0 && continued) continue
      actions += actionSeconds(sentence)
    }
  }
  const lines = words.lines.filter((line) => !line.cutoff).reduce((sum, line) => sum + lineSeconds(line.words), 0)
  const cuts = Math.max(0, words.shots.length - 1) * CUT_SECONDS
  const quiet = quietStart(continued) + QUIET_END
  return { quiet, actions, lines, cuts, total: quiet + actions + lines + cuts }
}

const round2 = (value: number) => Math.round(value * 100) / 100

/** The longest row on H3's grid and the video engine's card (`maxFrames`). */
export const longestRow = (maxFrames?: number) => round2(h3Frames(H3_SECONDS.max, maxFrames) / H3_FPS)

/**
 * A row's length for `seconds` of events: rounded up onto H3's frame grid, at least 4 s and at most the longest row; `over` when
 * the events take longer than the longest row holds (the row is two rows).
 */
export function fitSeconds(seconds: number, maxFrames?: number): { seconds: number; over: boolean } {
  const longest = longestRow(maxFrames)
  const wanted = Math.min(H3_SECONDS.max, Math.max(H3_SECONDS.min, seconds))
  return { seconds: Math.min(longest, round2(h3Frames(wanted, maxFrames) / H3_FPS)), over: seconds > longest + 0.01 }
}

/** How much longer than its events a row may run before H3 stretches them into slow motion. */
export const SLACK_SECONDS = 3

/** The seconds of a running string: each row's seconds, less the frames a continued row repeats of the row above. */
export function runningSeconds(rows: readonly { seconds: number; continued: boolean }[], overlapSeconds: number): number {
  return round2(rows.reduce((sum, row, index) => sum + row.seconds - (index > 0 && row.continued ? overlapSeconds : 0), 0))
}
