import { H3_CONTINUE_FRAMES, H3_FPS } from './h3'

/**
 * How much a request asks for, read from the user's own words in code: a number of videos (rows, clips, parts), of scenes or of
 * shots, and a running time for the whole thing. Only what the words state plainly counts; anything else is null and the writer
 * decides. Words to be spoken (in double quotes) never count, a position ("row 3", "scene 2") is not a number of them, and a
 * length said of each clip ("10 second clips", "8 seconds each") is not the running time of the whole.
 *
 * Scratch and Scripts both hold their writer to it: a string asked for as "40 videos" has 40 rows, a "3 minute film" as many clips
 * as three minutes take.
 */

/** One stated number of things: `more` when it is on top of what exists ("5 more rows"), `atMost` when it is a ceiling ("up to 40"). */
export type AskedCount = { count: number; more: boolean; atMost: boolean }

export type AskedSize = {
  /** Videos, rows, clips, parts, segments or episodes. */
  videos: AskedCount | null
  scenes: AskedCount | null
  shots: AskedCount | null
  /** The running time of the whole, in seconds. */
  seconds: number | null
}

const UNITS: Record<string, number> = {
  zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11, twelve: 12, thirteen: 13, fourteen: 14,
  fifteen: 15, sixteen: 16, seventeen: 17, eighteen: 18, nineteen: 19,
}
const TENS: Record<string, number> = { twenty: 20, thirty: 30, forty: 40, fourty: 40, fifty: 50, sixty: 60, seventy: 70, eighty: 80, ninety: 90 }

const ONES = 'one|two|three|four|five|six|seven|eight|nine'
const TEENS = 'ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen'
const TENS_WORDS = Object.keys(TENS).join('|')
/** A number as digits or words, up to the hundreds ("40", "forty", "twenty-five", "a dozen", "a hundred", "a couple of"). */
const NUMBER = `(?:\\d{1,4}(?:\\.\\d)?|(?:${TENS_WORDS})(?:[- ](?:${ONES}))?|${TEENS}|${ONES}|a dozen|half a dozen|a hundred|one hundred|a couple(?: of)?)`

/** The value of a number matched by NUMBER; null when it is none. */
function numberOf(text: string): number | null {
  const word = text.trim().toLowerCase().replace(/\s+/g, ' ')
  if (/^\d/.test(word)) return Number(word)
  if (word === 'a dozen') return 12
  if (word === 'half a dozen') return 6
  if (word === 'a hundred' || word === 'one hundred') return 100
  if (word.startsWith('a couple')) return 2
  if (word in UNITS) return UNITS[word]!
  const [tens, ones] = word.split(/[- ]/)
  if (tens && tens in TENS) return TENS[tens]! + (ones ? UNITS[ones] ?? 0 : 0)
  return null
}

/** The request without the words someone is to say (double quotes of either kind), which never state a size. */
const unquoted = (text: string) => text.replace(/"[^"\n]{0,400}"/g, ' ').replace(/“[^”\n]{0,400}”/g, ' ')

const VIDEO_UNITS = 'videos?|vids?|rows?|clips?|parts?|segments?|episodes?'
/** Up to two plain words between a number and what it counts ("40 short videos", "12 separate night scenes"). */
const BETWEEN = "(?:[a-z'-]+\\s+){0,2}?"
const CEILING = /\b(?:up to|at most|no more than|not more than|max(?:imum)?(?: of)?)\s*$/i
const MORE = /^(?:more|additional|extra|further|new)\b/i
const ANOTHER = /\b(?:another|a further|an extra|an additional|(?:the )?next)\s*$/i
/** A unit word right before the number names a position ("row 3 clips"), never a number of them. */
const POSITION = /\b(?:videos?|rows?|clips?|parts?|scenes?|shots?|segments?|episodes?|takes?|steps?)\s*#?$/i
/** Words before a number that make it some of the things, or each one's share, not how many there are in all. */
const SOME = /\b(?:each|every|per|first|last|these|those|previous|earlier|other|same)\s*$/i
/** Words after the thing counted that make the number a rate ("one row per turn", "one video at a time"). */
const RATE = /^\s*(?:per\b|at a time\b|each\b|every\b|apiece\b|a (?:turn|time|go|call|step|day|scene|shot|row)\b)/i
/** Words after the thing counted that say the number is the whole ("12 shots in all", "40 videos total"). */
const IN_ALL = /^\s*(?:in all|in total|total|altogether|long|all told)\b/i
/**
 * What makes a number a size the user asks for and not a number inside the story ("she films 10 videos"): a word of asking, a
 * word of measure or a joining word right before it. Read on the words just before the number, to their end.
 */
const ASKS = new RegExp(`\\b(?:${[
  'make', 'makes', 'making', 'made', 'out', 'layout', 'set ?up', 'write', 'plan', 'create', 'generate', 'produce', 'render', 'shoot', 'want', 'wants', 'need', 'needs', 'me',
  'do', 'add', 'as', 'in', 'into', 'across', 'over', 'about', 'around', 'roughly', 'approximately', 'total', 'total of', 'least', 'exactly', 'up to', 'most',
  'than', 'max', 'maximum', 'maximum of', 'another', 'further', 'extra', 'additional', 'next', 'be', 'is', 'are', "it'?s", "that'?s", 'of', 'for', 'have', 'has', 'use', 'using',
  'between', 'and', 'to', 'or', 'all', 'with', 'only', 'just',
].join('|')})\\s+(?:the\\s+|an?\\s+|its\\s+|my\\s+|all\\s+|it\\s+|this\\s+|that\\s+|them\\s+)?$`, 'i')
/** A number that opens its sentence or clause ("40 videos of the heist", "The film: 12 scenes"). */
const OPENS = /(?:^|[.!?:;,(\n–—-])\s*(?:an?\s+|the\s+)?$/

/**
 * The stated number of `units` in `text`, the largest when several are stated; null when none is. A number counts only where the
 * words ask for it (ASKS, OPENS, IN_ALL): a wrong size forces a wrong script, a missed one only leaves the writer to decide.
 */
function countOf(text: string, units: string): AskedCount | null {
  // a range ("10 to 15 videos") reads as its larger number: the number right before the unit is the one matched
  const pattern = new RegExp(`(?<![\\w-])(${NUMBER})\\s+(${BETWEEN})(?:${units})\\b`, 'gi')
  let best: AskedCount | null = null
  for (const match of text.matchAll(pattern)) {
    const count = numberOf(match[1]!)
    if (count === null || count < 1 || !Number.isInteger(count)) continue
    const before = text.slice(Math.max(0, match.index - 40), match.index)
    const after = text.slice(match.index + match[0].length, match.index + match[0].length + 24)
    if (POSITION.test(before) || SOME.test(before) || RATE.test(after)) continue
    if (!ASKS.test(before) && !OPENS.test(before) && !IN_ALL.test(after)) continue
    const found: AskedCount = { count, more: MORE.test(match[2] ?? '') || ANOTHER.test(before), atMost: CEILING.test(before) }
    if (!best || found.count > best.count) best = found
  }
  return best
}

/** What a running time is said of: the whole thing, never one clip of it. */
const WHOLE = 'video|film|movie|story|short|string|scratch|script|animation|sequence|piece|trailer|ad|advert|commercial|music video|reel'
const MINUTES = 'minutes?|mins?'
const SECONDS = 'seconds?|secs?'
/** A running time: minutes with optional seconds, or seconds alone, in digits or words ("2 minutes 30 seconds", "a minute and a half", "90 seconds"). */
const TIME = `(?:(?:(${NUMBER}|a|an)\\s+and\\s+a\\s+half|half\\s+a|(${NUMBER}|a|an))[- ]?(${MINUTES}|${SECONDS})(\\s+and\\s+a\\s+half)?(?:\\s+(?:and\\s+)?(${NUMBER})[- ]?(?:${SECONDS}))?)`

/** The seconds of a TIME match whose groups start at `at`. */
function timeOf(match: RegExpMatchArray, at: number): number | null {
  const whole = match[0]
  const [halved, plain, unit, half, extra] = match.slice(at, at + 5)
  const minutes = /^min/i.test(unit ?? '')
  const scale = minutes ? 60 : 1
  const valueOf = (text: string | undefined) => !text ? null : /^an?$/i.test(text.trim()) ? 1 : numberOf(text)
  let seconds: number
  if (!halved && !plain && /\bhalf\s+a[- ]?(?:min|sec)/i.test(whole)) seconds = 0.5 * scale
  else if (halved) { const value = valueOf(halved); if (value === null) return null; seconds = (value + 0.5) * scale }
  else { const value = valueOf(plain); if (value === null) return null; seconds = (value + (half ? 0.5 : 0)) * scale }
  if (extra && minutes) seconds += numberOf(extra) ?? 0
  return seconds > 0 ? seconds : null
}

/** Words that say a length is each clip's, not the whole's. */
const EACH = /\b(?:each|every|per|apiece)\b/i

/** The running time asked for the whole, in seconds; null when the words do not state one plainly. */
function secondsOf(text: string): number | null {
  const found: number[] = []
  const take = (pattern: RegExp, at: number) => {
    for (const match of text.matchAll(pattern)) {
      const around = text.slice(Math.max(0, match.index - 16), match.index + match[0].length + 16)
      if (EACH.test(around)) continue
      const seconds = timeOf(match, at)
      if (seconds !== null) found.push(seconds)
    }
  }
  // "a 3 minute film", "a 90-second short", "two minutes of video"
  take(new RegExp(`\\b${TIME}\\s+(?:long\\s+)?(?:of\\s+)?(?:${BETWEEN})(?:${WHOLE})\\b`, 'gi'), 1)
  // "3 minutes long", "90 seconds in all", "2 minutes total", "3 minutes of footage"
  take(new RegExp(`\\b${TIME}\\s+(?:long|in all|in total|total|in length|of footage|of runtime|of running time)\\b`, 'gi'), 1)
  // "the video should be about 3 minutes", "make it 2 minutes", "total length: 90 seconds", "runs for three minutes"
  take(new RegExp(`\\b(?:${WHOLE}|it|this|whole thing|total|length|runtime|running time|duration)\\b[^.!?\\n]{0,40}?\\b(?:be|is|are|lasts?|lasting|runs?|running|length|runtime|duration|total|about|around|roughly|of|for|:)\\s*(?:about|around|roughly|approximately|at least|exactly|of|for|is|:|\\s)*${TIME}(?!\\s*(?:${VIDEO_UNITS}|scenes?|shots?))`, 'gi'), 1)
  // "make it a minute and a half", "keep the film under 2 minutes"
  take(new RegExp(`\\b(?:make|keep|cut|get|want)\\s+(?:it|this|that|the\\s+(?:whole\\s+)?(?:${WHOLE}|thing))\\s+(?:to\\s+|at\\s+|about\\s+|around\\s+|roughly\\s+|under\\s+|at least\\s+|be\\s+)*${TIME}(?!\\s*(?:${VIDEO_UNITS}|scenes?|shots?))`, 'gi'), 1)
  return found.length ? Math.max(...found) : null
}

/** What `text` asks for in numbers. */
export function askedSize(text: string): AskedSize {
  const words = unquoted(text)
  return { videos: countOf(words, VIDEO_UNITS), scenes: countOf(words, 'scenes?'), shots: countOf(words, 'shots?'), seconds: secondsOf(words) }
}

/**
 * How many clips of `clipSeconds` a running time takes when every clip after the first repeats `overlapSeconds` of the one before
 * (MiniMax H3's continuation: the stitch keeps those frames once). At least one.
 */
export function clipsFor(seconds: number, clipSeconds: number, overlapSeconds = H3_CONTINUE_FRAMES / H3_FPS): number {
  if (!(seconds > 0) || !(clipSeconds > 0)) return 1
  if (seconds <= clipSeconds) return 1
  const adds = Math.max(0.5, clipSeconds - overlapSeconds)
  return 1 + Math.ceil((seconds - clipSeconds) / adds - 1e-9)
}
