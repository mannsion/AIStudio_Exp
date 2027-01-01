import { askedSize } from '~/lib/video/asked'
import type { AskedFor, OutlineScene, ScriptsSession } from '../contracts/types'

/**
 * The whole story the user asked for: its outline (every scene in order, one line each, in Bit's memory) and the size the user's own
 * words state (`askedSize`, read in code). Scene N of the outline is written once the script has N scenes. Pure: the plan tool, the
 * drive, Bit's State and the Outline rail read it.
 */

/** The longest words an asked size keeps of what it was read from. */
const WORDS_KEPT = 300

/**
 * The size asked for, read from the user's words (the turn's request, the drive's goal) in that order: each of scenes, shots and
 * seconds from the first text that states it, else what was asked before. A count said as "more" (on top of what exists) is no
 * size of the whole and is left out. Undefined when nothing is stated anywhere.
 */
export function askedFrom(texts: readonly (string | null | undefined)[], before?: AskedFor): AskedFor | undefined {
  let scenes: number | null = null
  let shots: number | null = null
  let seconds: number | null = null
  const words: string[] = []
  for (const text of texts) {
    if (!text?.trim()) continue
    const size = askedSize(text)
    // a number of the whole only: "more" is on top of what exists and "at most" a ceiling, neither a size to hold the story to;
    // videos and clips asked of a script are its shots (one take each)
    const whole = (count: typeof size.scenes) => count && !count.more && !count.atMost ? count.count : null
    const found = { scenes: whole(size.scenes), shots: whole(size.shots) ?? whole(size.videos), seconds: size.seconds }
    const used = (scenes === null && found.scenes !== null) || (shots === null && found.shots !== null) || (seconds === null && found.seconds !== null)
    scenes ??= found.scenes
    shots ??= found.shots
    seconds ??= found.seconds
    if (used) words.push(text.trim())
  }
  if (scenes === null && shots === null && seconds === null) return before
  return {
    scenes: scenes ?? before?.scenes ?? null, shots: shots ?? before?.shots ?? null, seconds: seconds ?? before?.seconds ?? null,
    words: words.join(' / ').slice(0, WORDS_KEPT),
  }
}

/** Why an outline does not fit the scenes asked for; null when it does (or no number of scenes was asked). */
export function outlineProblem(outline: readonly Pick<OutlineScene, 'title'>[], asked: AskedFor | undefined): string | null {
  if (!asked?.scenes || outline.length === asked.scenes) return null
  return `The user asked for ${asked.scenes} scenes (${JSON.stringify(asked.words)}), and the outline has ${outline.length}: outline every scene of the whole story, ${asked.scenes} in all, one line each.`
}

const secondsWords = (seconds: number) => seconds >= 90 ? `about ${Math.round(seconds / 6) / 10} minutes` : `${Math.round(seconds)} seconds`

/** The size asked, in words: "8 scenes, about 3 minutes"; null when nothing was asked. */
export function askedWords(asked: AskedFor | undefined): string | null {
  if (!asked) return null
  const parts = [
    asked.scenes ? `${asked.scenes} ${asked.scenes === 1 ? 'scene' : 'scenes'}` : '',
    asked.shots ? `${asked.shots} ${asked.shots === 1 ? 'shot' : 'shots'}` : '',
    asked.seconds ? secondsWords(asked.seconds) : '',
  ].filter(Boolean)
  return parts.length ? parts.join(', ') : null
}

/** One scene of the outline with whether it is written: the script has a scene at its place. */
export type OutlineEntry = OutlineScene & { number: number; written: boolean }

/** The outline with what is written of it. */
export function outlineEntries(session: Pick<ScriptsSession, 'scenes' | 'memory'>): OutlineEntry[] {
  return (session.memory?.outline ?? []).map((scene, at) => ({ ...scene, number: at + 1, written: at < session.scenes.length }))
}
