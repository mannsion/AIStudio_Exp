/**
 * The story's words, for a string's rows and for the Writer's script alike: a sentence as its content words, and whether a later
 * row tells an earlier one again. H3 acts out every action its words name, so a later row that names what an earlier row showed
 * plays it again. Bit's row warnings (server/agent/handles.ts `repeatsOf`) and the script's checks (domain/script.ts) share it.
 */

/** Small and camera words a shot repeats without telling anything again. */
const FILLER = new Set([
  'a', 'an', 'the', 'and', 'or', 'but', 'of', 'to', 'in', 'on', 'at', 'by', 'for', 'with', 'from', 'into', 'onto', 'as', 'her', 'his', 'their', 'its',
  'she', 'he', 'they', 'it', 'him', 'them', 'is', 'are', 'was', 'were', 'be', 'then', 'while', 'that', 'this', 'up', 'down', 'out', 'over', 'off', 'again', 'still',
  'just', 'very', 'slowly', 'small', 'large', 'amplitude', 'speed', 'camera', 'shot', 'slow', 'fast', 'frame', 'carries', 'moment', 'continues', 'keeps', 'goes',
])

/** A sentence that only says what someone wears (the wardrobe sentences code writes, domain/wardrobe.ts): never an action, never a retelling. */
export const isWardrobeSentence = (sentence: string) => /^\s*[A-Z][\w'’-]*(?:\s+[A-Z][\w'’-]*){0,3}\s+(?:now\s+)?wears\b/.test(sentence)

export const sentencesOf = (text: string) => text.split(/(?<=[.!?])\s+/).map((sentence) => sentence.trim()).filter(Boolean)

/** A sentence's clauses: an action told again often hides beside the new one ("walks along the pavement as an umbrella falls"). */
const clausesOf = (sentence: string) => sentence.split(/\s*(?:[,;:—–]|\s-\s|\b(?:and then|then|and|as|while|before|after|until|when)\b)\s*/i).map((clause) => clause.trim()).filter(Boolean)

/** A word's stem, so "walks", "walked" and "walking" read alike. */
function stem(word: string): string {
  let base = word
  if (base.length >= 6 && base.endsWith('ing')) base = base.slice(0, -3)
  else if (base.length >= 5 && (base.endsWith('ed') || base.endsWith('es'))) base = base.slice(0, -2)
  else if (base.length >= 4 && base.endsWith('s') && !base.endsWith('ss')) base = base.slice(0, -1)
  return /([^aeiou])\1$/.test(base) ? base.slice(0, -1) : base
}

/** A text's content words, each once and stemmed: small and camera words and the cast's names (`names`) left out. */
export const contentWords = (text: string, names: ReadonlySet<string>) => [...new Set(text.toLowerCase().replace(/[^\p{L}\p{N}\s']/gu, ' ').split(/\s+/)
  .map((word) => word.replace(/^'+|'+$/g, '').replace(/'s$/, '')).filter((word) => word.length > 2 && !FILLER.has(word) && !names.has(word)).map(stem))]

/** Whether a stretch of words is mostly one sentence's: at least `least` of its words, and two thirds of them, are there. */
export const tellsOf = (mine: readonly string[], theirs: ReadonlySet<string>, least: number) => {
  const shared = mine.filter((word) => theirs.has(word)).length
  return shared >= least && shared / mine.length >= 2 / 3
}

/** The cast's names as words: every row may name its people again. */
export const castNames = (cast: readonly { name?: string }[]) => new Set(cast.flatMap((speaker) => (speaker.name ?? '').toLowerCase().split(/\s+/).filter(Boolean)))

/** One sentence of an earlier row, as its content words. */
export type StorySentence = { row: number; words: ReadonlySet<string> }

/** The sentences of earlier rows' texts (`row` numbered from 1), each as its content words. */
export const storySentences = (rows: readonly { row: number; texts: readonly string[] }[], names: ReadonlySet<string>): StorySentence[] =>
  rows.flatMap((item) => item.texts.flatMap((text) => sentencesOf(text).filter((sentence) => !isWardrobeSentence(sentence)).map((sentence) => ({ row: item.row, words: new Set(contentWords(sentence, names)) }))))

/**
 * The sentences of a later row's `texts` that tell an earlier row's again: a sentence, or a clause of it, of four or more content
 * words that shares two thirds of them, and at least four, with one sentence of `earlier` (the first such row is named). Saying
 * where the row starts (`start`: the row above's ending, its take's described last frame or its planned ends) is not a repeat:
 * a later row opens on those frames, says where everyone is, then shows what happens next.
 */
export function retold(texts: readonly string[], earlier: readonly StorySentence[], start: readonly string[], names: ReadonlySet<string>): { row: number; sentence: string }[] {
  const from = start.filter((text) => text.trim()).map((text) => new Set(contentWords(text, names)))
  const found: { row: number; sentence: string }[] = []
  for (const text of texts) {
    for (const sentence of sentencesOf(text)) {
      // what someone wears, said from the record, is where the row stands, never a retelling
      if (isWardrobeSentence(sentence)) continue
      const told = [sentence, ...clausesOf(sentence)].map((part) => contentWords(part, names)).filter((mine) => mine.length >= 4 && !from.some((words) => tellsOf(mine, words, 3)))
        .map((mine) => earlier.find((item) => tellsOf(mine, item.words, 4))).find(Boolean)
      if (told) found.push({ row: told.row, sentence })
    }
  }
  return found
}
