import type { Entity } from '../contracts/types'

const FILLER = new Set(['is', 'are', 'was', 'has', 'have', 'had', 'wears', 'wear', 'wearing', 'a', 'an', 'the', 'her', 'his', 'their', 'its', 'with', 'who', 'that', 'she', 'he', 'they', 'so', 'very'])
/** The longest phrase the fallback keeps: longer pieces of a card are sentences, which a tag model reads as noise. */
const FALLBACK_WORDS = 3

/**
 * A deterministic fallback from written words to short tag-like phrases: split at sentence ends, commas, semicolons, " and " and
 * " with ", drop articles and filler verbs, lowercase, keep phrases of one to three words, without repeats. Used only when an entry
 * has no tags and none could be asked for; prose that yields nothing tag-like gives nothing.
 */
export function tagsFromWords(text: string): string {
  const seen = new Set<string>()
  const out: string[] = []
  for (const part of text.split(/[.!?\n]+|,|;|\s+and\s+|\s+with\s+/i)) {
    const words = part.toLowerCase().replace(/[^\p{L}\p{N}\s'-]/gu, ' ').split(/\s+/).filter(Boolean)
    while (words.length && FILLER.has(words[0])) words.shift()
    const kept = words.filter((word) => !['is', 'has', 'wears'].includes(word))
    if (kept.length < 1 || kept.length > FALLBACK_WORDS) continue
    const tag = kept.join(' ')
    if (seen.has(tag)) continue
    seen.add(tag)
    out.push(tag)
  }
  return out.join(', ')
}

/** The people count tag of a character: from its tags if they have one, else from the words of its card. */
export function countTag(entity: Pick<Entity, 'card'> & { tags?: string }): string {
  const text = `${entity.tags ?? ''} ${entity.card}`.toLowerCase()
  if (/\b(woman|girl|female|she|her)\b|\b1girl\b/.test(text)) return '1girl'
  if (/\b(man|boy|male|he|his)\b|\b1boy\b/.test(text)) return '1boy'
  return ''
}

/** What one Danbooru tag looks like: lowercase words, digits, spaces, apostrophes, hyphens and escaped parentheses; one to four words. */
const TAG = /^[a-z0-9][a-z0-9' \\()-]{0,48}$/
const WORDS_MAX = 4
/** Words no tag starts with: a model answering as a chat, or a sentence. */
const CHATTER = /^(hi|hello|hey|sure|here|how can i|i |you |the |a |an |it |this |that |so |and |as |of |to |in |on |at |with |for |is |are |was |were )/

/**
 * Tags as the booru writes them, from any text (a model's answer, a pasted line, the card): split at commas and line ends, lowercased,
 * underscores to spaces, one to four words each, no sentence punctuation, no chatter, no repeats; anything else is dropped. Empty
 * when fewer than two tags are left, so a greeting or a paragraph never becomes a prompt.
 */
export function normalizeTags(text: string): string {
  const seen = new Set<string>()
  const out: string[] = []
  for (const raw of text.split(/[,\n]+/)) {
    const tag = raw.trim().toLowerCase().replace(/_/g, ' ').replace(/\s+/g, ' ').replace(/^[\s"'*`]+|[\s"'*`.]+$/g, '')
    if (!tag || !TAG.test(tag) || tag.split(' ').length > WORDS_MAX || CHATTER.test(tag) || /[.!?:;—]/.test(tag)) continue
    if (seen.has(tag)) continue
    seen.add(tag)
    out.push(tag)
  }
  return out.length >= 2 ? out.slice(0, 60).join(', ') : ''
}
