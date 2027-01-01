/**
 * Effective NSFW: a model is NSFW when the user says so (`overrides.nsfw`), else when its source flags it or when its name,
 * version name or tags carry an explicit term (`nsfw-terms.json`; Civitai marks some explicit LoRAs safe). Pure, no I/O,
 * browser-safe; the terms are data, no word is special-cased in code.
 */

import table from './nsfw-terms.json' with { type: 'json' }

const TERMS = table as unknown as { words: string[]; substrings: string[] }
const EXACT = new Set(TERMS.words.filter((word) => !word.endsWith('*')).map((word) => word.toLowerCase()))
const PREFIXES = TERMS.words.filter((word) => word.endsWith('*')).map((word) => word.slice(0, -1).toLowerCase())

/** Why a model counts as NSFW (or not): the user's choice, the source's flag, or the term that matched. */
export type NsfwVerdict = { nsfw: boolean; by: 'override' | 'source' | 'terms' | 'none'; term?: string }

/** The first explicit term found in the name, version name or tags, or null. */
export function nsfwTermIn(name: string | undefined, version: string | undefined, tags: readonly string[] | undefined): string | null {
  const texts = [name, version, ...(tags ?? [])].filter((text): text is string => Boolean(text)).map((text) => text.toLowerCase())
  for (const text of texts) {
    for (const word of text.split(/[^\p{L}\p{N}]+/u)) {
      if (!word) continue
      if (EXACT.has(word)) return word
      const prefix = PREFIXES.find((p) => word.startsWith(p))
      if (prefix) return `${prefix}*`
    }
    const substring = TERMS.substrings.find((s) => text.includes(s))
    if (substring) return substring
  }
  return null
}

/** Whether the name, version name or tags carry an explicit term. */
export function nsfwByTerms(name: string | undefined, version: string | undefined, tags: readonly string[] | undefined): boolean {
  return nsfwTermIn(name, version, tags) !== null
}

export type NsfwInput = {
  /** the source's own flag */
  nsfw: boolean
  overrides?: { nsfw?: boolean }
  name: string
  version?: string
  tags?: readonly string[]
}

/** The effective flag and why: override → source flag → terms. */
export function nsfwVerdict(input: NsfwInput): NsfwVerdict {
  const forced = input.overrides?.nsfw
  if (typeof forced === 'boolean') return { nsfw: forced, by: 'override' }
  if (input.nsfw) return { nsfw: true, by: 'source' }
  const term = nsfwTermIn(input.name, input.version, input.tags)
  return term ? { nsfw: true, by: 'terms', term } : { nsfw: false, by: 'none' }
}

/** `overrides.nsfw` wins when set, else the source's flag or an explicit term. */
export function effectiveNsfw(input: NsfwInput): boolean {
  return nsfwVerdict(input).nsfw
}
