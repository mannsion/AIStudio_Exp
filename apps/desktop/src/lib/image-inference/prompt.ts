import { commaSeparated, type ImagePreset, type PromptStyle } from '~/lib/engines'

/**
 * Prompt composition: what the agent (or the hero prompt) writes plus what the
 * preset and the LoRA always add. Tag prompts get the preset's quality tags in
 * front, then the LoRA's trigger words, each tag once; the negative prompt gets
 * the preset's negative tags. Prose prompts get missing trigger words in front.
 * Composing a composed prompt changes nothing, so a recorded prompt can be
 * rewritten and sent again.
 */
export type ComposedPrompt = { prompt: string; negative: string }

/** Comma-separated tags, split outside parentheses and brackets, trimmed, empty ones dropped. */
export function splitTags(text: string): string[] {
  const tags: string[] = []
  let depth = 0
  let current = ''
  for (let index = 0; index < text.length; index++) {
    const char = text[index]
    if (char === '\\' && index + 1 < text.length) { current += char + text[++index]; continue }
    if (char === '(' || char === '[' || char === '{') depth++
    if ((char === ')' || char === ']' || char === '}') && depth > 0) depth--
    if ((char === ',' || char === '\n') && depth === 0) { tags.push(current); current = ''; continue }
    current += char
  }
  tags.push(current)
  return tags.map((tag) => tag.replace(/\s+/g, ' ').trim()).filter(Boolean)
}

const tagKey = (tag: string) => tag.toLowerCase()

/** "BREAK" written as a tag of its own (between commas): it ends a chunk of the prompt (A1111's syntax), so it is never a duplicate. */
const BREAK_TAG = 'BREAK'

/** Tags in order, each once (case-insensitive); every BREAK stays, but never twice in a row, first or last. */
export function uniqueTags(tags: Iterable<string>): string[] {
  const seen = new Set<string>()
  const result: string[] = []
  for (const tag of tags) {
    if (tag === BREAK_TAG) {
      if (result.length && result.at(-1) !== BREAK_TAG) result.push(tag)
      continue
    }
    const key = tagKey(tag)
    if (seen.has(key)) continue
    seen.add(key)
    result.push(tag)
  }
  if (result.at(-1) === BREAK_TAG) result.pop()
  return result
}

/** Tags joined with commas, a BREAK with spaces ("a, b BREAK c"), so the chunks split cleanly and composing again changes nothing. */
const joinTags = (tags: readonly string[]): string => tags.reduce((text, tag, index) => {
  if (!index) return tag
  return `${text}${tag === BREAK_TAG || tags[index - 1] === BREAK_TAG ? ' ' : ', '}${tag}`
}, '')

export function composePrompt(
  preset: Pick<ImagePreset, 'style' | 'qualityTags' | 'negativeTags'>,
  input: { prompt: string; negative?: string },
  options: { triggerWords?: readonly string[]; guidance: boolean },
): ComposedPrompt {
  const triggers = (options.triggerWords ?? []).map((word) => word.trim()).filter(Boolean)
  const negative = options.guidance ? joinTags(uniqueTags([...preset.negativeTags, ...splitTags(input.negative ?? '')])) : ''
  if (commaSeparated(preset.style)) {
    return { prompt: joinTags(uniqueTags([...preset.qualityTags, ...triggers, ...splitTags(input.prompt)])), negative }
  }
  const text = input.prompt.trim()
  const missing = triggers.filter((word) => !text.toLowerCase().includes(word.toLowerCase()))
  return { prompt: missing.length ? `${missing.join(', ')}. ${text}` : text, negative }
}

/** The prompt without the trigger words it starts with (any order, with their separators); the prompt itself when nothing else is left. */
export function withoutLeadingTriggers(prompt: string, triggers: readonly string[]): string {
  const words = triggers.map((word) => word.trim().toLowerCase()).filter(Boolean).sort((a, b) => b.length - a.length)
  let text = prompt.trim()
  for (let found = true; found && text;) {
    // a whole trigger only: "retro" does not cut "retrofuturist"
    const word = words.find((item) => text.toLowerCase().startsWith(item) && (text.length === item.length || /[\s,.;:]/.test(text[item.length]!)))
    found = Boolean(word)
    if (word) text = text.slice(word.length).replace(/^[\s,.;:]+/, '')
  }
  return text || prompt.trim()
}

/** How prompt parts (e.g. the hero's sections) join in a style: sentences with spaces, tag or phrase groups with commas. */
export function joinPromptParts(parts: readonly string[], style: PromptStyle): string {
  const filled = parts.map((part) => part.trim()).filter(Boolean)
  return commaSeparated(style) ? filled.map((part) => part.replace(/[,\s]+$/, '')).join(', ') : filled.join(' ')
}

/**
 * About how many tokens a text encoder reads in `text`. Measured against Qwen's own tokenizer (the one Qwen-Image 2.1's
 * Qwen3-VL encoder uses): English prompts run about 4.7 characters a token, Chinese about 1.5; this reads 2–3% high,
 * so a prompt it passes fits.
 */
export function promptTokens(text: string): number {
  let ascii = 0
  let other = 0
  for (const char of text) {
    if (char.charCodeAt(0) < 128) ascii++
    else other++
  }
  return Math.ceil(ascii / 4.6 + other * 0.7)
}

/** About how many English words fit in `tokens` (1.2 tokens a word, as measured for `promptTokens`). */
export const wordsIn = (tokens: number) => Math.floor(tokens / 1.2 / 50) * 50

/**
 * Why `prompt` is too long for an engine whose text encoder reads at most `cap` tokens, or null when it fits. Written for
 * the agent that wrote it: it compresses the concept and sends it again (nothing is ever cut).
 */
export function promptCapProblem(prompt: string, cap: number | undefined, engineLabel: string): string | null {
  if (!cap) return null
  const tokens = promptTokens(prompt)
  if (tokens <= cap) return null
  return `Over the cap: this prompt is about ${tokens} tokens and ${engineLabel} reads at most ${cap} (about ${wordsIn(cap)} words). Compress this concept and send it again: keep every subject, detail and piece of text that was asked for, and cut repetition, filler and anything said twice. Nothing was made.`
}
