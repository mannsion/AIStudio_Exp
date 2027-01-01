/**
 * What an agent reads instead of a model the open workspace's NSFW setting hides. A session, board can keep a choice of
 * one (made while NSFW was on); its runs are refused (enforce.ts), and every word an agent turn sends or shows — its
 * instructions, State, conversation, tool results and activity — passes through `createRedactor`, so the name never reaches the
 * agent or the chat (src/server/agents/provider.ts).
 */
export const HIDDEN_MODEL_TEXT = '(a model hidden by the NSFW setting)'

const EXTENSION = /\.(safetensors|sft|gguf|ckpt|pt|pth|bin)$/i
/** Stems shorter than this are not matched alone (a short one would hide ordinary words). */
const STEM_MIN = 6

const escape = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

export type Redactor = { text(value: string): string; value<T>(value: T): T }

/**
 * A redactor for these loader names (`enforce.ts` `hiddenModelNames`): each is matched whole, as its file name and as its file
 * name without the extension, never inside a longer word. Nothing hidden: both functions return what they get.
 */
export function createRedactor(hidden: Iterable<string>): Redactor {
  const terms = new Set<string>()
  for (const name of hidden) {
    if (!name) continue
    const file = name.split(/[\\/]/).pop() ?? name
    const stem = file.replace(EXTENSION, '')
    terms.add(name)
    terms.add(file)
    if (stem.length >= STEM_MIN) terms.add(stem)
  }
  if (!terms.size) return { text: (value) => value, value: (value) => value }
  const pattern = new RegExp(`(?<![\\p{L}\\p{N}])(?:${[...terms].sort((a, b) => b.length - a.length).map(escape).join('|')})(?![\\p{L}\\p{N}])`, 'giu')
  const text = (value: string) => value.replace(pattern, HIDDEN_MODEL_TEXT)
  const walk = (value: unknown): unknown => typeof value === 'string' ? text(value)
    : Array.isArray(value) ? value.map(walk)
    : value && typeof value === 'object' ? Object.fromEntries(Object.entries(value).map(([key, item]) => [key, walk(item)]))
    : value
  return { text, value: <T>(value: T) => walk(value) as T }
}
