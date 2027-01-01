import type { AgentToolDraft } from '../../contracts/agents.ts'

/**
 * A tool call as its arguments stream in, in a few numbers the chat can show while the model is still writing it: how many
 * characters have come, how many items each list holds so far by its path (`scenes`, `scenes[].shots`), and the newest text
 * value written whole. The arguments arrive as JSON text in pieces; the scanner keeps only where it is (the stack of objects
 * and lists and the key it is on), never the text itself, so a call of any length costs the same.
 */

type Frame = { list: boolean; path: string; key: string; expect: 'key' | 'colon' | 'value' | 'next'; fresh: boolean }

/** The most list paths one draft counts (a call with more lists keeps the first ones seen). */
const MAX_PATHS = 24
/** The most characters of the newest text value kept. */
const LAST_CHARS = 160
const KEY_CHARS = 64

export type DraftScanner = { push(delta: string): void; finish(): void; rename(name: string): void; view(): AgentToolDraft }

export function draftScanner(name: string): DraftScanner {
  const draft: AgentToolDraft = { name, characters: 0, items: {}, last: null, done: false }
  const stack: Frame[] = []
  let string: { key: boolean; owner: string; text: string; escaped: boolean; unicode: number } | null = null
  const top = (): Frame | undefined => stack[stack.length - 1]
  /** The path of a value that begins in `frame` (a list's items share one path: `scenes[]`). */
  const valuePath = (frame: Frame | undefined) => !frame ? '' : frame.list ? `${frame.path}[]` : frame.path ? `${frame.path}.${frame.key}` : frame.key
  /** The name a value is written under: its key, or the list it is an item of. */
  const ownerOf = (frame: Frame | undefined) => !frame ? '' : frame.list ? frame.path.split('.').at(-1)?.replace(/\[\]$/, '') ?? '' : frame.key
  /** A value begins in the frame on top: a list counts it as an item, an object has its value. */
  const begin = () => {
    const frame = top()
    if (!frame) return
    if (frame.list) {
      if (!frame.fresh) return
      frame.fresh = false
      if (frame.path in draft.items || Object.keys(draft.items).length < MAX_PATHS) draft.items[frame.path] = (draft.items[frame.path] ?? 0) + 1
    } else frame.expect = 'next'
  }
  const step = (char: string) => {
    if (string) {
      if (string.unicode > 0) { string.unicode--; return }
      if (string.escaped) {
        string.escaped = false
        if (char === 'u') { string.unicode = 4; return }
        if (string.text.length < (string.key ? KEY_CHARS : LAST_CHARS + 1)) string.text += char === 'n' || char === 't' || char === 'r' ? ' ' : char
        return
      }
      if (char === '\\') { string.escaped = true; return }
      if (char === '"') {
        const done = string
        string = null
        const frame = top()
        if (done.key) { if (frame && !frame.list) { frame.key = done.text; frame.expect = 'colon' } return }
        const text = done.text.replace(/\s+/g, ' ').trim()
        if (text.length >= 2) draft.last = { key: done.owner, text: text.length > LAST_CHARS ? `${text.slice(0, LAST_CHARS - 1)}…` : text }
        return
      }
      if (string.text.length < (string.key ? KEY_CHARS : LAST_CHARS + 1)) string.text += char
      return
    }
    if (char === ' ' || char === '\n' || char === '\r' || char === '\t') return
    const frame = top()
    switch (char) {
      case '"':
        if (frame && !frame.list && frame.expect === 'key') { string = { key: true, owner: '', text: '', escaped: false, unicode: 0 }; return }
        begin()
        string = { key: false, owner: ownerOf(frame), text: '', escaped: false, unicode: 0 }
        return
      case '{': case '[': {
        const path = valuePath(frame)
        begin()
        stack.push(char === '[' ? { list: true, path, key: '', expect: 'value', fresh: true } : { list: false, path, key: '', expect: 'key', fresh: false })
        return
      }
      case '}': case ']': stack.pop(); return
      case ':': if (frame && !frame.list) frame.expect = 'value'; return
      case ',': if (frame?.list) frame.fresh = true; else if (frame) frame.expect = 'key'; return
      default: begin() // a number, true, false or null: its first character begins it, the rest change nothing
    }
  }
  return {
    push(delta) {
      draft.characters += delta.length
      for (const char of delta) step(char)
    },
    finish() { draft.done = true },
    rename(next) { if (next) draft.name = next },
    view: () => ({ ...draft, items: { ...draft.items }, last: draft.last ? { ...draft.last } : null }),
  }
}
