/**
 * A tool call's input or result as the turn log keeps it: JSON, shortened to `agents.traceChars` (ending in "…") when it
 * was longer. A shortened value is read up to its last complete item and closed, so a result view still shows what the
 * log holds; `clipped` says that more existed.
 */
export function parseTraceJson(text: string): { value: unknown; clipped: boolean } {
  try { return { value: JSON.parse(text), clipped: false } } catch { /* shortened, or not JSON */ }
  if (!text.endsWith('…')) return { value: undefined, clipped: false }
  const body = text.slice(0, -1)
  const open: string[] = []
  let inString = false
  let escaped = false
  // where the last complete value inside a container ended, and which containers were open there
  let end = -1
  let closers: string[] = []
  for (let index = 0; index < body.length; index++) {
    const char = body[index]
    if (inString) {
      if (escaped) escaped = false
      else if (char === '\\') escaped = true
      else if (char === '"') inString = false
      continue
    }
    if (char === '"') inString = true
    else if (char === '{') open.push('}')
    else if (char === '[') open.push(']')
    else if (char === '}' || char === ']') { open.pop(); end = index + 1; closers = [...open] }
    else if (char === ',') { end = index; closers = [...open] }
  }
  if (end < 0) return { value: undefined, clipped: true }
  try { return { value: JSON.parse(body.slice(0, end) + closers.reverse().join('')), clipped: true } } catch { return { value: undefined, clipped: true } }
}
