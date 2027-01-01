/**
 * Tool-call arguments as the tool's valibot schema wants them, put right instead of refused. A local model writing qwen3_coder
 * XML sends every argument as text (or a stringified list), and any model now and then names a parameter its own way or adds one
 * the tool does not have. Before validation a call is mended by the declared schema: a parameter named in another case or style
 * (`Shot`, `shotNumber`, `shot_id`; `shot` for `shots`) or by one of the tool's `aliases` takes its own name, one a strict tool
 * does not have is left out, and a value that does not validate is converted: numbers (also "shot 3"), booleans (also yes/no),
 * text from a number or a list, a choice's word in any case or spacing, JSON arrays/objects, comma lists, and "null", "" or null
 * for an optional parameter (left out). A value that already validates is never touched. Then the tool fills in what it can tell
 * for itself (`infer`: the shot a drive is on), and only what is still wrong comes back, as short teaching text. Every change is
 * said in a note the result carries (`adjusted`), so the model learns the right call without a failed one.
 */
import * as v from 'valibot'
import type { AgentTool, JsonValue } from './tools'

type Node = { type?: string; wrapped?: Node; entries?: Record<string, Node>; item?: Node; options?: unknown[]; literal?: unknown }

const ABSENT = Symbol('absent')
const valid = (node: unknown, value: unknown) => v.safeParse(node as v.GenericSchema, value).success
const unwrapNewline = (text: string) => text.replace(/^\r?\n/, '').replace(/\r?\n$/, '')
/** Case, spacing and punctuation never matter in a parameter's name or a choice's word. */
const squash = (text: string) => text.toLowerCase().replace(/[^a-z0-9]/g, '')
const OBJECTS = new Set(['object', 'strict_object', 'loose_object'])
const isRecord = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)

/** A comma right before a closing bracket or brace (a trailing comma). */
const TRAILING_COMMA = new RegExp(',\\s*(?=[\\]}])', 'g')

/**
 * JSON a model wrote as text (a list or an object sent as a string), read leniently: raw line breaks and tabs inside its strings and
 * trailing commas are put right. `error` is the parser's own words when even that fails.
 */
/** JSON.parse answering null instead of throwing. */
function parsedJson(text: string): { value: unknown } | null {
  try {
    return { value: JSON.parse(text) }
  } catch {
    return null
  }
}

export function looseJson(text: string): { ok: true; value: unknown; closed?: number } | { ok: false; error: string } {
  const direct = parsedJson(text)
  if (direct) return { ok: true, value: direct.value }
  let fixed = ''
  let inString = false
  let escaped = false
  for (const char of text) {
    if (inString) {
      if (escaped) escaped = false
      else if (char === '\\') escaped = true
      else if (char === '"') inString = false
      fixed += char === '\n' ? '\\n' : char === '\r' ? '\\r' : char === '\t' ? '\\t' : char
      continue
    }
    if (char === '"') inString = true
    fixed += char
  }
  // trailing commas go; last, the shapes a model gets wrong in a long call (a missing or extra bracket, an object's opening brace
  // left out, keys without quotes, single quotes) are mended as it is read
  const trimmed = fixed.replace(TRAILING_COMMA, '')
  const repaired = repairedJson(trimmed)
  // text cut off before its end (a call the model never finished) is not mended: its missing end would be lost without a word. Text
  // that stops in the middle of its closing brackets (`…blacktop."}]}]` where `}]` more were due) was finished: the model miscounted
  // its closers in a long call, so the missing ones are added and `closed` says how many (the caller tells the model)
  const finished = !repaired.cutOff || repaired.endsClosing
  const mended = parsedJson(trimmed) ?? (finished ? parsedJson(repaired.text.replace(TRAILING_COMMA, '')) : null)
  if (mended) return { ok: true, value: mended.value, ...repaired.cutOff && repaired.closed ? { closed: repaired.closed } : {} }
  let error = 'not valid JSON'
  try {
    JSON.parse(text)
  } catch (cause) {
    error = cause instanceof Error ? cause.message : String(cause)
  }
  return { ok: false, error }
}

/**
 * Whether a quote mark at `from - 1` ends its string: what follows it (spaces aside) is the end, a closing bracket or brace, a colon,
 * or a comma that another value or key follows. Anything else ("she says "Bedroom." and goes") means the quote is part of the words.
 */
function closesString(text: string, from: number): boolean {
  const rest = text.slice(from).trimStart()
  if (!rest || /^[}\]:]/.test(rest)) return true
  if (!rest.startsWith(',')) return false
  return /^,\s*(["'{\[\-\d]|true\b|false\b|null\b|[A-Za-z_][A-Za-z0-9_]*\s*:)/.test(rest)
}

/**
 * JSON text with its brackets put right as it is read: a closer that does not match closes what is still open first, one with
 * nothing open is dropped, what is left open at the end is closed, a list item that starts `"key":` gets the brace it lacks, a bare
 * key (`name:`) gets its quotes and a single-quoted string becomes a double-quoted one.
 */
function repairedJson(text: string): { text: string; cutOff: boolean; closed: number; endsClosing: boolean } {
  let out = ''
  const stack: string[] = []
  let quote: '"' | "'" | null = null
  let escaped = false
  /** The last character written outside a string, spaces aside. */
  const lastSignificant = () => out.trimEnd().slice(-1)
  for (let at = 0; at < text.length; at++) {
    const char = text[at]!
    if (quote) {
      if (escaped) { escaped = false; out += char; continue }
      if (char === '\\') { escaped = true; out += char; continue }
      // a quote mark inside the words ("she says "Bedroom." and goes") is kept as a quote: a string ends only where JSON can go on
      if (char === quote && closesString(text, at + 1)) { quote = null; out += '"'; continue }
      out += char === '"' ? '\\"' : char
      continue
    }
    if (char === '"' || char === "'") {
      // a string where a list expects an item and a colon follows it: a key, so an object starts here whose brace is missing
      if (stack.at(-1) === ']' && ['[', ','].includes(lastSignificant())) {
        const end = text.indexOf(char, at + 1)
        if (end > at && /^\s*:/.test(text.slice(end + 1))) { out += '{'; stack.push('}') }
      }
      quote = char
      out += '"'
      continue
    }
    if (char === '{' || char === '[') { stack.push(char === '{' ? '}' : ']'); out += char; continue }
    if (char === '}' || char === ']') {
      while (stack.length && stack.at(-1) !== char) out += stack.pop()
      if (stack.length) { stack.pop(); out += char }
      continue
    }
    // a bare key where an object expects one: quoted
    if (/[A-Za-z_]/.test(char) && stack.at(-1) === '}' && ['{', ','].includes(lastSignificant())) {
      const word = /^[A-Za-z_][A-Za-z0-9_]*/.exec(text.slice(at))![0]
      if (/^\s*:/.test(text.slice(at + word.length))) { out += `"${word}"`; at += word.length - 1; continue }
    }
    out += char
  }
  const cutOff = quote !== null || stack.length > 0
  // the text stops right after a closing bracket or brace, outside any string: the model was closing its lists when it stopped
  const endsClosing = quote === null && /[}\]]$/.test(out.trimEnd())
  const closed = stack.length
  if (quote) out += '"'
  while (stack.length) out += stack.pop()
  return { text: out, cutOff, closed, endsClosing }
}
/** Text that is meant as JSON: it opens a list or an object. */
const jsonish = (text: string) => /^\s*[[{]/.test(text)

/** Says, in `notes`, that a list or object sent as JSON text had its last closers added (`looseJson`'s `closed`). */
function noteClosed(notes: string[] | undefined, where: string, closed: number | undefined) {
  if (!notes || !closed) return
  notes.push(`${where || 'The call'}: its last ${closed} closing ${closed === 1 ? 'bracket was' : 'brackets were'} missing and ${closed === 1 ? 'was' : 'were'} added; check the answer has everything you sent.`)
}

function coerce(node: Node, value: unknown, notes?: string[], where = ''): unknown {
  if (valid(node, value)) return value
  switch (node.type) {
    case 'optional': case 'exact_optional': case 'undefinedable': case 'nullish': case 'nullable': {
      const takesNull = node.type === 'nullable' || node.type === 'nullish'
      if (value === null && !takesNull) return ABSENT
      if (typeof value === 'string' && ['', 'null'].includes(value.trim().toLowerCase())) return node.type === 'nullable' ? null : ABSENT
      return coerce(node.wrapped!, value, notes, where)
    }
    case 'number': {
      if (typeof value !== 'string') return value
      const text = value.trim()
      if (text !== '' && Number.isFinite(Number(text))) return Number(text)
      // one number in a few words: "shot 3", "#2", "8 seconds"
      const numbers = text.match(/-?\d+(?:\.\d+)?/g)
      return numbers?.length === 1 && text.length <= 24 ? Number(numbers[0]) : value
    }
    case 'boolean': {
      if (typeof value === 'number') return value === 1 ? true : value === 0 ? false : value
      const text = typeof value === 'string' ? value.trim().toLowerCase() : ''
      return ['true', 'yes', 'y', 'on', '1'].includes(text) ? true : ['false', 'no', 'n', 'off', '0'].includes(text) ? false : value
    }
    case 'string': {
      if (typeof value === 'string') return unwrapNewline(value)
      if (typeof value === 'number' || typeof value === 'boolean') return String(value)
      // a list where the tool takes text ("Mara, Lantern")
      return Array.isArray(value) && value.every((item) => typeof item === 'string' || typeof item === 'number') ? value.map(String).join(', ') : value
    }
    case 'picklist': case 'literal': {
      if (typeof value !== 'string') return value
      const text = unwrapNewline(value)
      const options = node.type === 'picklist' ? node.options ?? [] : [node.literal]
      const hits = options.filter((option) => typeof option === 'string' && squash(option) === squash(text))
      return hits.length === 1 ? hits[0] : text
    }
    case 'array': {
      let list = value
      if (typeof list === 'string') {
        const text = list.trim()
        if (jsonish(text)) {
          // a list sent as JSON text: read it (an object alone is a list of one); text that does not parse stays as it is, so the
          // answer says it is not valid JSON instead of splitting it at its commas into nonsense
          const read = looseJson(text)
          if (!read.ok) return value
          noteClosed(notes, where, read.closed)
          list = Array.isArray(read.value) ? read.value : [read.value]
        } else list = text === '' ? [] : text.split(',').map((part) => part.trim()).filter(Boolean)
      } else if (list !== undefined && list !== null && !Array.isArray(list)) list = [list]
      return Array.isArray(list) ? list.map((item, index) => { const out = coerce(node.item!, item, notes, `${where}.${index}`); return out === ABSENT ? item : out }) : value
    }
    case 'object': case 'strict_object': case 'loose_object': {
      let data = value
      if (typeof data === 'string' && data.trim().startsWith('{')) { const read = looseJson(data.trim()); if (read.ok) { data = read.value; noteClosed(notes, where, read.closed) } }
      if (!isRecord(data)) return value
      const out: Record<string, unknown> = { ...data }
      for (const [key, entry] of Object.entries(node.entries ?? {})) {
        if (!(key in out)) { if (entry.type === 'nullable') out[key] = null; continue }
        const fixed = coerce(entry, out[key], notes, where ? `${where}.${key}` : key)
        if (fixed === ABSENT) delete out[key]; else out[key] = fixed
      }
      return out
    }
    case 'union': {
      for (const option of (node.options ?? []) as Node[]) {
        const own: string[] = []
        const fixed = coerce(option, value, own, where)
        if (fixed !== ABSENT && valid(option, fixed)) { notes?.push(...own); return fixed }
      }
      return value
    }
    default: return value
  }
}

export function coerceToolArguments(schema: unknown, args: unknown, notes?: string[]): unknown {
  const fixed = coerce(schema as Node, args, notes)
  return fixed === ABSENT ? args : fixed
}

/** Words a model puts after a parameter's name ("shot_number", "anchorName"). */
const SUFFIXES = ['number', 'num', 'no', 'nr', 'id', 'index', 'idx', 'name']

/** The parameter a name means: itself, the same in another case or style, one of the tool's aliases, it with a number or name suffix, its singular or plural; null when none or several. */
function parameterOf(key: string, names: readonly string[], aliases: Readonly<Record<string, readonly string[]>>): string | null {
  if (names.includes(key)) return key
  const wanted = squash(key)
  const stages: ((name: string) => boolean)[] = [
    (name) => squash(name) === wanted,
    (name) => (aliases[name] ?? []).some((alias) => squash(alias) === wanted),
    (name) => SUFFIXES.some((suffix) => wanted === squash(name) + suffix),
    (name) => wanted === `${squash(name)}s` || squash(name) === `${wanted}s`,
  ]
  for (const stage of stages) {
    const hits = names.filter(stage)
    if (hits.length) return hits.length === 1 ? hits[0]! : null
  }
  return null
}

/** The call's arguments under the tool's own names; one a strict (or plain) tool does not have is left out. Each change goes in `notes`. */
function renamed(node: Node, args: unknown, aliases: Readonly<Record<string, readonly string[]>>, notes: string[]): unknown {
  let data = args
  if (typeof data === 'string' && data.trim().startsWith('{')) { const read = looseJson(data.trim()); if (read.ok) data = read.value }
  if (!OBJECTS.has(node.type ?? '') || !isRecord(data)) return data
  const names = Object.keys(node.entries ?? {})
  // the names the tool has come first, so a renamed one never overwrites a value given under its own name
  const out: Record<string, unknown> = Object.fromEntries(Object.entries(data).filter(([key]) => names.includes(key)))
  for (const [key, value] of Object.entries(data)) {
    if (names.includes(key)) continue
    const name = parameterOf(key, names, aliases)
    if (name && !(name in out)) { out[name] = value; notes.push(`"${key}" is read as ${name}.`); continue }
    if (node.type === 'loose_object') { out[key] = value; continue }
    notes.push(name ? `"${key}" repeats ${name}: it was left out.` : `"${key}" is not a parameter of this tool: it was left out.`)
  }
  return out
}

const WRAPPERS = new Set(['optional', 'exact_optional', 'undefinedable', 'nullish', 'nullable'])
const unwrapped = (node: Node): Node => WRAPPERS.has(node.type ?? '') && node.wrapped ? unwrapped(node.wrapped) : node

/**
 * The fields inside a call's lists and objects under their own names, the way `renamed` does it for the call itself: a field named
 * in another style takes its own name, and one the schema has no place for is left out, each said in `notes` with where it was
 * (`scenes.1.shots.9.time_passed`). A long call (a whole script) is then not refused for one stray field deep inside it. A union
 * (an event that is an action or a line) is tidied as the first of its options the value then fits.
 */
function tidied(node: Node, value: unknown, path: string, notes: string[]): unknown {
  const shape = unwrapped(node)
  if (shape.type === 'array' && Array.isArray(value) && shape.item) return value.map((item, index) => tidied(shape.item!, item, `${path}.${index}`, notes))
  if (shape.type === 'union' && isRecord(value)) {
    for (const option of (shape.options ?? []) as Node[]) {
      const own: string[] = []
      const attempt = tidied(option, value, path, own)
      if (valid(option, coerceToolArguments(option, attempt))) { notes.push(...own); return attempt }
    }
    return value
  }
  if (!OBJECTS.has(shape.type ?? '') || !isRecord(value)) return value
  const names = Object.keys(shape.entries ?? {})
  const out: Record<string, unknown> = {}
  for (const [key, item] of Object.entries(value)) {
    const name = names.includes(key) ? key : parameterOf(key, names, {})
    if (name && !(name in out) && (name === key || !(name in value))) {
      out[name] = tidied(shape.entries![name]!, item, `${path}.${name}`, notes)
      if (name !== key) notes.push(`${path.slice(1)}.${key} is read as ${name}.`)
      continue
    }
    if (shape.type === 'loose_object') { out[key] = item; continue }
    notes.push(`${path.slice(1)}.${key} is not a field there: it was left out.`)
  }
  return out
}

export type ToolInput = { ok: true; data: unknown; notes: string[] } | { ok: false; error: string }

/** A call's arguments as its tool takes them: renamed, converted, filled in where the tool can tell (`infer`), then checked. */
export async function toolInput(tool: Pick<AgentTool, 'name' | 'description' | 'input' | 'aliases' | 'infer'>, args: unknown): Promise<ToolInput> {
  const notes: string[] = []
  let prepared = coerceToolArguments(tool.input, renamed(tool.input as Node, args ?? {}, tool.aliases ?? {}, notes), notes)
  // what is inside its lists and objects too (a field misplaced deep in a long call), then converted again
  if (isRecord(prepared) && !v.safeParse(tool.input as v.GenericSchema, prepared).success) prepared = coerceToolArguments(tool.input, tidied(tool.input as Node, prepared, '', notes))
  if (tool.infer && isRecord(prepared)) {
    const filled = await tool.infer(prepared).catch(() => null)
    if (filled) { prepared = coerceToolArguments(tool.input, filled.args); notes.push(...filled.notes) }
  }
  const parsed = v.safeParse(tool.input as v.GenericSchema, prepared)
  if (!parsed.success) return { ok: false, error: toolArgumentError(tool.name, tool.description, parsed.issues, args) }
  return { ok: true, data: parsed.output, notes }
}

/** A result with the notes of what was put right in its call (`adjusted`, after the tool's own), when it is an object. */
export function withNotes(output: JsonValue, notes: readonly string[]): JsonValue {
  if (!notes.length || !isRecord(output)) return output
  const own = Array.isArray(output.adjusted) ? output.adjusted : []
  return { ...output, adjusted: [...notes, ...own] }
}

function show(value: unknown): string {
  if (value === undefined) return 'nothing'
  const text = typeof value === 'string' ? JSON.stringify(value) : JSON.stringify(value) ?? String(value)
  return text.length > 40 ? `${text.slice(0, 39)}…` : text
}

function wants(issue: v.BaseIssue<unknown>): string {
  const expected = issue.expected ?? ''
  if (issue.kind === 'validation') return `a value ${expected.startsWith('>') || expected.startsWith('<') ? expected : `matching ${expected}`}`
  if (issue.type === 'picklist' || issue.type === 'literal') return `one of ${expected.replace(/[()]/g, '').replace(/ \| /g, ', ')}`
  return `${expected || 'a valid value'}`
}

/** What went wrong with a call's arguments, one line per parameter, and the tool's own example call when it has one. */
export function toolArgumentError(name: string, description: string, issues: v.BaseIssue<unknown>[], _args?: unknown): string {
  const lines = issues.map((issue) => {
    const key = issue.path?.map((item) => String(item.key)).join('.') || 'input'
    const missing = issue.input === undefined
    // a list or an object sent as text that is not valid JSON: say so, with the parser's words, rather than what it wanted
    if (typeof issue.input === 'string' && jsonish(issue.input) && (issue.expected === 'Array' || issue.expected === 'Object')) {
      const read = looseJson(issue.input.trim())
      if (!read.ok) {
        // where it broke, in its own words: an unescaped quote inside a text is the usual cause
        const at = Number(/position (\d+)/.exec(read.error)?.[1] ?? Number.NaN)
        const near = Number.isFinite(at) ? ` Near: …${issue.input.trim().slice(Math.max(0, at - 70), at + 30).replace(/\s+/g, ' ')}…` : ''
        return `${key}: was sent as text that is not valid JSON (${read.error.slice(0, 160)}).${near} Send the ${issue.expected === 'Array' ? 'list' : 'object'} itself, not as a string; a quote mark inside a text needs a backslash (\\").`
      }
    }
    return missing ? `${key}: missing, wants ${wants(issue)}.` : `${key}: got ${show(issue.input)}, wants ${wants(issue)}.`
  })
  const example = /Example:\s*([\s\S]+)$/i.exec(description)?.[1].trim()
  const tail = example ? ` Example: ${example.length > 300 ? `${example.slice(0, 299)}…` : example}` : ''
  return `Invalid input for ${name}. ${lines.join(' ')}${tail}`
}
