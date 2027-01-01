/**
 * The agent docs format: plain Markdown, so a doc reads and edits like any
 * note. `# Title` names it, text before the first `## ` heading describes it,
 * and each `## Section` holds one piece the app reads: text, a template, a
 * bullet list, comma-separated tags or `- key: value` fields. HTML comments are
 * editing notes and never reach an agent.
 *
 * Templates are text with `{{name}}` values, `{{#name}}…{{/name}}` (kept when
 * the value is set: true, a non-empty text or list, a non-zero number) and
 * `{{^name}}…{{/name}}` (kept when it is not). Values come from the app; a
 * name a section does not offer is an error, so a typo shows when saving.
 */
export type AgentDocSection = { name: string; key: string; text: string }

export type AgentDoc = { title: string; intro: string; sections: AgentDocSection[] }

export const sectionKey = (name: string) => name.trim().toLowerCase().replace(/\s+/g, ' ')

export function parseAgentDoc(text: string): AgentDoc {
  const lines = text.replace(/\r\n?/g, '\n').replace(/<!--[\s\S]*?-->/g, '').split('\n')
  let title = ''
  const intro: string[] = []
  const sections: AgentDocSection[] = []
  let current: { name: string; lines: string[] } | null = null
  let fence = false
  for (const line of lines) {
    if (/^\s*```/.test(line)) fence = !fence
    const heading = fence ? null : /^##\s+(.+?)\s*#*\s*$/.exec(line)
    if (heading) {
      if (current) sections.push({ name: current.name, key: sectionKey(current.name), text: current.lines.join('\n').trim() })
      current = { name: heading[1].trim(), lines: [] }
      continue
    }
    const top = !fence && !current && !title ? /^#\s+(.+?)\s*$/.exec(line) : null
    if (top) {
      title = top[1]
      continue
    }
    if (current) current.lines.push(line)
    else intro.push(line)
  }
  if (current) sections.push({ name: current.name, key: sectionKey(current.name), text: current.lines.join('\n').trim() })
  return { title, intro: intro.join('\n').trim(), sections }
}

export function findSection(doc: AgentDoc, name: string): AgentDocSection | null {
  const key = sectionKey(name)
  return doc.sections.find((section) => section.key === key) ?? null
}

/** Bullet items (`- ` or `* `); indented lines continue the item above. */
export function listItems(text: string): string[] {
  const items: string[] = []
  for (const line of text.split('\n')) {
    const bullet = /^[-*]\s+(.*)$/.exec(line)
    if (bullet) items.push(bullet[1].trim())
    else if (line.trim() && items.length && /^\s+/.test(line)) items[items.length - 1] += ` ${line.trim()}`
  }
  return items
}

/** Comma- or line-separated tags. */
export function tagItems(text: string): string[] {
  return text.split(/[,\n]/).map((tag) => tag.trim().replace(/^[-*]\s+/, '')).filter(Boolean)
}

/** `- key: value` bullets as an ordered list of pairs. */
export function fieldItems(text: string): [string, string][] {
  return listItems(text).flatMap((item) => {
    const colon = item.indexOf(':')
    return colon > 0 ? [[item.slice(0, colon).trim(), item.slice(colon + 1).trim()] as [string, string]] : []
  })
}

export type TemplateValue = string | number | boolean | null | undefined | readonly string[]

const TAG = /\{\{\s*([#^/]?)\s*([a-z][a-z0-9_]*)\s*\}\}/gi

/** Problems in a template: unbalanced sections and names not in `allowed` (when given). */
export function checkTemplate(template: string, allowed?: Iterable<string>): string[] {
  const names = allowed ? new Set(allowed) : null
  const problems: string[] = []
  const open: string[] = []
  for (const match of template.matchAll(TAG)) {
    const [, kind, name] = match
    if (names && !names.has(name)) problems.push(`{{${kind}${name}}} is not a value this section offers.`)
    if (kind === '#' || kind === '^') open.push(name)
    else if (kind === '/') {
      if (open.at(-1) !== name) problems.push(`{{/${name}}} closes ${open.length ? `{{#${open.at(-1)}}}` : 'nothing'}.`)
      else open.pop()
    }
  }
  for (const name of open) problems.push(`{{#${name}}} is never closed.`)
  for (const stray of template.match(/\{\{(?![^{}]*\}\})/g) ?? []) problems.push(`"${stray}" is not a complete {{value}}.`)
  return [...new Set(problems)]
}

const isSet = (value: TemplateValue) => Array.isArray(value) ? value.length > 0 : Boolean(value)
const asText = (value: TemplateValue) => Array.isArray(value) ? value.join(', ') : value === null || value === undefined || value === false ? '' : String(value)

/** Renders a template; throws on a name `values` does not have (an unbalanced template too). */
export function renderTemplate(template: string, values: Record<string, TemplateValue>): string {
  const problems = checkTemplate(template, Object.keys(values))
  if (problems.length) throw new Error(problems.join(' '))
  let output = template
  // innermost sections first, so nested sections resolve
  while (true) {
    const next = output.replace(/\{\{\s*([#^])\s*([a-z][a-z0-9_]*)\s*\}\}((?:(?!\{\{\s*[#^])[\s\S])*?)\{\{\s*\/\s*\2\s*\}\}/gi,
      (_, kind: string, name: string, body: string) => (kind === '#') === isSet(values[name]) ? body : '')
    if (next === output) break
    output = next
  }
  // tidy the template's own whitespace (removed sections leave blank lines), never the values put into it
  const inserted: string[] = []
  return output
    .replace(/\{\{\s*([a-z][a-z0-9_]*)\s*\}\}/gi, (_, name: string) => `\u0000${inserted.push(asText(values[name])) - 1}\u0000`)
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
    .replace(/\u0000(\d+)\u0000/g, (_, index: string) => inserted[Number(index)])
    .trim()
}

/**
 * A doc as its parts, lossless: `head` (title, description and anything before the first `## `), then each section's
 * heading, its leading editing notes (HTML comments, kept as written) and its body. joinAgentDoc puts them back.
 */
export type AgentDocParts = { head: string; sections: { name: string; notes: string; body: string }[] }

export function splitAgentDoc(text: string): AgentDocParts {
  const lines = text.replace(/\r\n?/g, '\n').split('\n')
  const head: string[] = []
  const sections: { name: string; lines: string[] }[] = []
  let fence = false
  for (const line of lines) {
    if (/^\s*```/.test(line)) fence = !fence
    const heading = fence ? null : /^##\s+(.+?)\s*#*\s*$/.exec(line)
    if (heading) { sections.push({ name: heading[1].trim(), lines: [] }); continue }
    if (sections.length) sections.at(-1)!.lines.push(line)
    else head.push(line)
  }
  return {
    head: head.join('\n').trim(),
    sections: sections.map(({ name, lines: body }) => {
      const text = body.join('\n').trim()
      const notes = /^(?:\s*<!--[\s\S]*?-->)+/.exec(text)?.[0] ?? ''
      return { name, notes: notes.trim(), body: text.slice(notes.length).trim() }
    }),
  }
}

export function joinAgentDoc(parts: AgentDocParts): string {
  const sections = parts.sections.map((section) => [`## ${section.name}`, section.notes, section.body].filter(Boolean).join('\n'))
  return `${[parts.head, ...sections].filter(Boolean).join('\n\n')}\n`
}

/** The text of a section's editing notes, without the comment markers. */
export const notesText = (notes: string) => notes.replace(/<!--|-->/g, '').replace(/\s+/g, ' ').trim()

/**
 * The doc text with one section's body replaced and its editing notes kept; a section the doc lacks is added at its end.
 * Used when a section change is promoted into a document (the body is the section's text, without notes).
 */
export function replaceAgentSection(text: string, name: string, body: string): string {
  const parts = splitAgentDoc(text)
  const key = sectionKey(name)
  const index = parts.sections.findIndex((section) => sectionKey(section.name) === key)
  if (index < 0) parts.sections.push({ name, notes: '', body })
  else parts.sections[index] = { ...parts.sections[index], body }
  return joinAgentDoc(parts)
}
