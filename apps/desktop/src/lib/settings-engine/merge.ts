import { parseAgentDoc } from '../agent-docs/format'
import { canonicalSettingsJson, decodeSettingsDocument, encodeSettingsDocument, isPlainRecord } from './documents'
import type { SettingsConflict, SettingsConflictValue, SettingsDocument, SettingsJson } from './types'

const absent = (): SettingsConflictValue => ({ exists: false })
const present = (value: unknown): SettingsConflictValue => ({ exists: true, value: value as SettingsJson })
const same = (left: SettingsConflictValue, right: SettingsConflictValue) => left.exists === right.exists && (!left.exists || canonicalSettingsJson(left.value) === canonicalSettingsJson(right.value))
const escapePointer = (key: string) => key.replaceAll('~', '~0').replaceAll('/', '~1')
const unescapePointer = (key: string) => key.replaceAll('~1', '/').replaceAll('~0', '~')

/** Missing sections inherit their parent; explicit sections, including Extends templates, remain intact. */
export function effectiveMarkdown(child: string, parent: string): string {
  const own = parseAgentDoc(child)
  const fallback = parseAgentDoc(parent)
  const keys = new Set(own.sections.map((section) => section.key))
  const missing = fallback.sections.filter((section) => !keys.has(section.key))
  if (!missing.length) return child
  return `${child.trimEnd()}\n\n${missing.map((section) => `## ${section.name}\n${section.text}`).join('\n\n')}\n`.trimStart()
}

/** JSON objects merge by key; arrays and scalar values remain indivisible choices. */
function mergeValue(baseline: SettingsConflictValue, current: SettingsConflictValue, incoming: SettingsConflictValue, path: string, conflicts: SettingsConflict[]): SettingsConflictValue {
  if (same(current, baseline)) return incoming
  if (same(incoming, baseline) || same(current, incoming)) return current
  if (current.exists && incoming.exists && isPlainRecord(current.value) && isPlainRecord(incoming.value) && (!baseline.exists || isPlainRecord(baseline.value))) {
    const before = baseline.exists ? baseline.value as Record<string, unknown> : {}
    const ours = current.value
    const theirs = incoming.value
    const result: Record<string, unknown> = Object.create(null)
    for (const key of [...new Set([...Object.keys(before), ...Object.keys(ours), ...Object.keys(theirs)])].sort()) {
      const get = (value: Record<string, unknown>) => Object.hasOwn(value, key) ? present(value[key]) : absent()
      const next = mergeValue(get(before), get(ours), get(theirs), `${path}/${escapePointer(key)}`, conflicts)
      if (next.exists) result[key] = next.value
    }
    return present(result)
  }
  conflicts.push({ path, kind: 'value', baseline: structuredClone(baseline), current: structuredClone(current), incoming: structuredClone(incoming) })
  return current
}

function markdownValue(source: string): Record<string, unknown> {
  const parsed = parseAgentDoc(source)
  const sections: Record<string, unknown> = Object.create(null)
  for (const section of parsed.sections) {
    if (Object.hasOwn(sections, section.key)) throw new Error('Markdown settings contain duplicate sections.')
    sections[section.key] = { name: section.name, text: section.text }
  }
  return { title: parsed.title, intro: parsed.intro, sections }
}

function markdownSource(value: Record<string, unknown>, order: string[]): string {
  const sections = value.sections as Record<string, { name: string; text: string }>
  const keys = [...new Set([...order, ...Object.keys(sections)])].filter((key) => Object.hasOwn(sections, key))
  return [value.title ? `# ${value.title}` : '', value.intro as string, ...keys.map((key) => `## ${sections[key].name}\n${sections[key].text}`)].filter(Boolean).join('\n\n') + '\n'
}

function valueOf(document: SettingsDocument): Record<string, unknown> {
  return document.kind === 'markdown' ? markdownValue(document.value as string) : document.value as Record<string, unknown>
}

function asDocument(template: SettingsDocument, value: Record<string, unknown>, orderSource: SettingsDocument): SettingsDocument {
  const next = template.kind === 'markdown'
    ? markdownSource(value, parseAgentDoc(orderSource.value as string).sections.map((section) => section.key))
    : value
  return decodeSettingsDocument(template.path, encodeSettingsDocument({ ...template, value: next }))
}

export function mergeSettingsDocuments(baseline: SettingsDocument, current: SettingsDocument, incoming: SettingsDocument): { document: SettingsDocument; conflicts: SettingsConflict[] } {
  if (baseline.id !== current.id || current.id !== incoming.id || baseline.kind !== current.kind || current.kind !== incoming.kind) throw new Error('Cannot merge different settings documents.')
  if (canonicalSettingsJson(current.value) === canonicalSettingsJson(baseline.value)) return { document: structuredClone(incoming), conflicts: [] }
  if (canonicalSettingsJson(incoming.value) === canonicalSettingsJson(baseline.value) || canonicalSettingsJson(current.value) === canonicalSettingsJson(incoming.value)) {
    return { document: decodeSettingsDocument(current.path, encodeSettingsDocument({ ...current, version: incoming.version })), conflicts: [] }
  }
  const conflicts: SettingsConflict[] = []
  const merged = mergeValue(present(valueOf(baseline)), present(valueOf(current)), present(valueOf(incoming)), '', conflicts)
  return { document: asDocument({ ...current, version: incoming.version }, merged.value as Record<string, unknown>, incoming), conflicts }
}

/** Applies only conflicting incoming values; unrelated user edits and additive changes remain. */
export function acceptIncomingSettingsConflicts(current: SettingsDocument, incoming: SettingsDocument, conflicts: SettingsConflict[]): SettingsDocument {
  if (conflicts.some((conflict) => conflict.kind === 'source-version')) return structuredClone(incoming)
  let value = structuredClone(valueOf(current))
  for (const conflict of conflicts) {
    if (!conflict.path) {
      if (!conflict.incoming.exists || !isPlainRecord(conflict.incoming.value)) throw new Error('A settings document cannot be removed by resolving a value conflict.')
      value = structuredClone(conflict.incoming.value)
      continue
    }
    const parts = conflict.path.slice(1).split('/').map(unescapePointer)
    let parent: Record<string, unknown> = value
    for (const part of parts.slice(0, -1)) {
      if (!Object.hasOwn(parent, part) || !isPlainRecord(parent[part])) Object.defineProperty(parent, part, { value: {}, writable: true, enumerable: true, configurable: true })
      parent = parent[part] as Record<string, unknown>
    }
    const key = parts.at(-1)!
    if (conflict.incoming.exists) Object.defineProperty(parent, key, { value: structuredClone(conflict.incoming.value), writable: true, enumerable: true, configurable: true })
    else delete parent[key]
  }
  return asDocument(current, value, incoming)
}
