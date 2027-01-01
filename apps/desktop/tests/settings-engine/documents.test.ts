import { test } from 'bun:test'
import { canonicalSettingsJson, decodeSettingsDocument, encodeSettingsDocument } from '../../src/lib/settings-engine/documents.ts'
import { acceptIncomingSettingsConflicts, mergeSettingsDocuments } from '../../src/lib/settings-engine/merge.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function rejects(operation: () => unknown) {
  try { operation() } catch { return }
  throw new Error('Expected rejection')
}

const json = (value: Record<string, unknown>, version = 1) => decodeSettingsDocument('workspace/settings.json', encodeSettingsDocument({ id: 'workspace/settings', kind: 'json', version, value }))
const markdown = (value: string, version = 1) => decodeSettingsDocument('agents/session.md', encodeSettingsDocument({ id: 'agents/session', kind: 'markdown', version, value }))

test('settings engine documents enforce matching canonical paths and strict version metadata', () => {
  const valid = encodeSettingsDocument({ id: 'workspace/settings', kind: 'json', version: 1, value: { enabled: false } })
  for (const path of ['/workspace/settings.json', 'workspace\\settings.json', 'workspace/../settings.json', 'workspace/settings.md', 'private/settings.json']) rejects(() => decodeSettingsDocument(path, valid))
  for (const version of [0, -1, 0.5, '1', null, Number.MAX_SAFE_INTEGER + 1]) {
    rejects(() => decodeSettingsDocument('workspace/settings.json', JSON.stringify({ $schema: 'aistudio.settings/v1', id: 'workspace/settings', version, value: {} })))
    rejects(() => decodeSettingsDocument('agents/session.md', `<!-- aistudio-settings: ${JSON.stringify({ format: 1, id: 'agents/session', version })} -->\n# Session`))
  }
  for (const header of [
    { format: 2, id: 'agents/session', version: 1 },
    { format: '1', id: 'agents/session', version: 1 },
    { format: 1, id: 'agents/other', version: 1 },
    { format: 1, id: 'agents/session', version: 1, extra: true },
  ]) rejects(() => decodeSettingsDocument('agents/session.md', `<!-- aistudio-settings: ${JSON.stringify(header)} -->\n# Session`))
  rejects(() => decodeSettingsDocument('agents/session.md', '\n<!-- aistudio-settings: {"format":1,"id":"agents/session","version":1} -->\n# Session'))
  rejects(() => decodeSettingsDocument('workspace/settings.json', '{"$schema":"aistudio.settings/v2","id":"workspace/settings","version":1,"value":{}}'))
  rejects(() => decodeSettingsDocument('workspace/settings.json', '{"$schema":"aistudio.settings/v1","id":"workspace/settings","version":1,"value":[],"extra":true}'))
})

test('settings engine documents serialize deterministically and reject non-JSON data', () => {
  const first = json({ z: [1, null], a: { second: false, first: 'café 中文' } })
  const second = json({ a: { first: 'café 中文', second: false }, z: [1, null] })
  assert(first.source === second.source)
  assert(decodeSettingsDocument(first.path, first.source).source === first.source)
  for (const value of [NaN, Infinity, undefined, () => {}, new Date(), 1n]) rejects(() => json({ value }))
  const source = markdown('# Session\r\n\r\n<!-- editor note -->\r\n## Instructions\r\nKeep {{template}}.\r\n')
  assert((source.value as string).includes('<!-- editor note -->') && (source.value as string).includes('{{template}}'))
  assert(!source.source.includes('\r') && decodeSettingsDocument(source.path, source.source).source === source.source)
})

test('settings engine merge treats arrays atomically and merges disjoint newly added JSON keys', () => {
  const baseline = json({ list: [1] })
  const current = json({ list: [1, 2], added: { own: true } })
  const incoming = json({ list: [1, 3], added: { incoming: true } }, 2)
  const merged = mergeSettingsDocuments(baseline, current, incoming)
  assert(merged.conflicts.length === 1 && merged.conflicts[0].path === '/list')
  assert(canonicalSettingsJson(merged.document.value) === canonicalSettingsJson({ list: [1, 2], added: { own: true, incoming: true } }))
  const accepted = acceptIncomingSettingsConflicts(merged.document, incoming, merged.conflicts)
  assert(canonicalSettingsJson(accepted.value) === canonicalSettingsJson({ list: [1, 3], added: { own: true, incoming: true } }))
})

test('settings engine Markdown conflicts stay at section values and preserve unrelated custom sections', () => {
  const baseline = markdown('# Session\n\n## Instructions\nBase.\n\n## Compaction\nKeep facts.')
  const current = markdown('# Session\n\n## Instructions\nMine.\n\n## Compaction\nKeep my important facts.')
  const incoming = markdown('# Session\n\n## Instructions\nNew base.\n\n## Compaction\nKeep facts.\n\n## Added\nNew rule.', 2)
  const merged = mergeSettingsDocuments(baseline, current, incoming)
  assert(merged.conflicts.length === 1 && merged.conflicts[0].path === '/sections/instructions/text')
  const accepted = acceptIncomingSettingsConflicts(merged.document, incoming, merged.conflicts)
  assert((accepted.value as string).includes('New base.') && (accepted.value as string).includes('Keep my important facts.') && (accepted.value as string).includes('New rule.'))
})
