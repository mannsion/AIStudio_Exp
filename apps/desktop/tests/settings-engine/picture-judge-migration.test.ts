import { test } from 'bun:test'
import { migrateRuntimeSettings } from '../../src/server/settings-engine/migrations.ts'
import type { SettingsDocument } from '../../src/lib/settings-engine/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

function doc(id: string, version: number, value: SettingsDocument['value']): SettingsDocument {
  return { id, path: `${id}.json`, kind: 'json', version, source: '', value }
}

const saved = (images?: string) => ({
  agents: { 'image-scratchpad': { provider: 'openai', model: 'gpt-vision', toolsets: {} } },
  proxyAgents: {},
  providers: { openai: { enabled: true, baseUrl: '', parallel: true, maxParallel: 4, auth: 'api-key', ...(images ? { images } : {}) } },
  tabs: { preview: false, limit: 20 },
})
const judgeOf = (current: SettingsDocument) => (migrateRuntimeSettings([current], [doc('app/settings', 15, {})]).changes.find((change) => change.id === 'app/settings')?.value as { judge?: unknown } | undefined)?.judge

test('app/settings 15 starts the picture judge on the image agent\'s model, or leaves it off', () => {
  assert(JSON.stringify(judgeOf(doc('app/settings', 14, saved()))) === JSON.stringify({ provider: 'openai', model: 'gpt-vision' }), 'copies the image agent\'s model')
  assert(judgeOf(doc('app/settings', 14, saved('no'))) === null, 'a provider set to take no pictures leaves the judge off')
  const bare = saved()
  bare.agents['image-scratchpad'] = { provider: '', model: '', toolsets: {} }
  assert(judgeOf(doc('app/settings', 14, bare)) === null, 'no image agent model leaves the judge off')
  const already = doc('app/settings', 15, { ...saved(), judge: null })
  assert(!migrateRuntimeSettings([already], [doc('app/settings', 15, {})]).changes.some((change) => change.id === 'app/settings'), 'a document that has a judge is left alone')
})

test('app/policies 46 adds the import and judge blocks to a saved policies document', () => {
  const shipped = { import: { concurrency: 2, maxEdge: 8192, maxBytes: 64000000, judgeTimeoutMs: 180000 }, judge: { reasoning: 'low', thinkingTokens: 2048 } }
  const result = migrateRuntimeSettings([doc('app/policies', 45, { vision: {} })], [doc('app/policies', 46, shipped)])
  const change = result.changes.find((item) => item.id === 'app/policies')
  assert(change, 'an older saved document is migrated')
  const value = change.value as Record<string, unknown>
  assert(JSON.stringify(value.import) === JSON.stringify(shipped.import) && JSON.stringify(value.judge) === JSON.stringify(shipped.judge) && 'vision' in value)
  assert(!migrateRuntimeSettings([doc('app/policies', 46, { vision: {}, ...shipped })], [doc('app/policies', 46, shipped)]).changes.some((item) => item.id === 'app/policies'), 'nothing to add once present')
})
