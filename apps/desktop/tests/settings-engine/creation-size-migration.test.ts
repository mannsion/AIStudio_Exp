import { test } from 'bun:test'
import { migrateRuntimeSettings } from '../../src/server/settings-engine/migrations.ts'
import type { SettingsDocument } from '../../src/lib/settings-engine/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

function doc(id: string, version: number, value: SettingsDocument['value']): SettingsDocument {
  return { id, path: `${id}.json`, kind: 'json', version, source: '', value }
}

test('workspace/creation v3 migration drops the retired width/height from a global-customized document', () => {
  const customized = doc('workspace/creation', 2, { imageSession: { settings: { width: 1024, height: 1024, steps: 40, seed: null } } })
  const incoming = doc('workspace/creation', 3, {})
  const result = migrateRuntimeSettings([customized], [incoming])
  const change = result.changes.find((item) => item.id === 'workspace/creation')
  assert(change, 'a customized document at the old version is migrated')
  const value = change!.value as { imageSession: { settings: Record<string, unknown> } }
  assert(!Object.hasOwn(value.imageSession.settings, 'width') && !Object.hasOwn(value.imageSession.settings, 'height'), 'imageSession width/height dropped')
  assert(change!.resolvedConflictPaths?.includes('/imageSession/settings/width'))

  // Nothing to migrate once already clean: no-op, not a spurious change.
  const clean = doc('workspace/creation', 3, { imageSession: { settings: { steps: 40, seed: null } } })
  const noop = migrateRuntimeSettings([clean], [incoming])
  assert(!noop.changes.some((item) => item.id === 'workspace/creation'), 'an already-migrated document is left alone')
})

test('Hero Designer leaves every saved document: its switch, agent, toolsets, prompt sections, policies, defaults and docs', () => {
  const saved = [
    doc('app/plugins', 7, { entries: { 'hero-designer': { enabled: true }, 'image-edit': { enabled: true } } }),
    doc('app/settings', 17, { agents: { 'hero-designer': { provider: 'openai', model: 'm', toolsets: {} }, 'image-edit': { provider: '', model: '', toolsets: {} } } }),
    doc('workspace/settings', 4, { agents: { 'hero-designer': { imageInference: {} }, 'image-scratchpad': { imageInference: {} } } }),
    doc('workspace/creation', 3, { hero: { settings: { aspect: '2:3', steps: 40, seed: null } }, imageSession: { settings: { steps: 40, seed: null } } }),
    doc('app/policies', 50, { validation: { nameChars: 120, heroNameChars: 160 }, history: { heroSteps: 500, messages: 1000 }, storage: { heroBytes: 1, heroImageBytes: 1, sessionBytes: 1 }, ui: { heroAutosaveMs: 600, heroHistoryItems: 24 } }),
    doc('app/catalog', 51, { heroPrompt: { sections: [] }, agentProfiles: [{ id: 'hero-designer' }, { id: 'image-edit' }], toolsets: [{ id: 'hero-design', tools: {} }, { id: 'scratch-library', tools: {} }, { id: 'image-session', tools: {} }] }),
    { ...doc('agents/profiles/hero-designer', 4, ''), kind: 'markdown' as const },
    { ...doc('agents/toolsets/scratch-library', 2, ''), kind: 'markdown' as const },
  ]
  const shipped = [doc('app/plugins', 8, {}), doc('app/settings', 18, {}), doc('workspace/settings', 5, {}), doc('workspace/creation', 4, {}), doc('app/policies', 51, {}), doc('app/catalog', 52, { agentProfiles: [{ id: 'image-edit' }], toolsets: [{ id: 'image-session', tools: {} }] })]
  const result = migrateRuntimeSettings(saved, shipped)
  const value = (id: string) => result.changes.find((item) => item.id === id)?.value as Record<string, any>
  assert(!Object.hasOwn(value('app/plugins').entries, 'hero-designer') && value('app/plugins').entries['image-edit'].enabled)
  assert(!Object.hasOwn(value('app/settings').agents, 'hero-designer') && Object.hasOwn(value('app/settings').agents, 'image-edit'))
  assert(!Object.hasOwn(value('workspace/settings').agents, 'hero-designer') && Object.hasOwn(value('workspace/settings').agents, 'image-scratchpad'))
  assert(!Object.hasOwn(value('workspace/creation'), 'hero') && Object.hasOwn(value('workspace/creation'), 'imageSession'))
  const policies = value('app/policies')
  assert(JSON.stringify(policies) === JSON.stringify({ validation: { nameChars: 120 }, history: { messages: 1000 }, storage: { sessionBytes: 1 }, ui: {} }), JSON.stringify(policies))
  const catalog = value('app/catalog')
  assert(!Object.hasOwn(catalog, 'heroPrompt') && catalog.agentProfiles.map((item: { id: string }) => item.id).join() === 'image-edit' && catalog.toolsets.map((item: { id: string }) => item.id).join() === 'image-session', JSON.stringify(catalog))
  assert(result.retire.includes('agents/profiles/hero-designer') && result.retire.includes('agents/toolsets/scratch-library'), result.retire.join())
  const again = migrateRuntimeSettings(shipped, shipped)
  assert(!again.retire.length && !again.changes.some((item) => item.resolvedConflictPaths?.some((path) => /hero|\/agentProfiles|\/toolsets/.test(path))), 'documents without Hero Designer are left alone')
})

test('saved engines take their full name and abbreviation from the shipped engine of their id (app/catalog 52)', () => {
  const saved = doc('app/catalog', 51, { engines: [{ id: 'qwen-image', label: 'Qwen-Image', roles: [] }, { id: 'mine', label: 'My engine', roles: [] }], toolsets: [] })
  const shipped = doc('app/catalog', 52, { engines: [{ id: 'qwen-image', label: 'Qwen-Image 2.1', short: 'Qwen 2.1', roles: [] }], toolsets: [] })
  const engines = (migrateRuntimeSettings([saved], [shipped]).changes.find((item) => item.id === 'app/catalog')!.value as { engines: { id: string; label: string; short: string }[] }).engines
  assert(JSON.stringify(engines.map(({ id, label, short }) => [id, label, short])) === JSON.stringify([['qwen-image', 'Qwen-Image 2.1', 'Qwen 2.1'], ['mine', 'My engine', 'My engine']]), JSON.stringify(engines))
})
