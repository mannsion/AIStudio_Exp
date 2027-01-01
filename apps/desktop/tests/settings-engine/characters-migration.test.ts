import { readFileSync } from 'node:fs'
import { test } from 'bun:test'
import { deepStrictEqual, equal, ok } from 'node:assert/strict'
import { migrateRuntimeSettings } from '../../src/server/settings-engine/migrations.ts'
import { parsePolicies } from '../../src/lib/policies/schema.ts'
import type { SettingsDocument } from '../../src/lib/settings-engine/types.ts'

/**
 * Characters replaces 3D People and 3D Humans (app/plugins 15, app/settings 36, app/catalog 151, app/policies 62), and the old
 * `characters` id's history (app/policies 61, app/catalog 107) and 3D Humans' return (app/plugins 13) touch only documents stored
 * before them, never the new plugin's settings.
 */

function doc(id: string, version: number, value: SettingsDocument['value']): SettingsDocument {
  return { id, path: `${id}.json`, kind: 'json', version, source: '', value } as SettingsDocument
}
const read = (name: string) => JSON.parse(readFileSync(new URL(`../../defaultSettings/app/${name}.json`, import.meta.url), 'utf8'))
const policies = read('policies'), catalog = read('catalog'), settings = read('settings'), plugins = read('plugins')
type Named = { id: string; [key: string]: unknown }
const changeOf = (result: ReturnType<typeof migrateRuntimeSettings>, id: string) => result.changes.find((entry) => entry.id === id)?.value as Record<string, unknown> | undefined
const RETIRED = ['people', 'people-motion', 'modeling', 'modeling-pose', 'modeling-human']

test('the shipped settings have Characters and none of 3D People or 3D Humans', () => {
  ok(parsePolicies(policies.value).characters.waitMs > 0)
  deepStrictEqual(Object.keys(plugins.value.entries).filter((id) => ['people', 'modeling', 'characters'].includes(id)), ['characters'])
  ok(!RETIRED.some((id) => Object.hasOwn(settings.value.agents, id)) && Object.hasOwn(settings.value.agents, 'characters'))
  for (const key of ['agentProfiles', 'toolsets']) {
    const ids = (catalog.value[key] as Named[]).map((item) => item.id)
    ok(ids.includes('characters') && !RETIRED.some((id) => ids.includes(id)), key)
  }
})

test('app/policies 61 drops the old characters section only from a document stored before 61; 62 brings the new one', () => {
  const old = { ...structuredClone(policies.value), characters: { gates: {}, repair: {} } }
  const upgraded = changeOf(migrateRuntimeSettings([doc('app/policies', 62, old)], [doc('app/policies', 62, policies.value)], [doc('app/policies', 60, old)]), 'app/policies')
  deepStrictEqual(upgraded?.characters, policies.value.characters)
  // stored at 61 with the new section (the user's own wait): the gate leaves it alone
  const own = { ...structuredClone(policies.value), characters: { waitMs: 30000 } }
  const kept = migrateRuntimeSettings([doc('app/policies', 62, own)], [doc('app/policies', 62, policies.value)], [doc('app/policies', 61, own)])
  equal(changeOf(kept, 'app/policies'), undefined)
  // a document stored before 62 without the section gets the shipped one
  const { characters: _new, ...without } = structuredClone(policies.value)
  const added = changeOf(migrateRuntimeSettings([doc('app/policies', 62, without)], [doc('app/policies', 62, policies.value)], [doc('app/policies', 61, without)]), 'app/policies')
  deepStrictEqual(added?.characters, policies.value.characters)
})

test('app/catalog 107 renames the old characters toolset only in a catalog stored before 107; 151 swaps in Characters', () => {
  const shipped = structuredClone(catalog.value)
  const toolset = (value: { toolsets: Named[] }) => value.toolsets.find((item) => item.id === 'characters')
  // a catalog saved before 107 with the old Character Studio toolset and 3D People: both leave, Characters' own arrives
  const old = structuredClone(shipped)
  old.toolsets = [...old.toolsets.filter((item: Named) => item.id !== 'characters'), { id: 'characters', label: 'Characters', description: 'old', subjects: ['character'], tools: { character: true } }, { id: 'people', label: 'People', description: '', subjects: ['person'], tools: {} }]
  old.agentProfiles = [...old.agentProfiles.filter((item: Named) => item.id !== 'characters'), { id: 'people', name: 'Bit', subject: 'person', required: ['people'], optional: [] }]
  const upgraded = changeOf(migrateRuntimeSettings([doc('app/catalog', 151, old)], [doc('app/catalog', 151, shipped)], [doc('app/catalog', 106, old)]), 'app/catalog') as { toolsets: Named[]; agentProfiles: Named[] }
  deepStrictEqual(toolset(upgraded), toolset(shipped))
  ok(!upgraded.toolsets.some((item) => RETIRED.includes(item.id)) && !upgraded.agentProfiles.some((item) => RETIRED.includes(item.id)))
  ok(upgraded.agentProfiles.some((item) => item.id === 'characters'))
  // stored at 150 or later: the new toolset, with the user's own switch, is never renamed or replaced
  const own = structuredClone(shipped)
  toolset(own)!.tools = { ...toolset(own)!.tools as object, look: false }
  const kept = migrateRuntimeSettings([doc('app/catalog', 151, own)], [doc('app/catalog', 151, shipped)], [doc('app/catalog', 151, own)])
  equal(changeOf(kept, 'app/catalog'), undefined)
})

test('app/plugins 13 no longer puts 3D Humans back; 15 takes both old plugins out and keeps Characters', () => {
  const saved = { entries: { ...structuredClone(plugins.value.entries), people: { enabled: true } } }
  const upgraded = changeOf(migrateRuntimeSettings([doc('app/plugins', 15, saved)], [doc('app/plugins', 15, plugins.value)], [doc('app/plugins', 14, saved)]), 'app/plugins') as { entries: Record<string, unknown> }
  deepStrictEqual(Object.keys(upgraded.entries).sort(), Object.keys(plugins.value.entries).sort())
  // a saved document that already lacks both is left as it is
  equal(changeOf(migrateRuntimeSettings([doc('app/plugins', 15, plugins.value)], [doc('app/plugins', 15, plugins.value)], [doc('app/plugins', 15, plugins.value)]), 'app/plugins'), undefined)
})

test('app/settings 36: the old agents leave, Bit in Characters starts on the People agent\'s model, else the 3D Humans one', () => {
  const agent = (provider: string, model: string) => ({ provider, model, toolsets: { research: false } })
  const { characters: _c, ...rest } = structuredClone(settings.value.agents)
  const saved = { ...structuredClone(settings.value), agents: { ...rest, people: agent('llm-gate', 'people-model'), 'people-motion': agent('', ''), modeling: agent('local', 'modeling-model') } }
  const upgraded = changeOf(migrateRuntimeSettings([doc('app/settings', 36, saved)], [doc('app/settings', 36, settings.value)], [doc('app/settings', 35, saved)]), 'app/settings') as { agents: Record<string, { provider: string; model: string }> }
  ok(!RETIRED.some((id) => Object.hasOwn(upgraded.agents, id)))
  deepStrictEqual(upgraded.agents.characters, agent('llm-gate', 'people-model'))
  const noPeople = { ...saved, agents: { ...rest, modeling: agent('local', 'modeling-model') } }
  const fromModeling = changeOf(migrateRuntimeSettings([doc('app/settings', 36, noPeople)], [doc('app/settings', 36, settings.value)], [doc('app/settings', 35, noPeople)]), 'app/settings') as { agents: Record<string, { provider: string }> }
  equal(fromModeling.agents.characters.provider, 'local')
})

test('the old agents\' documents retire', () => {
  const docs = RETIRED.flatMap((id) => [`agents/profiles/${id}`, `agents/toolsets/${id}`])
  const current = docs.map((id) => ({ ...doc(id, 1, ''), kind: 'markdown', path: `${id}.md` }) as unknown as SettingsDocument)
  const result = migrateRuntimeSettings(current, [doc('app/plugins', 15, plugins.value)], current)
  deepStrictEqual([...result.retire].sort(), [...docs].sort())
})

test('the shipped settings have one Bit for Characters: the library is his subject, and there is no agent for the page', () => {
  const profiles = catalog.value.agentProfiles as Named[], toolsets = catalog.value.toolsets as Named[]
  const profile = profiles.find((item) => item.id === 'characters'), toolset = toolsets.find((item) => item.id === 'characters')
  deepStrictEqual([profile?.subject, profile?.required], ['characters-library', ['characters']])
  deepStrictEqual(toolset?.subjects, ['characters-library'])
  ok(Object.hasOwn(toolset?.tools as object, 'make_character'))
  ok(!profiles.some((item) => item.id === 'characters-home') && !toolsets.some((item) => item.id === 'characters-home'))
  ok(!Object.hasOwn(settings.value.agents, 'characters-home') && Object.hasOwn(settings.value.agents, 'characters'))
})

/** A store as the version before saved it: Bit in a studio on the subject `character`, and the Characters page's own agent, profile and toolset. */
function twoBits() {
  const saved = structuredClone(catalog.value)
  const home = { id: 'characters-home', name: 'Bit', subject: 'characters-library', required: ['characters-home'], optional: [{ id: 'research', on: false }] }
  saved.agentProfiles = [...saved.agentProfiles.filter((item: Named) => item.id !== 'characters'), { id: 'characters', name: 'Bit', subject: 'character', required: ['characters'], optional: [{ id: 'research', on: false }] }, home]
  saved.toolsets = [
    ...saved.toolsets.filter((item: Named) => item.id !== 'characters'),
    { id: 'characters', label: 'Characters', description: 'old', subjects: ['character'], tools: { read_character: true, set_brief: true, look: false } },
    { id: 'characters-home', label: 'Characters page', description: 'old', subjects: ['characters-library'], tools: { make_character: true } },
  ]
  return saved
}

test('app/catalog 153: the page\'s profile and toolset leave a saved catalog and Bit takes the library as his subject, with every tool', () => {
  const saved = twoBits()
  const upgraded = changeOf(migrateRuntimeSettings([doc('app/catalog', 153, saved)], [doc('app/catalog', 153, catalog.value)], [doc('app/catalog', 152, saved)]), 'app/catalog') as { toolsets: Named[]; agentProfiles: Named[] }
  ok(!upgraded.agentProfiles.some((item) => item.id === 'characters-home') && !upgraded.toolsets.some((item) => item.id === 'characters-home'))
  deepStrictEqual(upgraded.agentProfiles.find((item) => item.id === 'characters'), (catalog.value.agentProfiles as Named[]).find((item) => item.id === 'characters'))
  deepStrictEqual(upgraded.toolsets.find((item) => item.id === 'characters'), (catalog.value.toolsets as Named[]).find((item) => item.id === 'characters'))
  // the rest of the catalog is left as it was
  deepStrictEqual(upgraded.agentProfiles.filter((item) => !['characters', 'characters-home'].includes(item.id)).length, (catalog.value.agentProfiles as Named[]).filter((item) => item.id !== 'characters').length)
  // a catalog that already is the new one is left as it is, with the user's own tool switches
  const own = structuredClone(catalog.value)
  ;(own.toolsets.find((item: Named) => item.id === 'characters').tools as Record<string, boolean>).look = false
  equal(changeOf(migrateRuntimeSettings([doc('app/catalog', 153, own)], [doc('app/catalog', 153, catalog.value)], [doc('app/catalog', 153, own)]), 'app/catalog'), undefined)
})

test('app/settings 38: the page\'s agent leaves a saved store, its model goes to Bit when he had none, his own is kept', () => {
  const agent = (provider: string, model: string) => ({ provider, model, toolsets: { research: false } })
  const store = (bit: ReturnType<typeof agent>, home: ReturnType<typeof agent> | null) => ({ ...structuredClone(settings.value), agents: { ...structuredClone(settings.value.agents), characters: bit, ...home ? { 'characters-home': home } : {} } })
  const run = (saved: unknown) => changeOf(migrateRuntimeSettings([doc('app/settings', 38, saved as never)], [doc('app/settings', 38, settings.value)], [doc('app/settings', 37, saved as never)]), 'app/settings') as { agents: Record<string, ReturnType<typeof agent>> } | undefined
  const both = run(store(agent('llm-gate', 'studio-model'), agent('local', 'page-model')))!
  ok(!Object.hasOwn(both.agents, 'characters-home'))
  deepStrictEqual(both.agents.characters, agent('llm-gate', 'studio-model'))
  const onlyHome = run(store(agent('', ''), agent('local', 'page-model')))!
  ok(!Object.hasOwn(onlyHome.agents, 'characters-home'))
  deepStrictEqual(onlyHome.agents.characters, agent('local', 'page-model'))
  const neither = run(store(agent('', ''), agent('', '')))!
  deepStrictEqual(neither.agents.characters, agent('', ''))
  // a store without the page's agent is left alone
  equal(run(store(agent('llm-gate', 'studio-model'), null)), undefined)
})

test('the page agent\'s documents retire, and the one Bit\'s stay', () => {
  const ids = ['agents/profiles/characters-home', 'agents/toolsets/characters-home', 'agents/profiles/characters', 'agents/toolsets/characters']
  const current = ids.map((id) => ({ ...doc(id, 1, ''), kind: 'markdown', path: `${id}.md` }) as unknown as SettingsDocument)
  const incoming = [doc('app/plugins', 15, plugins.value), ...current.filter((item) => !item.id.endsWith('-home') && !item.id.includes('characters-home'))]
  const result = migrateRuntimeSettings(current, incoming, current)
  deepStrictEqual([...result.retire].sort(), ['agents/profiles/characters-home', 'agents/toolsets/characters-home'])
})
