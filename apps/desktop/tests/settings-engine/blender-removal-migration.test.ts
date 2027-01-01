import { readFileSync } from 'node:fs'
import { test } from 'bun:test'
import { migrateRuntimeSettings } from '../../src/server/settings-engine/migrations.ts'
import type { SettingsDocument } from '../../src/lib/settings-engine/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

function doc(id: string, version: number, value: SettingsDocument['value']): SettingsDocument {
  return { id, path: `${id}.json`, kind: 'json', version, source: '', value }
}

const read = (name: string) => JSON.parse(readFileSync(new URL(`../../defaultSettings/app/${name}.json`, import.meta.url), 'utf8'))
const services = read('services'), startup = read('startup'), catalog = read('catalog')
type Analyzer = { id: string; kind: string }
type Engine = { id: string; pipeline?: { analyzers: Analyzer[] } }
const vision = (value: { engines: Engine[] }) => value.engines.find((engine) => engine.id === 'yolo26-dwpose')!

test('the shipped settings name no Blender service and no body-part or hand-side analyzer', () => {
  assert(!Object.hasOwn(services.value.connections, 'blender') && !startup.value.requiredServices.includes('blender'))
  assert(!vision(catalog.value).pipeline!.analyzers.some((analyzer) => analyzer.kind === 'parts' || analyzer.kind === 'hands'))
})

test('saved settings lose the Blender connection, its required service and the removed vision analyzers; the rest stays', () => {
  const savedServices = structuredClone(services.value)
  savedServices.connections.blender = { mode: 'local', url: '', device: { kind: 'cpu' }, computeBackend: 'cpu', configuration: {} }
  const savedStartup = structuredClone(startup.value)
  savedStartup.requiredServices = [...savedStartup.requiredServices, 'blender']
  const savedCatalog = structuredClone(catalog.value) as { engines: Engine[] }
  vision(savedCatalog).pipeline!.analyzers.push({ id: 'parts', kind: 'parts' }, { id: 'hands', kind: 'hands' })
  const saved = [doc('app/services', services.version - 1, savedServices), doc('app/startup', startup.version - 1, savedStartup), doc('app/catalog', catalog.version - 1, savedCatalog as unknown as SettingsDocument['value'])]
  const incoming = [doc('app/services', services.version, services.value), doc('app/startup', startup.version, startup.value), doc('app/catalog', catalog.version, catalog.value)]
  const result = migrateRuntimeSettings(saved, incoming)
  const changed = (id: string) => result.changes.find((entry) => entry.id === id)
  const connections = (changed('app/services')!.value as typeof services.value).connections
  assert(!Object.hasOwn(connections, 'blender') && Object.hasOwn(connections, 'vision'), 'only the Blender connection leaves')
  assert(JSON.stringify((changed('app/startup')!.value as typeof startup.value).requiredServices) === JSON.stringify(startup.value.requiredServices), 'the other required services stay, in order')
  const analyzers = vision(changed('app/catalog')!.value as { engines: Engine[] }).pipeline!.analyzers
  assert(analyzers.map((analyzer) => analyzer.id).join() === vision(catalog.value).pipeline!.analyzers.map((analyzer) => analyzer.id).join(), analyzers.map((analyzer) => analyzer.id).join())
  // a second pass over the migrated documents changes nothing
  const next = saved.map((document) => ({ ...document, version: document.version + 1, value: (changed(document.id)?.value ?? document.value) as SettingsDocument['value'] }))
  const again = migrateRuntimeSettings(next, incoming)
  for (const id of ['app/services', 'app/startup']) assert(!again.changes.some((entry) => entry.id === id), `${id} is settled`)
  assert(!again.changes.some((entry) => entry.id === 'app/catalog' && JSON.stringify(entry.value) !== JSON.stringify(changed('app/catalog')!.value)), 'the catalog is settled')
})
