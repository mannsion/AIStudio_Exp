import { readFileSync } from 'node:fs'
import { test } from 'bun:test'
import { migrateRuntimeSettings } from '../../src/server/settings-engine/migrations.ts'
import type { SettingsDocument } from '../../src/lib/settings-engine/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

function doc(id: string, version: number, value: SettingsDocument['value']): SettingsDocument {
  return { id, path: `${id}.json`, kind: 'json', version, source: '', value }
}

const shipped = JSON.parse(readFileSync(new URL('../../defaultSettings/app/catalog.json', import.meta.url), 'utf8')).value
type Engine = { id: string; guidance?: boolean; pipeline?: { analyzers: { id: string; conf?: number }[] } }
const vision = (value: { engines: Engine[] }) => value.engines.find((engine) => engine.id === 'yolo26-dwpose')!

test('app/catalog 105 ships face identity in the vision pipeline', () => {
  assert(vision(shipped).pipeline!.analyzers.some((analyzer) => analyzer.id === 'face-id'))
})

test('a saved catalog without face identity gains it and keeps every value it changed', () => {
  const saved = structuredClone(shipped) as { engines: Engine[] }
  const own = vision(saved)
  own.pipeline!.analyzers = own.pipeline!.analyzers.filter((analyzer) => analyzer.id !== 'face-id')
  own.pipeline!.analyzers[0]!.conf = 0.4 // the user's own detection threshold
  saved.engines.find((engine) => engine.id === 'krea2')!.guidance = false // and a change elsewhere in the engines
  const result = migrateRuntimeSettings([doc('app/catalog', 104, saved)], [doc('app/catalog', 105, shipped)])
  const change = result.changes.find((entry) => entry.id === 'app/catalog')
  assert(change, 'migrated')
  assert(change.resolvedConflictPaths?.includes('/engines'), 'the engines conflict is resolved')
  const value = change.value as { engines: Engine[] }
  const analyzers = vision(value).pipeline!.analyzers
  assert(analyzers.map((analyzer) => analyzer.id).join() === 'objects,people,wholebody,face-id', analyzers.map((a) => a.id).join())
  assert(analyzers[0]!.conf === 0.4, 'the saved threshold stays')
  assert(value.engines.find((engine) => engine.id === 'krea2')!.guidance === false, 'the other saved change stays')
  const again = migrateRuntimeSettings([doc('app/catalog', 105, value)], [doc('app/catalog', 105, shipped)])
  assert(!again.changes.some((entry) => entry.id === 'app/catalog' && entry.resolvedConflictPaths?.includes('/engines')), 'nothing more to add')
})
