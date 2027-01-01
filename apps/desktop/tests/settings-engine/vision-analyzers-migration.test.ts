import { readFileSync } from 'node:fs'
import { test } from 'bun:test'
import { migrateRuntimeSettings } from '../../src/server/settings-engine/migrations.ts'
import type { SettingsDocument } from '../../src/lib/settings-engine/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

function doc(id: string, version: number, value: SettingsDocument['value']): SettingsDocument {
  return { id, path: `${id}.json`, kind: 'json', version, source: '', value }
}

const catalog = JSON.parse(readFileSync(new URL('../../defaultSettings/app/catalog.json', import.meta.url), 'utf8'))
const shipped = catalog.value
type Analyzer = { id: string; kind: string; conf?: number }
type Engine = { id: string; guidance?: boolean; helpers?: unknown; pipeline?: { analyzers: Analyzer[] } }
const vision = (value: { engines: Engine[] }) => value.engines.find((engine) => engine.id === 'yolo26-dwpose')!
const ids = (value: { engines: Engine[] }) => vision(value).pipeline!.analyzers.map((analyzer) => analyzer.id).join()

test('the shipped vision pipeline finds objects, people and whole-body points, and no engine declares helpers', () => {
  assert(ids(shipped) === 'objects,people,wholebody', ids(shipped))
  assert(!(shipped.engines as Engine[]).some((engine) => Object.hasOwn(engine, 'helpers')))
})

test('a saved pipeline missing a shipped analyzer gains it and keeps every value it changed', () => {
  const saved = structuredClone(shipped) as { engines: Engine[] }
  const own = vision(saved)
  own.pipeline!.analyzers = own.pipeline!.analyzers.filter((analyzer) => analyzer.id !== 'wholebody')
  own.pipeline!.analyzers[0]!.conf = 0.4 // the user's own detection threshold
  saved.engines.find((engine) => engine.id === 'krea2')!.guidance = false // and a change elsewhere in the engines
  const result = migrateRuntimeSettings([doc('app/catalog', 104, saved)], [doc('app/catalog', 105, shipped)])
  const change = result.changes.find((entry) => entry.id === 'app/catalog')
  assert(change, 'migrated')
  assert(change.resolvedConflictPaths?.includes('/engines'), 'the engines conflict is resolved')
  const value = change.value as { engines: Engine[] }
  assert(ids(value) === 'objects,people,wholebody', ids(value))
  assert(vision(value).pipeline!.analyzers[0]!.conf === 0.4, 'the saved threshold stays')
  assert(value.engines.find((engine) => engine.id === 'krea2')!.guidance === false, 'the other saved change stays')
  const again = migrateRuntimeSettings([doc('app/catalog', 105, value)], [doc('app/catalog', 105, shipped)])
  assert(!again.changes.some((entry) => entry.id === 'app/catalog' && entry.resolvedConflictPaths?.includes('/engines')), 'nothing more to add')
})

test('a saved catalog loses the removed analyzers and the engine helpers and keeps its own values', () => {
  const saved = structuredClone(shipped) as { engines: Engine[] }
  const own = vision(saved)
  own.pipeline!.analyzers[0]!.conf = 0.4
  own.pipeline!.analyzers.push({ id: 'rtmw', kind: 'rtmw' }, { id: 'face-id', kind: 'face-id' }, { id: 'dino', kind: 'dino' }, { id: 'superanimal', kind: 'superanimal' })
  saved.engines.find((engine) => engine.id === 'qwen-image')!.helpers = [{ id: 'any-angle' }]
  const result = migrateRuntimeSettings([doc('app/catalog', catalog.version - 1, saved)], [doc('app/catalog', catalog.version, shipped)])
  const change = result.changes.find((entry) => entry.id === 'app/catalog')
  assert(change?.resolvedConflictPaths?.includes('/engines'), 'migrated')
  const value = change.value as { engines: Engine[] }
  assert(ids(value) === 'objects,people,wholebody', ids(value))
  assert(vision(value).pipeline!.analyzers[0]!.conf === 0.4, 'the saved threshold stays')
  assert(!value.engines.some((engine) => Object.hasOwn(engine, 'helpers')), 'no helpers stay')
  const again = migrateRuntimeSettings([doc('app/catalog', catalog.version, value)], [doc('app/catalog', catalog.version, shipped)])
  assert(!again.changes.some((entry) => entry.id === 'app/catalog'), 'a second pass changes nothing')
})
