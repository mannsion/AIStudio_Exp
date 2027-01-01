import { test } from 'bun:test'
import { assert, assertEquals, assertStrictEquals } from '../support/assert.ts'
import type { ScriptsItem, ScriptsSession } from '../../src/plugins/video/scripts/contracts/types.ts'
import { defaultState, newEntity, newScene, newSession, newShot } from '../../src/plugins/video/scripts/domain/defaults.ts'
import { deriveScript, drawingKeyOf, drawingStale } from '../../src/plugins/video/scripts/domain/derive.ts'
import { DeriveCache, indexItems, staleDrawings } from '../../src/plugins/video/scripts/client/state/derive-cache.ts'
import { rememberedShape } from '../../src/plugins/video/scripts/client/state/remembered.ts'

let counter = 0
const id = () => `id-${++counter}`

const item = (over: Partial<ScriptsItem> & Pick<ScriptsItem, 'id' | 'kind'>): ScriptsItem => ({
  state: 'ready', label: over.id, rev: 1, error: null, media: null,
  for: { entity: null, appearance: null, drawing: null, view: null, shot: null, role: null },
  recipe: null, inputs: [], key: null, createdAt: 1, updatedAt: 1, ...over,
})

const forShot = (shot: string): ScriptsItem['for'] => ({ entity: null, appearance: null, drawing: null, view: null, shot, role: null })

/** June in a diner, two scenes: sh1 and sh2 in the first (sh2 continues sh1), sh3 alone in the second; every June view drawn. */
function world() {
  const session: ScriptsSession = newSession({ id: 's', name: 'Test', now: 1, preset: 'draft', imageEngine: 'qwen-image' })
  const june = newEntity({ id: 'june', kind: 'character', name: 'June', now: 1, card: 'A tired woman in her forties.' }, id)
  const diner = newEntity({ id: 'diner', kind: 'place', name: 'Diner', now: 1 }, id)
  const items: ScriptsItem[] = []
  for (const drawing of june.appearances[0].drawings) {
    drawing.item = `june-${drawing.view}`
    drawing.approved = true
    items.push(item({ id: drawing.item, kind: 'drawing' }))
  }
  const wide = diner.appearances[0].drawings.find((drawing) => drawing.view === 'wide')!
  wide.item = 'diner-wide'
  wide.approved = true
  items.push(item({ id: 'diner-wide', kind: 'drawing' }))
  session.entities = [june, diner]
  const start = { june: { ...defaultState(june), facing: 'camera' as const } }
  session.scenes = [
    newScene({ id: 'sc1', title: 'Closing', now: 1, place: 'diner', present: ['june'], start }),
    newScene({ id: 'sc2', title: 'Later', now: 1, place: 'diner', present: ['june'], start }),
  ]
  session.shots = [
    newShot({ id: 'sh1', scene: 'sc1', now: 1, seconds: 5, events: [{ kind: 'line', id: 'e1', speaker: 'june', text: "We're closed.", how: 'quietly' }] }),
    newShot({ id: 'sh2', scene: 'sc1', now: 1, seconds: 5, continues: true }),
    newShot({ id: 'sh3', scene: 'sc2', now: 1, seconds: 5 }),
  ]
  return { session, items }
}

/** The pool after one item changed, as the view hands it over: a new list, the changed item a new object, the rest kept. */
const withItem = (items: ScriptsItem[], itemId: string, patch: Partial<ScriptsItem>) =>
  items.map((one) => (one.id === itemId ? { ...one, ...patch } : one))

const plain = (map: Map<string, unknown>) => JSON.parse(JSON.stringify([...map]))

test('the cached derivation equals a fresh deriveScript through a take queued, running and ready', () => {
  const { session, items: first } = world()
  const cache = new DeriveCache()
  const before = cache.derive(session, first)
  assertEquals(plain(before), plain(deriveScript(session, first)))
  assertEquals([...before.keys()], [...deriveScript(session, first).keys()])

  // a take of sh1 is queued: a new item, so every shot is derived again
  let items = [...first, item({ id: 'take-1', kind: 'take', state: 'queued', for: forShot('sh1') })]
  const queued = cache.derive(session, items)
  assertEquals(plain(queued), plain(deriveScript(session, items)))

  // it runs, then it is ready: only the item's state and revision change
  for (const patch of [{ state: 'running' as const }, { state: 'ready' as const, rev: 2 }]) {
    items = withItem(items, 'take-1', patch)
    const now = cache.derive(session, items)
    assertEquals(plain(now), plain(deriveScript(session, items)))
    // the shot in the other scene reads nothing of sh1's take, so it is the same derivation
    assertStrictEquals(now.get('sh3'), queued.get('sh3'))
  }

  // the take becomes sh1's chosen take: a new session, every shot derived again; sh2 continues it
  const chosen = { ...session, revision: session.revision + 1, shots: session.shots.map((shot) => shot.id === 'sh1' ? { ...shot, chosenTake: 'take-1' } : shot) }
  const after = cache.derive(chosen, items)
  assertEquals(plain(after), plain(deriveScript(chosen, items)))
  assertEquals(after.get('sh2')?.first?.item, 'take-1')

  // the take is redone: sh2, which continues it, changes; the cache follows
  items = withItem(items, 'take-1', { rev: 3, key: 'other' })
  const redone = cache.derive(chosen, items)
  assertEquals(plain(redone), plain(deriveScript(chosen, items)))
  assertStrictEquals(redone.get('sh3'), after.get('sh3'))

  // a drawing redrawn: whatever shot read it changes exactly as a fresh derivation says
  items = withItem(items, 'june-front', { rev: 2 })
  assertEquals(plain(cache.derive(chosen, items)), plain(deriveScript(chosen, items)))
})

test('the same map comes back when nothing a shot reads changed', () => {
  const { session, items } = world()
  const cache = new DeriveCache()
  const first = cache.derive(session, items)
  // a field no shot reads (when it was last touched) changes on a drawing
  const next = withItem(items, 'june-back', { updatedAt: 99 })
  const second = cache.derive(session, next)
  assertStrictEquals(second, first)
  assertEquals(plain(second), plain(deriveScript(session, next)))
  // the workspace's adult setting is read by every shot
  assertEquals(plain(cache.derive(session, next, { adult: true })), plain(deriveScript(session, next, { adult: true })))
})

test('the pool index and the remembered drawing staleness match the scans they replace', () => {
  const { session, items: base } = world()
  const june = session.entities[0]!
  const appearance = june.appearances[0]!
  const front = appearance.drawings.find((drawing) => drawing.view === 'front')!
  const side = appearance.drawings.find((drawing) => drawing.view === 'side')!
  const of = (drawing: typeof front) => ({ entity: 'june', appearance: appearance.id, drawing: drawing.id, view: drawing.view, shot: null, role: null })
  let items = base.map((one) => one.id === 'june-front'
    ? { ...one, for: of(front), recipe: { drawingKey: drawingKeyOf(session, june, appearance, 'front', null) } }
    : one.id === 'june-side'
    ? { ...one, for: of(side), recipe: { made: 'view' }, inputs: [{ item: 'june-front', rev: 1, as: 'source' }] }
    : one) as ScriptsItem[]
  items.push(item({ id: 'take-a', kind: 'take', for: forShot('sh1') }), item({ id: 'take-b', kind: 'take', for: forShot('sh1') }))

  const index = indexItems(items)
  assertEquals(index.takesByShot.get('sh1')?.map((one) => one.id), ['take-a', 'take-b'])
  assert(!index.takesByShot.has('sh3'))
  assertStrictEquals(index.byId.get('june-side'), items.find((one) => one.id === 'june-side'))

  const check = (session: ScriptsSession, items: ScriptsItem[]) => {
    const stale = staleDrawings(session, items, indexItems(items).byId)
    for (const one of items) assertEquals(stale(one), drawingStale(session, items, one), one.id)
    return stale
  }
  check(session, items)
  // the front redrawn: the side drawn from it is out of date, and the remembered answer follows
  assertEquals(check(session, items)(items.find((one) => one.id === 'june-side')!), null)
  items = withItem(items, 'june-front', { rev: 2 })
  assert(check(session, items)(items.find((one) => one.id === 'june-side')!), 'the side is out of date once the front is redrawn')
  // the card changed: the front is out of date, and so is the side drawn from it
  const changed = { ...session, entities: session.entities.map((one) => one.id === 'june' ? { ...one, card: 'A woman in her twenties.' } : one) }
  assert(check(changed, items)(items.find((one) => one.id === 'june-front')!), 'the front is out of date once the card changed')
})

test('a remembered value reads back in its fallback\'s shape', () => {
  assertEquals(rememberedShape(null, { kind: 'character', entity: null }), { kind: 'character', entity: null })
  assertEquals(rememberedShape({ entity: 'x' }, { kind: 'character', entity: null }), { kind: 'character', entity: 'x' })
  assertEquals(rememberedShape('m', 's'), 'm')
  assertEquals(rememberedShape(3, 's'), 's')
  assertEquals(rememberedShape({}, [] as string[]), [])
  assertEquals(rememberedShape(['a'], [] as string[]), ['a'])
  assertEquals(rememberedShape('shot-1', null), 'shot-1')
  assertEquals(rememberedShape(['x'], null), null)
})
