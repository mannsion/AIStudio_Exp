import { test } from 'bun:test'
import { sameStaged, Stage, type Beat } from '../../../src/components/bit/stage.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const same = (a: unknown, b: unknown, message = 'Values differ') => assert(JSON.stringify(a) === JSON.stringify(b), `${message}: ${JSON.stringify(a)} vs ${JSON.stringify(b)}`)

/** A small state for the stage: a list of items (added, removed, reordered) and a level that moves in steps. */
type Toy = { items: string[]; level: number }
type ToyBeat = Beat<Toy>

function diffToy(a: Toy, b: Toy): ToyBeat[] {
  const beats: ToyBeat[] = []
  for (const item of a.items) {
    if (!b.items.includes(item)) beats.push({ id: `-:${item}`, kind: 'remove', budgetMs: 0, commit: (shown) => ({ ...shown, items: shown.items.filter((x) => x !== item) }) })
  }
  for (const item of b.items) {
    if (!a.items.includes(item)) beats.push({ id: `+:${item}`, kind: 'add', budgetMs: 0, commit: (shown) => shown.items.includes(item) ? shown : { ...shown, items: [...shown.items, item] } })
  }
  const kept = b.items.filter((item) => a.items.includes(item)), was = a.items.filter((item) => b.items.includes(item))
  if (kept.join() !== was.join()) {
    beats.push({ id: 'order', kind: 'sync', budgetMs: 0, commit: (shown) => ({ ...shown, items: [...shown.items].sort((x, y) => b.items.indexOf(x) - b.items.indexOf(y)) }) })
  }
  if (a.level !== b.level) {
    const from = a.level, to = b.level
    beats.push({ id: 'level', kind: 'level', budgetMs: 1000, commit: (shown, progress = 1) => ({ ...shown, level: progress >= 1 ? to : from + (to - from) * progress }) })
  }
  return beats
}

const toy = (items: string[] = [], level = 0): Toy => ({ items, level })
const ids = (beats: ToyBeat[]) => beats.map((beat) => beat.id)

function stage(initial: Toy, clock = { at: 0 }, options = { maxLagMs: 4000, queueMax: 12 }) {
  return { stage: new Stage(initial, diffToy, () => options, () => clock.at), clock }
}

test('stage: the agent origin queues beats, commits land one by one, user and load show at once', () => {
  const { stage: s } = stage(toy(['a']))
  s.update(toy(['a', 'b'], 1), 'agent')
  assert(s.shown.items.length === 1 && s.shown.level === 0, 'nothing shows yet')
  same(ids(s.pending), ['+:b', 'level'])
  s.commit(s.pending[0])
  assert(s.shown.items.length === 2 && s.shown.level === 0, 'only the first beat landed')
  s.commit(s.pending[0])
  assert(s.shown.level === 1 && s.pending.length === 0)

  const { stage: u } = stage(toy())
  u.update(toy(['x']), 'agent')
  u.update(toy(['y']), 'user')
  assert(u.shown.items[0] === 'y' && u.pending.length === 0, 'a user change drops the pending beats and shows at once')
  u.update(toy(['z']), 'load')
  assert(u.shown.items[0] === 'z')
})

test('stage: an update with beats pending re-diffs against shown plus pending, losing and repeating nothing', () => {
  const { stage: s } = stage(toy())
  s.update(toy(['a']), 'agent')
  s.update(toy(['a', 'b']), 'agent')
  same(ids(s.pending), ['+:a', '+:b'], 'one beat per item, no duplicate')
  s.update(toy(['b']), 'agent')
  same(ids(s.pending), ['+:a', '+:b', '-:a'], 'the removal comes after the add that is still pending')
  for (const beat of [...s.pending]) s.commit(beat)
  same(s.shown, s.target, 'ends on the live state')
  s.update(toy(['b']), 'agent')
  assert(s.pending.length === 0, 'the same live state again changes nothing')
})

test('stage: a beat commits in steps while pending, and a flush shows the live state', () => {
  const { stage: s } = stage(toy([], 0))
  s.update(toy([], 10), 'agent')
  const beat = s.pending[0]
  s.commit(beat, 0.5)
  assert(s.shown.level === 5 && s.pending.length === 1)
  s.commit(beat, 1)
  assert(s.shown.level === 10 && s.pending.length === 0)
  s.commit(beat, 1)
  assert(s.shown.level === 10, 'a landed beat commits nothing again')
  s.update(toy(['a'], 2), 'agent')
  let shown = 0
  s.on('shown', () => { shown++ })
  s.flush()
  assert(s.shown.level === 2 && s.shown.items[0] === 'a' && s.pending.length === 0 && shown === 1)
})

test('stage: a beat nobody performed commits itself after maxLagMs, a started one gets its time from the start', () => {
  const { stage: s, clock } = stage(toy(), { at: 1000 })
  s.update(toy(['a'], 1), 'agent')
  assert(s.nextDeadline() === 5000)
  clock.at = 4999
  assert(s.expire() === 0 && s.pending.length === 2)
  s.start(s.pending[1])
  clock.at = 5000
  assert(s.expire() === 1, 'the unperformed one commits')
  assert(s.shown.items.length === 1 && s.shown.level === 0)
  clock.at = 9998
  assert(s.expire() === 0, 'the started one has its budget from the start')
  clock.at = 9999
  assert(s.expire() === 1 && s.shown.level === 1 && s.pending.length === 0 && s.nextDeadline() === null)
})

test('stage: more pending beats than queueMax collapses the queue', () => {
  const { stage: s } = stage(toy(), { at: 0 }, { maxLagMs: 4000, queueMax: 3 })
  let flushed = 0
  s.on('flush', () => { flushed++ })
  s.update(toy(['a', 'b']), 'agent')
  assert(s.pending.length === 2 && flushed === 0)
  s.update(toy(['a', 'b', 'c', 'd']), 'agent')
  assert(s.pending.length === 0 && flushed === 1 && s.shown.items.length === 4)
})

test('stage: beats with nothing to act out land as soon as the ones before them did; claims keep beats pending', () => {
  const { stage: s } = stage(toy(['a', 'b']))
  s.update(toy(['b', 'a', 'c']), 'agent')
  same(ids(s.pending), ['+:c', 'order'])
  s.claim([s.pending[0]])
  same(ids(s.unclaimed()), ['order'], 'a claimed beat is taken but still pending')
  s.commit(s.pending[0])
  assert(s.pending.length === 0, 'the reorder landed right behind the add')
  same(s.shown.items, ['b', 'a', 'c'])
  same(s.project(), s.shown)
})

test('stage: with every beat landed the view is the live state itself, even where a beat missed part of the change', () => {
  const lossy = (a: Toy, b: Toy): ToyBeat[] => a.level === b.level ? [] : [{ id: 'level', kind: 'level', budgetMs: 0, commit: (shown) => ({ ...shown, level: b.level }) }]
  const s = new Stage(toy(['a'], 0), lossy, () => ({ maxLagMs: 4000, queueMax: 12 }), () => 0)
  const live = toy(['a', 'b'], 1)
  s.update(live, 'agent')
  assert(s.shown.items.length === 1 && s.pending.length === 1, 'the new item is no beat of this diff')
  s.commit(s.pending[0])
  assert(s.shown === live, 'once nothing is pending the view is the live state')
  const later = toy(['a', 'b', 'c'], 1)
  s.update(later, 'agent')
  assert(s.pending.length === 0 && s.shown === later, 'a change no beat covers shows at once when nothing is pending')
})

test('sameStaged: the same values field by field, not equal copies', () => {
  const items = ['a']
  assert(sameStaged({ items, level: 1 }, { items, level: 1 }))
  assert(!sameStaged({ items, level: 1 }, { items: ['a'], level: 1 }), 'an equal copy is a change')
  assert(!sameStaged({ items, level: 1 }, { items, level: 2 }))
})
