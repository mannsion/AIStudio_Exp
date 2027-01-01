import { test } from 'bun:test'
import { createTicker } from '../../src/lib/hooks/use-now.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function fake() {
  let time = 1000
  const timers = new Map<number, { tick: () => void; period: number }>()
  let next = 0
  const ticker = createTicker(() => time, (tick, period) => { timers.set(++next, { tick, period }); return next }, (id) => { timers.delete(id as number) })
  return { ticker, timers, advance(ms: number) { time += ms; for (const timer of [...timers.values()]) timer.tick() } }
}

test('subscribers of one period share a single timer, which stops with the last one', () => {
  const { ticker, timers } = fake()
  const a = ticker.subscribe(1000, () => {})
  const b = ticker.subscribe(1000, () => {})
  assert(timers.size === 1 && ticker.timers() === 1)
  a()
  assert(timers.size === 1)
  b()
  assert(timers.size === 0 && ticker.timers() === 0)
})

test('each period has its own timer', () => {
  const { ticker, timers } = fake()
  const a = ticker.subscribe(1000, () => {})
  const b = ticker.subscribe(500, () => {})
  assert(timers.size === 2)
  a(); b()
  assert(timers.size === 0)
})

test('a tick moves the snapshot and calls every listener; between ticks the snapshot is stable', () => {
  const { ticker, advance } = fake()
  let calls = 0
  const off = ticker.subscribe(1000, () => { calls++ })
  ticker.subscribe(1000, () => { calls++ })
  assert(ticker.snapshot(1000) === 1000 && ticker.snapshot(1000) === 1000)
  advance(1000)
  assert(calls === 2 && ticker.snapshot(1000) === 2000)
  off()
})

test('a period nobody watched is refreshed when the next subscriber arrives', () => {
  const { ticker, advance } = fake()
  const off = ticker.subscribe(1000, () => {})
  off()
  advance(60_000)
  assert(ticker.snapshot(1000) === 1000, 'unwatched: held')
  const again = ticker.subscribe(1000, () => {})
  assert(ticker.snapshot(1000) === 61_000)
  again()
})
