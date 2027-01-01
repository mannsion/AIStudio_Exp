import { test } from 'bun:test'
import { COOLDOWN_MS, guardReduce, IDLE, keepLine, opensQuestion, PHRASES, type GuardState, type Held } from '../../../src/components/bit/guard.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const held = (over: Partial<Held> = {}): Held => ({ ref: 1, kind: 'click', topic: 'rack', ...over })

test('guard: idle opens a question, extra attempts shake it, Keep going starts a cooldown that only bounces', () => {
  let s: GuardState = IDLE
  s = guardReduce(s, { type: 'intercept', held: held(), now: 100 })
  assert(s.phase === 'asking' && s.held.ref === 1)
  const again = guardReduce(s, { type: 'intercept', held: held({ ref: 2 }), now: 200 })
  assert(again.phase === 'asking' && again.held.ref === 1 && again.shake === 1, 'the first interaction stays held')
  s = guardReduce(again, { type: 'keep', now: 300 })
  assert(s.phase === 'cooldown' && s.until === 300 + COOLDOWN_MS)
  assert(!opensQuestion(s, 400))
  const bounced = guardReduce(s, { type: 'intercept', held: held({ ref: 3 }), now: 400 })
  assert(bounced.phase === 'cooldown' && bounced.bounce === 1)
  assert(guardReduce(bounced, { type: 'tick', now: 1000 }).phase === 'cooldown')
  assert(guardReduce(bounced, { type: 'tick', now: 300 + COOLDOWN_MS }).phase === 'idle')
  const reopened = guardReduce(bounced, { type: 'intercept', held: held({ ref: 4 }), now: 300 + COOLDOWN_MS })
  assert(reopened.phase === 'asking' && reopened.held.ref === 4, 'after the cooldown the next attempt asks again')
})

test('guard: Stop and hand it over holds the interaction until the turn is over, then goes idle', () => {
  let s: GuardState = guardReduce(IDLE, { type: 'intercept', held: held({ kind: 'key', topic: 'run' }), now: 0 })
  s = guardReduce(s, { type: 'stop' })
  assert(s.phase === 'stopping' && s.held.kind === 'key' && s.held.topic === 'run')
  assert(guardReduce(s, { type: 'intercept', held: held({ ref: 9 }), now: 10 }) === s, 'attempts while stopping change nothing')
  assert(guardReduce(s, { type: 'keep', now: 10 }) === s)
  assert(guardReduce(s, { type: 'released' }).phase === 'idle')
  assert(guardReduce(IDLE, { type: 'stop' }) === IDLE && guardReduce(IDLE, { type: 'keep', now: 0 }) === IDLE)
  const asking = guardReduce(IDLE, { type: 'intercept', held: held(), now: 0 })
  assert(guardReduce(asking, { type: 'reset' }).phase === 'idle', 'the turn ended by itself while asking')
})

test('guard: Bit varies his line after Keep going', () => {
  const lines = PHRASES.keepLines
  assert(keepLine(lines, 0) === lines[0] && keepLine(lines, 1) === lines[1] && keepLine(lines, lines.length) === lines[0])
  assert(keepLine(lines, -1) === lines[1], 'any number picks a line')
})
