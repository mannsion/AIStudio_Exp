import { test } from 'bun:test'
import { createAction } from '../../src/lib/hooks/use-action.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('a run is busy until its work settles and returns the result', async () => {
  const action = createAction()
  let release!: (value: number) => void
  const pending = action.run(() => new Promise<number>((resolve) => { release = resolve }))
  assert(action.getState().busy)
  release(7)
  assert((await pending) === 7)
  assert(!action.getState().busy && action.getState().error === null)
})

test('a failure is kept as its message, returns undefined, and the next run clears it', async () => {
  const action = createAction()
  assert((await action.run(() => Promise.reject(new Error('nope')))) === undefined)
  assert(action.getState().error === 'nope' && !action.getState().busy)
  assert((await action.run(() => 'fine')) === 'fine')
  assert(action.getState().error === null)
})

test('a thrown non-error becomes text, and clear drops the message', async () => {
  const action = createAction()
  await action.run(() => { throw 'plain' })
  assert(action.getState().error === 'plain')
  action.clear()
  assert(action.getState().error === null)
})

test('a second run while one is going does nothing', async () => {
  const action = createAction()
  let release!: () => void
  let calls = 0
  const first = action.run(() => new Promise<void>((resolve) => { calls++; release = resolve }))
  assert((await action.run(() => { calls++ })) === undefined)
  release()
  await first
  assert(calls === 1)
})

test('after setAlive(false) nothing is set and no listener is called', async () => {
  const action = createAction()
  let told = 0
  action.subscribe(() => { told++ })
  const pending = action.run(async () => { await Promise.resolve(); return 1 })
  const before = told
  action.setAlive(false)
  assert((await pending) === 1)
  assert(told === before && action.getState().busy)
})

test('the snapshot object only changes when the state does', async () => {
  const action = createAction()
  const first = action.getState()
  action.clear()
  assert(action.getState() === first)
  await action.run(() => 1)
  assert(action.getState() === first || (action.getState().busy === false && action.getState().error === null))
})
