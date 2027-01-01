import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { createSlots } from '../src/server.ts'

test('createSlots: never runs more tasks at once than it has slots', async () => {
  const slots = createSlots(2)
  let running = 0
  let peak = 0
  const task = async () => {
    running++
    peak = Math.max(peak, running)
    await new Promise((resolve) => setTimeout(resolve, 10))
    running--
  }
  await Promise.all(Array.from({ length: 6 }, () => slots.run(task)))
  assertEquals(peak, 2)
})
