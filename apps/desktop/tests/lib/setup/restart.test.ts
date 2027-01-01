import { test } from 'bun:test'
import { settledStart } from '../../../src/lib/setup/restart.ts'
import type { ControlStatus } from '../../../../../infrastructure/conductor/server/control/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
async function rejects(run: () => Promise<unknown>, includes: string) {
  try { await run() } catch (error) { assert(error instanceof Error && error.message.includes(includes), `wrong error: ${error}`); return }
  throw new Error('expected a rejection')
}
const status = (operation: ControlStatus['operation']) => ({ operation } as ControlStatus)
const running = () => status({ state: 'running', services: ['weightroom'], error: null })
const instantly = { wait: async () => {} }

test('restart: followed until Conductor is done; its own words when the start failed', async () => {
  const later = [running(), status({ state: 'failed', services: ['weightroom'], error: "The library's weightroom.json is larger than 65536 bytes." })]
  await rejects(() => settledStart(running(), ['weightroom'], async () => later.shift()!, instantly), 'weightroom.json is larger')
  assert((await settledStart(running(), ['weightroom'], async () => status(null), instantly)).operation === null)
  // another service's failed operation is not this restart's
  assert((await settledStart(status({ state: 'failed', services: ['comfyui'], error: 'x' }), ['weightroom'], async () => status(null), instantly)).operation?.services[0] === 'comfyui')
  let clock = 0
  await rejects(() => settledStart(running(), ['weightroom'], async () => running(), { wait: async () => { clock += 1000 }, now: () => clock, followMs: 5000 }), 'still running')
})
