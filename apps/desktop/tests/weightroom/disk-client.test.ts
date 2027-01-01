import { test } from 'bun:test'
import { createConductorDisk } from '../../src/server/conductor/disk.ts'
import { ConductorUnavailableError } from '../../src/server/conductor/transport.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('dockerDisk returns an empty reading with a plain reason when Conductor is down, and other failures still throw', async () => {
  const down = createConductorDisk(async () => { throw new ConductorUnavailableError() })
  const reading = await down.dockerDisk()
  assert(reading.error?.includes('Conductor is not running') && reading.images.length === 0 && reading.volumes.length === 0 && reading.buildCache.entries === 0)
  const refused = await createConductorDisk(async () => { throw new ConductorUnavailableError('Docker said no.', 502) }).dockerDisk()
  assert(refused.error === 'Docker said no.')
  let thrown = false
  try { await createConductorDisk(async () => { throw new TypeError('bug') }).dockerDisk() } catch { thrown = true }
  assert(thrown)
})

test('removal and prune call Conductor\'s disk routes with the refs', async () => {
  const calls: unknown[][] = []
  const disk = createConductorDisk((async (...args: unknown[]) => { calls.push(args); return { results: [], freed: 0 } }) as never)
  await disk.removeDockerImages(['aistudio-app:old'])
  await disk.pruneBuildCache()
  assert(calls[0]![0] === '/control/disk/images/remove' && JSON.stringify(calls[0]![1]) === '{"refs":["aistudio-app:old"]}')
  assert(calls[1]![0] === '/control/disk/build-cache/prune')
})
