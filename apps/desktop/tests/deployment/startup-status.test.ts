import { test } from 'bun:test'
import bootstrap from '../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }
import { createStartupStatusReader } from '../../src/server/startup/status.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
const configuration = () => structuredClone(bootstrap) as Parameters<typeof createStartupStatusReader>[0]['configuration']

test('foundation progress is available without Conductor or any credential', async () => {
  const calls: string[] = []
  const read = createStartupStatusReader({ configuration: configuration(), gateway: () => 'http://fixture', fetch: (input, init) => {
    const path = new URL(String(input)).pathname
    calls.push(path)
    assert(!new Headers(init?.headers).has('authorization'))
    assert(!init?.method || init.method === 'GET', 'Startup observation must not start containers')
    if (path === '/ping') return Promise.resolve(new Response('OK'))
    return Promise.reject(new Error('Conductor has not started'))
  } })
  const status = await read()
  assert(!status.ready)
  assert(JSON.stringify(calls) === JSON.stringify(['/ping', '/conductor/health']), JSON.stringify(calls))
  assert(status.foundation.length === 2 && status.foundation[0].state === 'healthy')
  assert(status.foundation[1].state === 'starting')
})

test('a healthy gateway and Conductor make the foundation ready', async () => {
  const read = createStartupStatusReader({ configuration: configuration(), gateway: () => 'http://fixture/', fetch: (input) => Promise.resolve(
    new URL(String(input)).pathname === '/ping' ? new Response('OK') : Response.json({ ok: true }),
  ) })
  const status = await read()
  assert(status.ready && status.foundation.length === 2)
  assert(status.foundation.every((service) => service.state === 'healthy' && service.model === null))
})

test('foundation waits for an upstream dependency without repeatedly probing services that cannot start', async () => {
  const calls: string[] = []
  const read = createStartupStatusReader({ configuration: configuration(), gateway: () => 'http://fixture', fetch: (input) => {
    calls.push(String(input))
    return Promise.reject(new Error('Gateway is unavailable'))
  } })
  const status = await read()
  assert(!status.ready && calls.length === 1)
  assert(status.foundation.every((service) => service.state === 'starting'))
  assert(status.foundation[1].detail.includes(status.foundation[0].label))
})

test('a not-yet-published Conductor route remains starting while an actual API error remains visible', async () => {
  let response = 404
  const read = createStartupStatusReader({ configuration: configuration(), gateway: () => 'http://fixture', fetch: (input) => {
    const path = new URL(String(input)).pathname
    return Promise.resolve(path === '/ping' ? new Response('OK') : new Response('Not ready', { status: response }))
  } })
  const starting = await read()
  assert(starting.foundation[1].state === 'starting')
  response = 500
  const failed = await read()
  assert(failed.foundation[1].state === 'unhealthy' && failed.foundation[1].detail.includes('500'))
  assert(!failed.ready)
})
