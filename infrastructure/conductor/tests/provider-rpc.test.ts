import { test } from 'bun:test'
import { createToolProviderClient, retryable, retryDelay, ToolProviderError } from '../server/agents/provider-rpc.ts'
import type { ToolProviderRequest } from '../contracts/agents.ts'
import { assert, assertEquals, rejects } from './test-helpers.ts'

/** The app's tool provider RPC riding out a short outage: a fake fetch answers each try from a script. */
function client(script: (op: ToolProviderRequest['op'], attempt: number) => Response | Error, retryMs = 10_000) {
  const tries: ToolProviderRequest['op'][] = []
  const waits: boolean[] = []
  const rpc = createToolProviderClient({
    url: 'http://app.test/api/internal/agents', token: 'cap', timeoutMs: 5000, retryMs,
    onWait: (waiting) => { waits.push(waiting) },
    fetch: (async (_url: string | URL | Request, init?: RequestInit) => {
      const request = JSON.parse(String(init?.body)) as ToolProviderRequest
      tries.push(request.op)
      const answer = script(request.op, tries.length)
      if (answer instanceof Error) throw answer
      return answer
    }) as typeof fetch,
  })
  return { rpc, tries, waits }
}
const badGateway = () => new Response('Bad Gateway', { status: 502 })

test('a call answered 502 by the gateway is tried again and goes through once the app is back', async () => {
  const { rpc, tries, waits } = client((_op, attempt) => attempt < 3 ? badGateway() : Response.json({ ok: true }))
  assertEquals(await rpc.call({ op: 'state', turnId: 't' }), { ok: true })
  assertEquals(tries.length, 3)
  assertEquals(waits, [true, false], 'the wait is announced once and ended once')
})

test('a tool call is tried again after a 502 but never after no answer or a 504, where the app may have it', async () => {
  const tool: ToolProviderRequest = { op: 'tool', turnId: 't', toolCallId: 'c', name: 'render', arguments: {} }
  const gateway = client((_op, attempt) => attempt === 1 ? badGateway() : Response.json({ output: 'ok' }))
  assertEquals(await gateway.rpc.call(tool), { output: 'ok' })
  assertEquals(gateway.tries.length, 2)

  const transport = client(() => new TypeError('connection reset'))
  await rejects(() => transport.rpc.call(tool), 'could not be reached')
  assertEquals(transport.tries.length, 1)
  assertEquals(transport.waits, [])

  const timeout = client(() => new Response('Gateway Timeout', { status: 504 }))
  await rejects(() => timeout.rpc.call(tool), 504)
  assertEquals(timeout.tries.length, 1)
})

test('a control op is tried again after no answer; a refusal is not tried again', async () => {
  const transport = client((_op, attempt) => attempt === 1 ? new TypeError('connection refused') : Response.json({ ok: true }))
  assertEquals(await transport.rpc.call({ op: 'cancel', turnId: 't' }), { ok: true })
  assertEquals(transport.tries.length, 2)

  const refused = client(() => Response.json({ error: { message: 'Unknown turn.' } }, { status: 404 }))
  await rejects(() => refused.rpc.call({ op: 'finish', turnId: 't', outcome: {} as never }), 'Unknown turn.')
  assertEquals(refused.tries.length, 1)
})

test('a call gives up once its window has passed, as a 503', async () => {
  const { rpc, tries, waits } = client(() => new TypeError('connection refused'), 1000)
  const error = await rpc.call({ op: 'state', turnId: 't' }).then(() => null, (error) => error)
  assert(error instanceof ToolProviderError && error.status === 503, String(error))
  assert(tries.length >= 2 && tries.length <= 3, `tries: ${tries.length}`)
  assertEquals(waits, [true, false])
})

test('stopping the turn ends the wait between tries at once', async () => {
  const { rpc, tries } = client(() => badGateway())
  const controller = new AbortController()
  const started = Date.now()
  setTimeout(() => controller.abort(new Error('Stopped.')), 100)
  await rejects(() => rpc.call({ op: 'prepare', turnId: 't', mode: 'turn' }, controller.signal), 'Stopped.')
  assert(Date.now() - started < 1000, 'the wait ended with the signal')
  assertEquals(tries.length, 1)
})

test('the wait grows from half a second to five; only unreached or idempotent calls are tried again', () => {
  assertEquals([1, 2, 3, 6, 20].map(retryDelay), [500, 800, 1280, 5000, 5000])
  assertEquals(retryable('tool', new ToolProviderError(503, '')), true)
  assertEquals(retryable('tool', new ToolProviderError(0, '')), false)
  assertEquals(retryable('finish', new ToolProviderError(0, '')), true)
  assertEquals(retryable('finish', new ToolProviderError(504, '')), true)
  assertEquals(retryable('finish', new ToolProviderError(500, '')), false)
})
