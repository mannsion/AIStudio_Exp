import { test } from 'bun:test'
import bootstrap from '../../configuration/bootstrap/startup.json' with { type: 'json' }
import { probeHttpReadiness } from '../contracts/readiness.ts'
import { parseStartupBootstrap } from '../server/control/configuration.ts'
import { configurationProblem, formatOptions } from '../contracts/configuration.ts'
import { assert, assertEquals, rejects } from './test-helpers.ts'

test('shared foundation probes return structured HTTP status without credentials or raw response diagnostics', async () => {
  const strategy = parseStartupBootstrap(bootstrap).services.find((service) => service.id === 'conductor')!.health
  assert(strategy.kind !== 'docker')
  for (const status of [200, 401, 404, 500]) {
    const result = await probeHttpReadiness({ url: 'http://fixture/conductor/health', strategy, timeoutMs: 100, maxBytes: 1024,
      fetch: async (_url, init) => { assert(!new Headers(init?.headers).has('authorization')); return status === 200 ? Response.json({ ok: true }) : new Response('private response detail', { status }) },
    })
    assertEquals(result.httpStatus, status)
    assertEquals(result.state, status === 200 ? 'ready' : 'unhealthy')
    assert(!result.detail.includes('private response detail'))
  }
  const unavailable = await probeHttpReadiness({ url: 'http://fixture/conductor/health', strategy, timeoutMs: 100, maxBytes: 1024, fetch: () => { throw new TypeError('connection refused') } })
  assertEquals(unavailable.state, 'unavailable')
  assertEquals(unavailable.httpStatus, undefined)
})

test('shared readiness cancels oversized payloads and skips already-cancelled probes', async () => {
  const strategy = parseStartupBootstrap(bootstrap).services.find((service) => service.id === 'conductor')!.health
  assert(strategy.kind !== 'docker')
  let cancelled = false, called = false
  const oversized = await probeHttpReadiness({ url: 'http://fixture', strategy, timeoutMs: 100, maxBytes: 16, fetch: async () => new Response(new ReadableStream({ start(controller) { controller.enqueue(new Uint8Array(17)) }, cancel() { cancelled = true } })) })
  assert(cancelled && oversized.state === 'unhealthy' && oversized.httpStatus === 200)
  const abort = new AbortController()
  abort.abort()
  const skipped = await probeHttpReadiness({ url: 'http://fixture', strategy, timeoutMs: 100, maxBytes: 16, signal: abort.signal, fetch: async () => { called = true; return Response.json({ ok: true }) } })
  assert(!called && skipped.state === 'unavailable')
})

test('foundation declarations require public HTTP probes in dependency order without worker dependencies', async () => {
  const reversed = structuredClone(bootstrap)
  reversed.groups.foundation.reverse()
  await rejects(() => parseStartupBootstrap(reversed), 'ordered after')
  const duplicate = structuredClone(bootstrap)
  duplicate.groups.foundation.push(duplicate.groups.foundation[0])
  await rejects(() => parseStartupBootstrap(duplicate), 'unique')
  const worker = parseStartupBootstrap(bootstrap)
  worker.services.find((service) => service.id === 'conductor')!.dependencies.push('browser')
  await rejects(() => parseStartupBootstrap(worker), 'foundation dependencies')
  const docker = parseStartupBootstrap(bootstrap)
  docker.services.find((service) => service.id === 'conductor')!.health = { kind: 'docker' }
  await rejects(() => parseStartupBootstrap(docker), 'public HTTP')
})

test('options fields declare unique word-safe options, stay optional, and only they declare options', async () => {
  const fields = (edit: (field: Record<string, unknown>) => void) => {
    const copy = structuredClone(bootstrap) as { services: { id: string; configuration: Record<string, unknown>[] }[] }
    edit(copy.services.find((service) => service.id === 'comfyui')!.configuration.find((field) => field.kind === 'options')!)
    return copy
  }
  parseStartupBootstrap(bootstrap)
  await rejects(() => parseStartupBootstrap(fields((field) => { field.options = [] })), 'declare their options')
  await rejects(() => parseStartupBootstrap(fields((field) => { field.kind = 'text' })), 'declare their options')
  await rejects(() => parseStartupBootstrap(fields((field) => { field.required = true })), 'optional')
  await rejects(() => parseStartupBootstrap(fields((field) => { (field.options as unknown[]).push(structuredClone((field.options as unknown[])[0])) })), 'unique')
  await rejects(() => parseStartupBootstrap(fields((field) => { (field.options as { id: string }[])[0].id = 'fp8 matrix' })))
  const field = parseStartupBootstrap(bootstrap).services.find((service) => service.id === 'comfyui')!.configuration[0]
  assert(configurationProblem(field, '', 100) === null && configurationProblem(field, 'fp8_matrix_mult autotune', 100) === null)
  assert(configurationProblem(field, 'autotune fp8_matrix_mult', 100)?.includes('unknown or repeated'), 'options are saved in catalog order')
  assert(configurationProblem(field, 'autotune autotune', 100) && configurationProblem(field, 'cublas_ops', 100) && configurationProblem(field, ' autotune', 100))
  assert(formatOptions(field, ['autotune', 'fp8_matrix_mult', 'unknown']) === 'fp8_matrix_mult autotune')
})
