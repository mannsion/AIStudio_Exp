import { test } from 'bun:test'
import { Duplex } from 'node:stream'
import bootstrap from '../../configuration/bootstrap/startup.json' with { type: 'json' }
import policySource from '../../configuration/services/weightroom/policy.json' with { type: 'json' }
import { parseStartupBootstrap } from '../server/control/configuration.ts'
import { parseWeightroomPolicy } from '../contracts/weightroom.ts'
import { createWeightroomRuntime } from '../server/weightroom/runtime.ts'
import { archiveFile, readArchivedFile } from '../server/weightroom/archive.ts'
import { daemonLibraryPath } from '../server/weightroom/paths.ts'
import { fixtureComputeBackend, assert, assertEquals, rejects, deferred } from './test-helpers.ts'
import type { SetupRepositorySnapshot } from '../contracts/setup.ts'
import type { ComposeStart, createDockerControl } from '../server/control/docker.ts'

test('library locations use verified native/daemon pairs without inventing Windows drive mappings', async () => {
  const anchors = [{ native: 'D:\\Models', daemon: '/run/desktop/mnt/host/d/Models' }, { native: '/home/fixture/.cache/weightroom', daemon: '/data/existing-library' }]
  assertEquals(daemonLibraryPath('D:\\Models\\new library', anchors), '/run/desktop/mnt/host/d/Models/new library')
  assertEquals(daemonLibraryPath('/home/fixture/.cache/weightroom/nested', anchors), '/data/existing-library/nested')
  assertEquals(daemonLibraryPath('/mnt/explicit-daemon-path', anchors), '/mnt/explicit-daemon-path')
  await rejects(() => daemonLibraryPath('E:\\Unknown', anchors), 'outside the verified')
  await rejects(() => daemonLibraryPath('relative/path', anchors), 'absolute')
})

test('private Docker archive accepts exactly one bounded regular file', async () => {
  const bytes = new TextEncoder().encode('fixture-token')
  const tar = await archiveFile('api.token', bytes, 1450, 1451, 16384)
  const source = async function* () { yield tar }
  assertEquals(new TextDecoder().decode(await readArchivedFile(source(), 'api.token', 4096, 16384)), 'fixture-token')
  await rejects(() => readArchivedFile(source(), 'other', 4096, 16384), 'unexpected')
  await rejects(() => readArchivedFile(source(), 'api.token', 3, 16384), 'unexpected')
  await rejects(() => readArchivedFile(source(), 'api.token', 4096, 1), 'bound')
})

function fixture(options: { probeError?: () => string | null; validation?: () => Promise<void>; timeoutMs?: number; waiting?: () => boolean; health?: () => Response } = {}) {
  const config = parseStartupBootstrap(bootstrap)
  const policy = parseWeightroomPolicy(structuredClone(policySource)); policy.handoff.pollMs = 1; if (options.timeoutMs) policy.handoff.timeoutMs = options.timeoutMs
  const snapshot: SetupRepositorySnapshot = {
    revision: 'fixture', evidence: { required: true, complete: false, fingerprint: 'a'.repeat(64), issues: [], requiredServices: ['weightroom'] }, credentials: {},
    runtime: { libraryService: 'weightroom', requiredCredentials: ['hf', 'civitai'] }, sourceCredentials: { hf: 'hf-private-fixture', civitai: 'civitai-private-fixture' },
    connections: Object.fromEntries(config.services.map((service) => [service.id, { computeBackend: fixtureComputeBackend(service), mode: 'local', url: '', device: null, configuration: Object.fromEntries(service.configuration.map((field) => [field.id, field.kind === 'directory' ? 'D:\\Models' : ''])) }])),
  }
  let running = false, started = 'initial', source = '/daemon/models', received: unknown = null
  const calls = { starts: [] as ComposeStart[], stopped: [] as string[][], probes: [] as Record<string, unknown>[], removed: 0 }
  const inspection = () => ({ Id: 'fixture-library', State: { Status: running ? 'running' : 'exited', StartedAt: started }, Config: { User: '1450:1451' }, Mounts: [{ Type: 'bind', Source: source, Destination: '/weightroom', RW: true }] })
  const session = 'aaaaaaaa-aaaa-4aaa-aaaa-aaaaaaaaaaaa'
  const container = { exec: async (input: { Cmd: string[] }) => {
    const action = input.Cmd.at(-1)
    const failure = action === 'probe' ? options.probeError?.() : null
    return { start: async () => {
      const chunks: Uint8Array[] = []; let read = false
      return new Duplex({
        read() { if (read || action === 'receive') return; read = true; if (action === 'probe') this.push(JSON.stringify(failure ? { error: failure } : { ready: options.waiting?.() ?? true, session })); this.push(null) },
        write(chunk, _encoding, done) { chunks.push(new Uint8Array(chunk)); done() },
        final(done) { if (action === 'receive') { received = JSON.parse(Buffer.concat(chunks).toString()); this.push('{"accepted":true}'); this.push(null) }; done() },
      })
    }, inspect: async () => ({ ExitCode: failure ? 1 : 0 }) }
  }, inspect: async () => inspection(), getArchive: async ({ path }: { path: string }) => {
    const name = path.split('/').at(-1)!; const bytes = await archiveFile(name, new TextEncoder().encode(name === 'api.token' ? 'fixture-api-token' : 'waiting\n'), 1450, 1451, 16384)
    return (async function* () { yield bytes })()
  } }
  const docker = {
    client: { listContainers: async () => running ? [{ Id: 'fixture-library' }] : [], getContainer: () => container,
      createContainer: async (input: Record<string, unknown>) => { calls.probes.push(input); await options.validation?.(); return { start: async () => {}, wait: async () => ({ StatusCode: 0 }), logs: async () => new TextEncoder().encode('{"ok":true,"created":false,"existingLibrary":true}'), remove: async () => { calls.removed++ } } },
    },
    deployment: async () => ({ image: 'sha256:fixture-controller', mounts: [{ destination: '/stack', source: '/daemon/aistudio' }, { destination: '/model-store', source: '/daemon/models' }] }),
    resolved: async () => ({ weightroom: { user: '1450:1451' } }),
    inspect: async () => ({ available: true, containers: running ? [{ id: 'fixture-library', service: 'weightroom', state: 'running', health: 'healthy', model: null, mounts: [{ source, destination: '/weightroom' }] }] : [] }),
    start: async (request: ComposeStart) => { calls.starts.push(structuredClone(request)); source = request.modelHome!; running = true; started = `start-${calls.starts.length}` },
    stop: async (ids: string[]) => { calls.stopped.push(ids); running = false },
  }
  const runtime = createWeightroomRuntime({ docker: docker as unknown as ReturnType<typeof createDockerControl>, config, policy, root: '/stack', gateway: 'http://fixture', env: { AISTUDIO_NATIVE_WEIGHTROOM_HOME: 'D:\\Models', AISTUDIO_NATIVE_STACK_ROOT: 'C:\\AIStudio', AISTUDIO_WEIGHTROOM_HOME_SOURCE: 'configured' }, fetch: async () => options.health?.() ?? Response.json({ ok: true, keys: { hf: true, civitai: true }, models: 12 }) })
  return { runtime, snapshot, calls, get received() { return received }, setSource(value: string) { source = value }, setRunning() { running = true } }
}

test('library bootstrap preserves identity/home, sends source tokens only through bounded private stdin and gates broker on applied proof', async () => {
  const f = fixture()
  await rejects(() => f.runtime.access(f.snapshot), 'Start and verify')
  await f.runtime.start({ services: ['weightroom'] }, new AbortController().signal, f.snapshot)
  assertEquals(f.received, { version: 1, session: 'aaaaaaaa-aaaa-4aaa-aaaa-aaaaaaaaaaaa', sources: f.snapshot.sourceCredentials })
  assert(!JSON.stringify(f.calls.starts).includes('private-fixture'), 'Docker compose requests never contain source credentials')
  assertEquals(f.calls.starts[0].modelHome, '/daemon/models')
  assertEquals(f.calls.probes[0].User, '1450:1451', 'Directory checks use Weightroom identity, not the shared service account')
  assertEquals(f.calls.removed, 1)
  assertEquals((await f.runtime.status(f.snapshot)).models, 12)
  const access = await f.runtime.access(f.snapshot)
  assertEquals(access.home, 'D:\\Models')
  assertEquals(access.token, 'fixture-api-token')
  const changed = structuredClone(f.snapshot); changed.sourceCredentials.hf = 'changed-private-fixture'
  await rejects(() => f.runtime.access(changed), 'Resume and verify')
  f.setSource('/wrong-library')
  await rejects(() => f.runtime.access(f.snapshot), 'different location')
})

test('library lock stops an inherited container without RAM credential proof and requires saved tokens on resume', async () => {
  const f = fixture(); f.setRunning()
  assert(!(await f.runtime.status(f.snapshot)).error, 'A saved library awaiting its first startup is idle, not failed.')
  await f.runtime.lock()
  assert(!(await f.runtime.status(f.snapshot)).error, 'A clean lock requires resumption without a fabricated startup error.')
  assertEquals(f.calls.stopped, [['weightroom']])
  const missing = structuredClone(f.snapshot); missing.sourceCredentials.civitai = null
  await rejects(() => f.runtime.start({ services: ['weightroom'] }, new AbortController().signal, missing), 'Civitai')
  assertEquals(f.calls.starts, [])
  await f.runtime.start({ services: ['weightroom'] }, new AbortController().signal, f.snapshot)
  await f.runtime.lock()
  await rejects(() => f.runtime.access(f.snapshot), 'Start and verify')
})

test('concurrent identical library starts join and an already healthy saved configuration remains idempotent', async () => {
  const f = fixture(), signal = new AbortController().signal
  await Promise.all([f.runtime.start({ services: ['weightroom'] }, signal, f.snapshot), f.runtime.start({ services: ['weightroom'] }, signal, f.snapshot), f.runtime.start({ services: ['weightroom'] }, signal, f.snapshot)])
  assertEquals(f.calls.starts.length, 1)
  await f.runtime.start({ services: ['weightroom'] }, signal, f.snapshot)
  assertEquals(f.calls.starts.length, 1)
  const status = await f.runtime.status(f.snapshot)
  assert(status.ready && !status.operation && !status.error)
})

test('failed startup stops its attempted worker, settles progress and clears stale errors before a retry validates', async () => {
  let fail = true, hold = false
  const entered = deferred(), release = deferred()
  const f = fixture({ probeError: () => fail ? 'The model library startup marker is invalid.' : null, validation: async () => { if (hold) { entered.resolve(); await release.promise } } })
  const signal = new AbortController().signal
  await rejects(() => f.runtime.start({ services: ['weightroom'] }, signal, f.snapshot), 'startup marker')
  assertEquals(f.calls.stopped, [['weightroom']])
  const failed = await f.runtime.status(f.snapshot)
  assert(!failed.operation && failed.error?.includes('startup marker') && !failed.ready)
  fail = false; hold = true
  const retry = f.runtime.start({ services: ['weightroom'] }, signal, f.snapshot)
  await entered.promise
  const starting = await f.runtime.status(f.snapshot)
  assert(starting.operation?.phase === 'validating' && starting.operation.elapsedMs >= 0 && !starting.error)
  release.resolve(); await retry
  assert((await f.runtime.status(f.snapshot)).ready)
})

test('preparation failures and a silent startup deadline cannot leave a running phase or an abandoned worker', async () => {
  const invalid = fixture({ validation: async () => { throw new Error('Fixture storage permission failure') } })
  await rejects(() => invalid.runtime.start({ services: ['weightroom'] }, new AbortController().signal, invalid.snapshot), 'storage permission')
  assert(!(await invalid.runtime.status(invalid.snapshot)).operation && invalid.calls.starts.length === 0)
  const timeout = fixture({ timeoutMs: 10, waiting: () => false })
  await rejects(() => timeout.runtime.start({ services: ['weightroom'] }, new AbortController().signal, timeout.snapshot), 'time limit')
  const status = await timeout.runtime.status(timeout.snapshot)
  assert(!status.operation && status.error?.includes('time limit') && timeout.calls.stopped.length === 1)
})

test('permanent readiness rejection fails promptly with a safe actionable error and stops the attempted worker', async () => {
  for (const status of [401, 403, 500]) {
    let probes = 0
    const f = fixture({ health: () => { probes++; return Response.json({ error: { code: status === 403 ? 'forbidden_host' : 'unexpected', message: 'private upstream diagnostic' } }, { status }) } })
    await rejects(() => f.runtime.start({ services: ['weightroom'] }, new AbortController().signal, f.snapshot), status === 403 ? 'allowed-hosts' : `HTTP ${status}`)
    const state = await f.runtime.status(f.snapshot)
    assert(probes === 1 && !state.operation && f.calls.stopped.length === 1)
    assert(!state.error?.includes('private upstream diagnostic'))
  }
})

test('configured transient gateway statuses retry, while malformed successful health and missing required credentials fail', async () => {
  let probes = 0
  const transient = fixture({ health: () => ++probes === 1 ? new Response('gateway route is not installed yet', { status: 404 }) : Response.json({ ok: true, keys: { hf: true, civitai: true }, models: 12 }) })
  await transient.runtime.start({ services: ['weightroom'] }, new AbortController().signal, transient.snapshot)
  assert(probes === 2 && transient.calls.stopped.length === 0)
  for (const response of [new Response('invalid successful health'), Response.json({ ok: 'yes', keys: { hf: true, civitai: true } }), Response.json({ ok: true, keys: { hf: true, civitai: false } }), Response.json({ ok: true, keys: { hf: 'true', civitai: 'true' } })]) {
    const f = fixture({ health: () => response })
    await rejects(() => f.runtime.start({ services: ['weightroom'] }, new AbortController().signal, f.snapshot))
    assert(f.calls.stopped.length === 1 && !(await f.runtime.status(f.snapshot)).operation)
  }
})

test('HTML app fallback during gateway route propagation retries without accepting it as model-library health', async () => {
  let probes = 0
  const f = fixture({ health: () => ++probes === 1 ? new Response('<html>App startup shell</html>', { headers: { 'content-type': 'text/html; charset=utf-8' } }) : Response.json({ ok: true, keys: { hf: true, civitai: true }, models: 12 }) })
  await f.runtime.start({ services: ['weightroom'] }, new AbortController().signal, f.snapshot)
  assert(probes === 2 && !f.calls.stopped.length && (await f.runtime.status(f.snapshot)).ready)
  const malformed = fixture({ health: () => new Response('<html>Broken JSON health endpoint</html>', { headers: { 'content-type': 'application/json' } }) })
  await rejects(() => malformed.runtime.start({ services: ['weightroom'] }, new AbortController().signal, malformed.snapshot), 'invalid readiness')
  assert(malformed.calls.stopped.length === 1)
  const persistent = fixture({ timeoutMs: 10, health: () => new Response('<html>App fallback</html>', { headers: { 'content-type': 'text/html' } }) })
  await rejects(() => persistent.runtime.start({ services: ['weightroom'] }, new AbortController().signal, persistent.snapshot), 'time limit')
  assert(!(await persistent.runtime.status(persistent.snapshot)).ready && persistent.calls.stopped.length === 1)
})

test('model library folder check: each failure names its reason', async () => {
  const { libraryCheckMessage } = await import('../server/weightroom/filesystem.ts')
  const policy = parseWeightroomPolicy(policySource)
  assert(libraryCheckMessage('marker-too-large', policy).includes(`larger than ${policy.filesystem.libraryMarkerBytes} bytes`))
  assert(libraryCheckMessage('not-writable', policy).includes('cannot write'))
  assert(libraryCheckMessage(undefined, policy).startsWith('Choose an empty writable directory'))
})
