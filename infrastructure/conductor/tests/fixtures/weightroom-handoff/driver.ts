import { lstat, mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import DockerImplementation from 'dockerode'
import type Docker from 'dockerode'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import policySource from '../../../../configuration/services/weightroom/policy.json' with { type: 'json' }
import { parseWeightroomPolicy } from '../../../contracts/weightroom.ts'
import { runWeightroomAdapter } from '../../../server/weightroom/exec.ts'
import { decodeDockerOutput } from '../../../server/control/output.ts'
import { archiveFile, readArchivedFile } from '../../../server/weightroom/archive.ts'

const [endpoint, image, name] = process.argv.slice(2)
if (!endpoint || !image || !/^aistudio-weightroom-handoff-test-[a-f0-9]+$/.test(name)) throw new Error('Provide the local Docker endpoint, vendor image and isolated fixture name.')
const socketPath = endpoint.startsWith('unix://') ? decodeURIComponent(endpoint.slice('unix://'.length)) : endpoint.startsWith('npipe://') ? endpoint.slice('npipe://'.length) : null
if (!socketPath) throw new Error('The fixture requires a local Unix socket or Windows named pipe.')
const docker: Docker = new DockerImplementation({ socketPath, timeout: 10000 })
const root = fileURLToPath(new URL('../../../', import.meta.url))
const fixtures = fileURLToPath(new URL('.', import.meta.url))
const temporary = await mkdtemp(join(tmpdir(), 'aistudio-weightroom-handoff-'))
const libraryState = join(temporary, 'library-state')
let callerUid: number | null = null
try { callerUid = (process.getuid?.() ?? null) } catch { /* Windows has no POSIX caller UID. */ }
const vendorUid = callerUid === 1450 ? 1451 : 1450
const vendorGid = vendorUid
const policy = parseWeightroomPolicy(structuredClone(policySource))
policy.handoff.timeoutMs = 5000
policy.handoff.pollMs = 25
policy.vendor.cwd = '/fixture'
policy.vendor.command = ['bun', 'run', '/fixture/vendor.ts']
const policyPath = join(temporary, 'policy.json')
const credentials = { hf: `fixture-hf-${crypto.randomUUID()}`, civitai: `fixture-civitai-${crypto.randomUUID()}` }
const replacement = { hf: `fixture-hf-${crypto.randomUUID()}`, civitai: `fixture-civitai-${crypto.randomUUID()}` }
const brokerToken = `fixture-api-${crypto.randomUUID()}`
const privateValues = [...Object.values(credentials), ...Object.values(replacement), brokerToken]
const maximumOutput = policy.filesystem.maxOutputBytes
let container: Docker.Container | null = null

function assert(value: unknown, message: string): asserts value { if (!value) throw new Error(message) }
const digest = async (value: string) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(value)))].map((byte) => byte.toString(16).padStart(2, '0')).join('')
const payload = (session: string, sources = credentials) => new TextEncoder().encode(JSON.stringify({ version: 1, session, sources }))
async function rejects(operation: () => Promise<unknown>, message: string) {
  try { await operation() } catch (error) { assert(!privateValues.some((value) => String(error).includes(value)), 'A rejected handoff exposed fixture credentials.'); return }
  throw new Error(message)
}
async function execJson(source: string, args: string[] = []): Promise<Record<string, unknown>> {
  const process = await container!.exec({ Cmd: ['bun', '-e', source, ...args], AttachStdout: true, AttachStderr: true })
  const stream = await process.start({ hijack: true, stdin: false })
  const timeout = setTimeout(() => stream.destroy(new Error('Fixture inspection exceeded its time limit.')), policy.handoff.timeoutMs)
  const chunks: Uint8Array[] = []; let size = 0
  try {
    for await (const chunk of stream) { size += chunk.length; if (size > maximumOutput) throw new Error('Fixture inspection exceeded its output limit.'); chunks.push(chunk) }
    assert((await process.inspect()).ExitCode === 0, 'The isolated container inspection failed.')
    return JSON.parse(decodeDockerOutput(Buffer.concat(chunks)))
  } finally { clearTimeout(timeout); stream.destroy() }
}
async function poll<T>(operation: () => Promise<T | null>, message: string): Promise<T> {
  const deadline = Date.now() + policy.handoff.timeoutMs
  do {
    const result = await operation()
    if (result !== null) return result
    await new Promise((done) => setTimeout(done, policy.handoff.pollMs))
  } while (Date.now() < deadline)
  throw new Error(message)
}
async function waiting() {
  return poll(async () => {
    const probe = await runWeightroomAdapter(container!, 'probe', policy, AbortSignal.timeout(policy.handoff.timeoutMs)) as { ready: boolean; session: string | null }
    return probe.ready && probe.session ? probe.session : null
  }, 'The real entrypoint never exposed its private waiting session.')
}
async function health() {
  return execJson('try { const response = await fetch("http://127.0.0.1:8793/api/health", {signal:AbortSignal.timeout(500)}); console.log(JSON.stringify(await response.json())) } catch { console.log(JSON.stringify({ok:false})) }')
}
async function receive(bytes: Uint8Array) {
  try { return await runWeightroomAdapter(container!, 'receive', policy, AbortSignal.timeout(policy.handoff.timeoutMs), bytes) as { accepted: boolean } }
  finally { bytes.fill(0) }
}
async function ready(sources: typeof credentials) {
  const result = await poll(async () => { const value = await health(); return value.ok ? value : null }, 'The fixture vendor never became ready after the handoff.')
  const keys = result.keys as { hf: boolean; civitai: boolean }, digests = result.digests as { hf: string; civitai: string }
  assert(keys.hf && keys.civitai && result.aliasesCleared && result.consumed, 'The vendor did not receive clean transient credentials or consume its bootstrap files.')
  assert(digests.hf === await digest(sources.hf) && digests.civitai === await digest(sources.civitai), 'The delivered credential bytes changed in Docker exec transport.')
  const probe = await runWeightroomAdapter(container!, 'probe', policy, AbortSignal.timeout(policy.handoff.timeoutMs)) as { ready: boolean; session: string | null }
  assert(!probe.ready && probe.session === null, 'Consumed handoffs must stop advertising an accepting session.')
}

try {
  await writeFile(policyPath, JSON.stringify(policy), { encoding: 'utf8', mode: 0o644 })
  await mkdir(libraryState, { mode: 0o755 })
  container = await docker.createContainer({ Image: image, name, User: `${vendorUid}:${vendorGid}`, Entrypoint: ['bun'], Cmd: ['run', '/opt/aistudio/adapters/weightroom/entrypoint.ts'],
    Env: ['HF_TOKEN=', 'CIVITAI_API_KEY=', 'HUGGING_FACE_HUB_TOKEN=must-clear-fixture-alias', 'CIVITAI_TOKEN=must-clear-fixture-alias'], Labels: { 'io.aistudio.test': 'weightroom-handoff' },
    HostConfig: { NetworkMode: 'none', ReadonlyRootfs: true, CapDrop: ['ALL'], SecurityOpt: ['no-new-privileges:true'], Init: true, RestartPolicy: { Name: 'no' },
      Tmpfs: { '/run/aistudio': `rw,nosuid,nodev,noexec,mode=0700,uid=${vendorUid},gid=${vendorGid}`, '/tmp': 'rw,nosuid,nodev,noexec,mode=1777' },
      Mounts: [
        { Type: 'bind', Source: resolve(root, 'adapters/weightroom'), Target: '/opt/aistudio/adapters/weightroom', ReadOnly: true },
        { Type: 'bind', Source: resolve(root, 'contracts/weightroom.ts'), Target: '/opt/aistudio/contracts/weightroom.ts', ReadOnly: true },
        { Type: 'bind', Source: policyPath, Target: '/config/aistudio/weightroom.json', ReadOnly: true },
        { Type: 'bind', Source: resolve(fixtures, 'vendor.ts'), Target: '/fixture/vendor.ts', ReadOnly: true },
        { Type: 'bind', Source: libraryState, Target: '/weightroom/state' },
      ],
    },
  })
  await container.start()
  const first = await waiting()
  assert(!(await health()).ok, 'The vendor must not start before receiving the unlocked configuration.')
  const marker = await execJson('const { lstat } = await import("node:fs/promises"); const stat=await lstat("/run/aistudio/waiting"); console.log(JSON.stringify({regular:stat.isFile(),mode:stat.mode & 0o777,uid:stat.uid}));')
  assert(marker.regular && marker.mode === 0o600 && marker.uid === vendorUid, 'Waiting metadata must stay private and owned by the vendor service account.')
  const tokenBytes = new TextEncoder().encode(brokerToken)
  const tokenArchive = await archiveFile('api.token', tokenBytes, vendorUid, vendorGid, policy.token.archiveBytes)
  tokenBytes.fill(0)
  try { await container.putArchive(Buffer.from(tokenArchive.buffer, tokenArchive.byteOffset, tokenArchive.byteLength), { path: '/weightroom/state', copyUIDGID: true }) }
  finally { tokenArchive.fill(0) }
  const tokenStat = await execJson('const { lstat } = await import("node:fs/promises"); const stat=await lstat("/weightroom/state/api.token"); console.log(JSON.stringify({regular:stat.isFile(),mode:stat.mode & 0o777,uid:stat.uid}));')
  assert(tokenStat.regular && tokenStat.mode === 0o600 && tokenStat.uid === vendorUid && vendorUid !== callerUid, 'The broker fixture token must be private and belong to a different service account.')
  const archivedToken = await container.getArchive({ path: policy.token.path })
  const receivedToken = await readArchivedFile(archivedToken as unknown as AsyncIterable<Uint8Array>, 'api.token', policy.token.maxBytes, policy.token.archiveBytes)
  try { assert(await digest(new TextDecoder().decode(receivedToken)) === await digest(brokerToken), 'The real bind-mounted token archive did not preserve the synthetic token.') }
  finally { receivedToken.fill(0) }
  await rejects(() => receive(payload(crypto.randomUUID())), 'A different boot session must not be accepted.')
  await rejects(() => receive(new TextEncoder().encode('{"invalid":true}')), 'Malformed handoffs must not be accepted.')
  await rejects(() => receive(new TextEncoder().encode('x'.repeat(policy.handoff.maxBytes + 1))), 'Oversized handoffs must be rejected before delivery.')
  assert(await waiting() === first && !(await health()).ok, 'Rejected handoffs cannot change the waiting session or launch the vendor.')
  assert((await receive(payload(first))).accepted, 'The valid handoff was not acknowledged.')
  await ready(credentials)
  await rejects(() => receive(payload(first)), 'A consumed handoff session must not accept another payload.')

  await container.restart({ t: 2 })
  const second = await waiting()
  assert(second !== first && !(await health()).ok, 'Restart must issue a new session and wait without inherited credentials.')
  await rejects(() => receive(payload(first)), 'A previous container boot session must not authorize the restarted vendor.')
  // The coordinator owns operation deadlines; idle entrypoints do not loop/restart while locked.
  await new Promise((done) => setTimeout(done, policy.handoff.timeoutMs + policy.handoff.pollMs))
  assert((await container.inspect()).State.Running && await waiting() === second, 'Waiting for unlock must remain stable beyond the coordinator request deadline.')
  assert((await receive(payload(second, replacement))).accepted, 'Fresh credentials were not accepted after restart.')
  await ready(replacement)

  await container.restart({ t: 2 })
  const third = await waiting()
  await execJson('const { writeFile } = await import("node:fs/promises"); await writeFile("/run/aistudio/bootstrap.json", "invalid fixture", { encoding: "utf8", mode:0o600 }); console.log("{}");')
  await poll(async () => { const state = (await container!.inspect()).State; return !state.Running ? state : null }, 'Invalid private bootstrap content must fail without starting the vendor.')
  assert((await container.inspect()).State.ExitCode !== 0, 'Invalid bootstrap content must produce a failure exit.')
  await container.start()
  const recovered = await waiting()
  assert(recovered !== third, 'Recovery must invalidate the failed bootstrap session.')
  assert((await receive(payload(recovered))).accepted, 'A clean retry after bootstrap failure must accept fresh configuration.')
  await ready(credentials)
  const inspection = await container.inspect()
  const logs = await container.logs({ stdout: true, stderr: true })
  const recorded = JSON.stringify(inspection.Config) + Buffer.from(logs as unknown as Uint8Array).toString('utf8')
  assert(!privateValues.some((value) => recorded.includes(value)), 'Credentials must never enter Docker Config.Env, command arguments or logs.')
  assert(!inspection.HostConfig.PortBindings || Object.keys(inspection.HostConfig.PortBindings).length === 0, 'The handoff fixture must not publish a host port.')
  console.log('Real Docker handoff passed: private waiting, bounded delivery, consumption, clean readiness, restart isolation, failure recovery, cross-account bind-token broker and credential non-disclosure.')
} finally {
  if (container) await container.remove({ force: true }).catch(() => {})
  await rm(temporary, { recursive: true, force: true })
}
