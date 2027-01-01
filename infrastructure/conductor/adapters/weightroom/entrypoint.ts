import { lstat, readFile, rm } from 'node:fs/promises'
import { publishBootstrapFile } from './bootstrap.ts'
import { parseWeightroomHandoff, parseWeightroomPolicy } from '../../contracts/weightroom.ts'

/** AIStudio owns credential delivery; the vendor service remains unchanged. */
export async function runWeightroom(policyFile = '/config/aistudio/weightroom.json') {
  const policy = parseWeightroomPolicy(JSON.parse(await readFile(policyFile, 'utf8')))
  const directory = policy.handoff.directory
  const file = `${directory}/${policy.handoff.file}`
  const waiting = `${directory}/${policy.handoff.waiting}`
  const session = crypto.randomUUID()
  await publishBootstrapFile(waiting, new TextEncoder().encode(JSON.stringify({ version: 1, session })))
  let bytes: Uint8Array | null = null
  while (!bytes) {
    try {
      const stat = await lstat(file)
      if (!stat.isFile() || stat.isSymbolicLink() || stat.size > policy.handoff.maxBytes || (stat.mode !== null && (stat.mode & 0o077) !== 0)) throw new Error('Invalid private model library bootstrap file.')
      bytes = new Uint8Array(await readFile(file))
      await rm(file, { force: true })
    } catch (error) {
      if ((error as NodeJS.ErrnoException)?.code !== 'ENOENT') throw new Error('The private model library bootstrap could not be read.')
      await new Promise((resolve) => setTimeout(resolve, policy.handoff.pollMs))
    }
  }
  let handoff
  try { handoff = parseWeightroomHandoff(JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes))) }
  catch { throw new Error('The private model library bootstrap is invalid.') }
  finally { bytes.fill(0) }
  if (handoff.session !== session) throw new Error('The model library restarted during startup. Retry the operation.')
  const env: Record<string, string> = {}
  for (const [k, v] of Object.entries(process.env)) if (v !== undefined) env[k] = v
  for (const name of policy.vendor.clearEnvironment) delete env[name]
  for (const [source, name] of Object.entries(policy.vendor.sourceEnvironment)) env[name] = handoff.sources[source as 'hf' | 'civitai'] ?? ''
  await rm(waiting, { force: true })
  const child = Bun.spawn(policy.vendor.command, { cwd: policy.vendor.cwd, env, stdin: 'ignore', stdout: 'inherit', stderr: 'inherit' })
  for (const name of policy.vendor.clearEnvironment) delete env[name]
  handoff.sources.hf = null
  handoff.sources.civitai = null
  const handlers = (['SIGTERM', 'SIGINT'] as const).map((signal) => {
    const handler = () => { try { child.kill(signal) } catch { /* child already exited */ } }
    process.on(signal, handler)
    return { signal, handler }
  })
  try { return await child.exited } finally { for (const { signal, handler } of handlers) process.off(signal, handler) }
}

if (import.meta.main) {
  try { process.exit(await runWeightroom()) } catch (error) {
    console.error(error instanceof Error ? error.message : 'Model library startup failed.')
    process.exit(1)
  }
}
