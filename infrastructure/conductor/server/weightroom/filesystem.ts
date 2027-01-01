import type Docker from 'dockerode'
import { posix } from 'node:path'
import type { WeightroomRuntimePolicy } from '../../contracts/weightroom.ts'
import { decodeDockerOutput } from '../control/output.ts'

const CHECK = `
const { lstat, mkdir, readdir, readFile, rm, writeFile } = await import('node:fs/promises');
const [leaf, rawLimit, marker, markerBytes] = process.argv.slice(1);
const path = leaf ? '/parent/' + leaf : '/library';
let created = false;
let reason = 'unreadable';
try {
  let stat;
  try { stat = await lstat(path) } catch (error) {
    if (error?.code !== 'ENOENT' || !leaf) throw error;
    await mkdir(path, { mode: 0o700 }); created = true; stat = await lstat(path);
  }
  reason = 'not-directory';
  if (!stat.isDirectory() || stat.isSymbolicLink()) throw new Error(reason);
  const names = new Set();
  reason = 'unrecognized-directory';
  for (const name of await readdir(path)) { names.add(name); if (names.size > Number(rawLimit)) throw new Error(reason) }
  let existingLibrary = false;
  if (names.has(marker)) {
    const item = await lstat(path + '/' + marker);
    reason = 'marker-too-large';
    if (item.isFile() && !item.isSymbolicLink() && item.size > Number(markerBytes)) throw new Error(reason);
    if (item.isFile() && !item.isSymbolicLink()) {
      reason = 'marker-invalid';
      const config = JSON.parse(await readFile(path + '/' + marker, 'utf8'));
      existingLibrary = config.schema === 1 && typeof config.id === 'string' && config.views && typeof config.views === 'object';
    }
  }
  reason = 'unrecognized-directory';
  if (names.size && !existingLibrary) throw new Error(reason);
  reason = 'not-writable';
  const test = path + '/.aistudio-write-check-' + crypto.randomUUID();
  try { await writeFile(test, new Uint8Array(), { flag: 'wx', mode: 0o600 }) } finally { await rm(test, { force: true }).catch(() => {}) }
  console.log(JSON.stringify({ ok: true, created, existingLibrary }));
} catch { console.log(JSON.stringify({ ok: false, created, reason })); process.exit(1) }
`

/** The plain reason a library folder check failed (the probe's `reason`); contents and ownership are never changed. */
export function libraryCheckMessage(reason: string | undefined, policy: WeightroomRuntimePolicy): string {
  const unchanged = 'Existing contents and ownership were not changed.'
  switch (reason) {
    case 'marker-too-large': return `The library's ${policy.filesystem.libraryMarker} is larger than ${policy.filesystem.libraryMarkerBytes} bytes, so it is not read as a Weightroom library. ${unchanged}`
    case 'marker-invalid': return `The library's ${policy.filesystem.libraryMarker} could not be read as a Weightroom library. ${unchanged}`
    case 'not-directory': return `The library location is not a folder. ${unchanged}`
    case 'not-writable': return `The model library's service account cannot write in the library folder. ${unchanged}`
    default: return `Choose an empty writable directory or an existing Weightroom library. ${unchanged}`
  }
}

/** Uses the daemon's filesystem and the configured service account; never relocates or chowns data. */
export async function verifyLibraryDirectory(docker: Docker, source: string, user: string, policy: WeightroomRuntimePolicy, signal: AbortSignal, image: string): Promise<{ created: boolean; existingLibrary: boolean }> {
  async function run(parent: boolean) {
    signal.throwIfAborted()
    let container: Docker.Container | null = null
    let timer: ReturnType<typeof setTimeout> | undefined
    let removeAbort = () => {}
    try {
      container = await docker.createContainer({ Image: image, User: user, Entrypoint: ['bun'], Cmd: ['-e', CHECK, parent ? posix.basename(source) : '', String(policy.filesystem.directoryEntries), policy.filesystem.libraryMarker, String(policy.filesystem.libraryMarkerBytes)], AttachStdout: true, AttachStderr: true,
        Labels: { 'io.aistudio.utility': 'library-directory' }, HostConfig: { NetworkMode: 'none', ReadonlyRootfs: true, CapDrop: ['ALL'], SecurityOpt: ['no-new-privileges:true'], Mounts: [{ Type: 'bind', Source: parent ? posix.dirname(source) : source, Target: parent ? '/parent' : '/library' }] },
      })
      signal.throwIfAborted()
      await container.start()
      const stopped = new Promise<never>((_resolve, reject) => {
        const abort = () => reject(new Error('Model library directory validation was cancelled.'))
        signal.addEventListener('abort', abort, { once: true })
        removeAbort = () => signal.removeEventListener('abort', abort)
        timer = setTimeout(() => reject(new Error('Model library directory validation timed out.')), policy.filesystem.timeoutMs)
      })
      const ended = await Promise.race([container.wait(), stopped])
      signal.throwIfAborted()
      const log = new Uint8Array(await container.logs({ stdout: true, stderr: true }) as Uint8Array)
      if (log.byteLength > policy.filesystem.maxOutputBytes) throw new Error('Invalid directory probe response.')
      const result = JSON.parse(decodeDockerOutput(log)) as { ok?: boolean; created?: boolean; existingLibrary?: boolean; reason?: string }
      if (ended.StatusCode !== 0 || result.ok !== true) throw new Error(libraryCheckMessage(result.reason, policy))
      return { created: Boolean(result.created), existingLibrary: Boolean(result.existingLibrary) }
    } finally {
      clearTimeout(timer); removeAbort()
      if (container) await container.remove({ force: true }).catch(() => {})
    }
  }
  try { return await run(false) } catch (error) {
    signal.throwIfAborted()
    // Only a failed bind admission may try creating the chosen leaf in an existing parent.
    if (![400, 404, 500].includes((error as { statusCode?: number }).statusCode ?? 0)) throw error
    try { return await run(true) } catch { throw new Error('The selected library directory cannot be used by the configured service account. Create a writable parent directory and retry; existing ownership is never changed.') }
  }
}

/** Empty libraries still need the declared view directories before read-only consumers can mount them. */
export async function prepareLibraryViews(container: Docker.Container, paths: readonly string[], maximum: number, signal: AbortSignal): Promise<void> {
  const source = `
const { lstat, mkdir } = await import('node:fs/promises');
for (const relative of JSON.parse(process.argv[1])) {
  let path = '/weightroom';
  for (const part of relative.split('/').filter(Boolean)) {
    if (part === '.' || part === '..' || part.includes('\\\\')) throw new Error('Invalid view path');
    path += '/' + part;
    try { const item = await lstat(path); if (!item.isDirectory() || item.isSymbolicLink()) throw new Error('Invalid view directory') }
    catch (error) { if (error?.code !== 'ENOENT') throw error; await mkdir(path) }
  }
}
`
  signal.throwIfAborted()
  const process = await container.exec({ Cmd: ['bun', '-e', source, JSON.stringify([...new Set(paths)])], AttachStdout: true, AttachStderr: true })
  const stream = await process.start({ hijack: true, stdin: false })
  const close = () => stream.destroy()
  signal.addEventListener('abort', close, { once: true })
  try {
    let size = 0
    for await (const chunk of stream) { size += chunk.length; if (size > maximum) { stream.destroy(); throw new Error('The model library view initialization response exceeds its limit.') } }
    signal.throwIfAborted()
    if ((await process.inspect()).ExitCode !== 0) throw new Error('The model library view directories are not writable by its service account. Existing paths and ownership were preserved.')
  } finally { signal.removeEventListener('abort', close) }
}
