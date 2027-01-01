import { readFile } from 'node:fs/promises'
import { PassThrough } from 'node:stream'
import type Docker from 'dockerode'
import type { EngineJobPayload, JobProgress } from '../../contracts/jobs.ts'
import type { JobExecutionOutcome, PreviewFrame } from '../../contracts/plugins.ts'
import { freeWorker } from './comfy.ts'

/**
 * Engine jobs (infrastructure/engines): one run of a one-shot container with its upstream's own environment. The app writes
 * `<jobs root>/<folder>/in` and reads `<folder>/out`; the container sees that folder as `/job` and the model view read-only as
 * `/models`. It says how it is doing on stdout, one `@@{json}` line at a time ({ stage, value, max } and { preview: "out/x.jpg" });
 * every other line is its log. When it exits its card is completely free, which is what lets engines with 20 GB models take turns.
 * The pool (pool.ts) has already given the job its card and stopped new work there; the ComfyUI workers on it let go of their models first.
 */

/** What Conductor's own deployment says about where things are on the Docker host. */
export type EngineRuntime = {
  docker: Docker
  /** Host paths of the jobs root and the model view, as bind sources for the daemon. */
  paths: () => Promise<{ jobs: string; models: string }>
  /** The jobs root as Conductor reads it (previews). */
  jobsRoot: string
  /** The account the containers run as, so what they write belongs to the user. */
  user: string
  /** The stack's network, for a live engine the gateway routes to. */
  network: string
}

let runtime: EngineRuntime | null = null

export function setEngineRuntime(next: EngineRuntime | null) {
  runtime = next
}

/** The engine refused or failed the work (not a transport fault): not retryable, the message is the tool's own last words. */
export class EngineRejectedError extends Error {}

const TIMING = { killSeconds: 2, previewMs: 500, pollMs: 500 }
const LOG_LINES = 30

const imageOf = (engine: string) => `aistudio-engine-${engine}:local`
const nameOf = (jobId: string) => `aistudio-engine-job-${jobId.replace(/[^A-Za-z0-9_.-]/g, '-')}`.slice(0, 200)

function env(payload: EngineJobPayload, card: { id: string } | null): string[] {
  // the account has no passwd entry in the images, and code that asks who it is (torch's compile cache) asks these first
  // /cache lasts between jobs of this engine on this card: compiled kernels, tuning, TensorRT engines (a job's own scratch is /tmp)
  const shared = ['HF_HUB_OFFLINE=1', 'TRANSFORMERS_OFFLINE=1', 'PYTHONUNBUFFERED=1', 'PYTHONDONTWRITEBYTECODE=1', `ENGINE_TOOL=${payload.tool}`, 'ENGINE_CACHE=/cache', 'HOME=/cache/home', 'XDG_CACHE_HOME=/cache/xdg', 'TRITON_CACHE_DIR=/cache/triton', 'TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor', 'WARP_CACHE_PATH=/cache/warp', 'USER=aistudio', 'LOGNAME=aistudio']
  return card
    ? [...shared, `NVIDIA_VISIBLE_DEVICES=${card.id}`, 'CUDA_VISIBLE_DEVICES=0', 'CUDA_DEVICE_ORDER=PCI_BUS_ID', 'NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,video', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True']
    : [...shared, 'NVIDIA_VISIBLE_DEVICES=void']
}

/** The labels that put a live engine behind the gateway at `/<route>`. */
function liveLabels(payload: EngineJobPayload): Record<string, string> {
  if (!payload.live) return {}
  const name = `aistudio-engine-${payload.live.route}`
  return {
    'traefik.enable': 'true',
    [`traefik.http.routers.${name}.rule`]: `PathPrefix(\`/engine/${payload.live.route}\`)`,
    [`traefik.http.routers.${name}.entrypoints`]: 'web',
    [`traefik.http.routers.${name}.priority`]: '10',
    [`traefik.http.routers.${name}.middlewares`]: `${name}-strip`,
    [`traefik.http.middlewares.${name}-strip.stripprefix.prefixes`]: `/engine/${payload.live.route}`,
    [`traefik.http.services.${name}.loadbalancer.server.port`]: String(payload.live.port),
  }
}

/** Reads a stream line by line. */
function lines(onLine: (line: string) => void) {
  const stream = new PassThrough()
  let held = ''
  stream.on('data', (chunk: Uint8Array) => {
    held += new TextDecoder().decode(chunk)
    const parts = held.split(/\r?\n|\r/)
    held = parts.pop() ?? ''
    for (const line of parts) onLine(line)
  })
  stream.on('end', () => { if (held) onLine(held) })
  return stream
}

const mimeOf = (path: string): PreviewFrame['mime'] => (path.endsWith('.png') ? 'image/png' : 'image/jpeg')

function base64(bytes: Uint8Array): string {
  let binary = ''
  for (let at = 0; at < bytes.length; at += 32768) binary += String.fromCharCode(...bytes.subarray(at, at + 32768))
  return btoa(binary)
}

export async function executeEngineJob(input: {
  jobId: string
  payload: EngineJobPayload
  card: { id: string; free: string[] } | null
  signal: AbortSignal
  onPromptId?: (id: string) => void
  onProgress?: (progress: JobProgress) => void
  onPreview?: (frame: PreviewFrame) => void
}): Promise<JobExecutionOutcome> {
  if (!runtime) throw new Error('This Conductor cannot run engines: it has no Docker runtime.')
  const { payload, signal } = input
  const { docker, jobsRoot, user, network } = runtime
  signal.throwIfAborted()
  input.onProgress?.({ stage: payload.label ?? 'Starting', value: 0, max: 1, queued: false })
  // what the ComfyUI workers on this card still hold leaves first; best effort, as a worker that is down holds nothing
  if (input.card?.free.length) await Promise.all(input.card.free.map((url) => freeWorker(url, signal)))
  signal.throwIfAborted()
  const { jobs, models } = await runtime.paths()
  const name = nameOf(input.jobId)
  // the name can still be held for a moment by a removal under way
  const clear = () => docker.getContainer(name).remove({ force: true }).catch(() => {})
  await clear()
  const options = (): Docker.ContainerCreateOptions => ({
      name, Image: imageOf(payload.engine), Cmd: [payload.tool], User: user, Env: env(payload, input.card),
      Labels: { 'io.aistudio.engine': payload.engine, 'io.aistudio.job': input.jobId, ...liveLabels(payload) },
      AttachStdout: true, AttachStderr: true, Tty: false,
      HostConfig: {
        // the app made the cache folder with the job's: Conductor reads the repository only
        Binds: [`${jobs}/${payload.folder}:/job`, `${models}:/models:ro`, `${jobs.replace(/\/jobs$/, '')}/cache/${payload.engine}-${payload.card}:/cache`],
        ...input.card && { Runtime: 'nvidia' },
        ShmSize: 16 * 1024 ** 3,
        Init: true,
        // engines read their weights from /models and never reach out; a live one serves on the stack's network
        NetworkMode: payload.live ? network : 'none',
        Tmpfs: { '/tmp': 'exec,mode=1777' },
      },
  })
  let container: Docker.Container
  for (let tries = 0; ; tries++) {
    try {
      container = await docker.createContainer(options())
      break
    } catch (error) {
      const status = (error as { statusCode?: number }).statusCode
      if (status === 404) throw new EngineRejectedError(`The ${payload.engine} engine is not built yet.`)
      if (status !== 409 || tries >= 5) throw new EngineRejectedError(`The ${payload.engine} engine could not start: ${error instanceof Error ? error.message : String(error)}`)
      await new Promise((resolve) => setTimeout(resolve, 2000))
      await clear()
    }
  }
  input.onPromptId?.(name)
  const log: string[] = []
  let lastPreview = 0
  const onLine = (line: string) => {
    if (!line.startsWith('@@')) {
      if (line.trim()) { log.push(line); if (log.length > LOG_LINES) log.shift() }
      return
    }
    try {
      const said = JSON.parse(line.slice(2)) as { stage?: string; value?: number; max?: number; preview?: string }
      if (said.stage !== undefined) input.onProgress?.({ stage: said.stage, value: said.value ?? 0, max: said.max ?? 1, queued: false })
      if (said.preview && Date.now() - lastPreview >= TIMING.previewMs) {
        lastPreview = Date.now()
        const path = `${jobsRoot}/${payload.folder}/${said.preview.replace(/^\/job\//, '')}`
        readFile(path).then((bytes) => input.onPreview?.({ at: Date.now(), mime: mimeOf(path), data: base64(bytes) })).catch(() => {})
      }
    } catch { /* not ours: a log line that happens to start the same way */ }
  }
  const stdout = lines(onLine)
  const stderr = lines(onLine)
  const stop = () => { void container.kill({ signal: 'SIGKILL' }).catch(() => {}) }
  signal.addEventListener('abort', stop, { once: true })
  try {
    const stream = await container.attach({ stream: true, stdout: true, stderr: true })
    docker.modem.demuxStream(stream, stdout, stderr)
    await container.start()
    // polled: a long-held `wait` request through the Docker socket can be left hanging, and then the job never ends
    let code: number
    for (;;) {
      const state = (await container.inspect()).State
      if (!state.Running && state.Status !== 'created') { code = state.ExitCode; break }
      await new Promise((resolve) => setTimeout(resolve, TIMING.pollMs))
    }
    // what it said last reaches the log before the verdict
    await new Promise((resolve) => setTimeout(resolve, TIMING.pollMs))
    stdout.end()
    stderr.end()
    signal.throwIfAborted()
    if (code !== 0) throw new EngineRejectedError(log.slice(-12).join('\n').slice(-2000) || `The ${payload.engine} engine exited with code ${code}.`)
    return { bytes: new Uint8Array() }
  } catch (error) {
    if (signal.aborted || error instanceof EngineRejectedError) throw error
    // one run only: this job is not submitted again for what went wrong around the container
    throw new EngineRejectedError(`The ${payload.engine} engine failed: ${error instanceof Error ? error.message : String(error)}`)
  } finally {
    signal.removeEventListener('abort', stop)
    await container.remove({ force: true }).catch(() => {})
  }
}

/** Stops a running engine job by its container (the handle `onPromptId` reported). */
export async function cancelEngineJob(handle: string): Promise<void> {
  if (!runtime) return
  await runtime.docker.getContainer(handle).kill({ signal: 'SIGKILL' }).catch(() => {})
}
