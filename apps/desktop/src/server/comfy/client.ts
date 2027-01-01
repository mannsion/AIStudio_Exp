import type { WorkflowGraph, WorkflowImage } from './workflows'
import { aiProxyConfig } from '../ai-proxy/client'
import type { ComfyOutputType, ComfyWorker, JobLane, JobOutputItem, JobWorkerView } from '../../../../../infrastructure/conductor/contracts/jobs'
import { serviceEndpoint } from '../services/connections'
import { ensureServiceRunning } from '../services/ensure'
import { logLinesOf } from '../../lib/h3/readback'
import { reportModelUse } from '../weightroom/usage'

/**
 * Thin HTTP client for the ComfyUI jobs Conductor now owns
 * (infrastructure/conductor/server/jobs/). Conductor submits the prompt
 * (UUID assigned before a single POST, never resubmitted), monitors with no
 * deadline, and downloads the single declared output; this module only talks
 * to Conductor's job routes (infrastructure/conductor/contracts/jobs.ts).
 * Workflow-template loading/compilation (`workflows.ts`, `_when`/`_otherwise`)
 * stays app-side: the app sends an already-compiled graph. The worker itself is
 * asked directly, through the gateway, only for what Conductor does not carry:
 * its memory (`freeComfyMemory`), its history and files (a workflow's further
 * outputs, `run.ts`) and its log (`workerLogLines`).
 */
export type ComfyProgress = { stage: string; value: number; max: number; queued: boolean }
/** A live preview of a running job: the image of the step it is at, `data` base64 (Conductor's `job.preview`). */
export type PreviewFrame = { at: number; mime: string; data: string }
export type JobState = 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
export type ComfyJobRecord = {
  id: string; workspaceId: string; parentId: string | null; lane: JobLane
  /** The ComfyUI container running or that ran the job (null while it waits). */
  worker: ComfyWorker | null
  state: JobState; queuedAt: number; startedAt: number | null; finishedAt: number | null
  progress: ComfyProgress | null; error: string | null; retryable: boolean; collected: boolean
  /** A done job's outputs in order; fetch each by `index` (`files` outputs have no bytes). */
  outputs?: JobOutputItem[]
}

/** The node a job collects from, and as what (see Conductor's `ComfyJobPayload.output`). */
export type ComfyOutputSpec = { node: string; kind: string; as?: ComfyOutputType; many?: boolean; nodes?: string[]; maxBytes?: number }

/** A sentinel the compiled graph carries for an image input; Conductor replaces it with the uploaded ComfyUI name after upload. */
export type UploadMarker = { __upload: string }

function base64(bytes: Uint8Array): string {
  let binary = ''
  for (const byte of bytes) binary += String.fromCharCode(byte)
  return btoa(binary)
}

export async function conductorFetch(path: string, init: RequestInit & { timeoutMs?: number } = {}): Promise<Response> {
  const { baseUrl, token } = aiProxyConfig()
  if (!token) throw new Error("Conductor has not been started yet. Start AIStudio with 'bun run up'.")
  const { timeoutMs = 20_000, signal, ...rest } = init
  const timeout = AbortSignal.timeout(timeoutMs)
  const response = await fetch(`${baseUrl}${path}`, {
    ...rest,
    signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    headers: { authorization: `Bearer ${token}`, ...(rest.headers ?? {}) },
  })
  return response
}

export async function conductorJson<T>(path: string, init: RequestInit & { timeoutMs?: number } = {}): Promise<T> {
  const response = await conductorFetch(path, init)
  if (!response.ok) {
    const body = await response.json().catch(() => null) as { error?: { message?: string } } | null
    throw new Error(body?.error?.message ?? `Conductor job request failed (${response.status}).`)
  }
  return await response.json() as T
}

/** Checks ComfyUI reachability/device directly (setup/health pages use this; it does not go through the job lane). */
export async function checkComfy(baseUrl: string, allowedDeviceTypes: string[], timeoutMs: number, signal?: AbortSignal): Promise<void> {
  let stats: { devices?: { type?: string; name?: string }[] }
  try {
    const response = await fetch(`${baseUrl}/system_stats`, { signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(timeoutMs)]) : AbortSignal.timeout(timeoutMs) })
    stats = await response.json()
  } catch {
    throw new Error(`ComfyUI is not reachable at ${baseUrl}. Start it from runtime setup (Settings › Setup and services).`)
  }
  const device = stats.devices?.[0]
  if (!device || !allowedDeviceTypes.includes(device.type ?? '')) throw new Error(`ComfyUI must use an allowed device (${allowedDeviceTypes.join(', ')}). Reported primary device: ${device ? `${device.name} (${device.type})` : 'none'}.`)
}

/**
 * Asks a ComfyUI worker to unload its models and free its memory (`POST /free`), as after a run that ran out of GPU memory
 * because another model was still loaded. ComfyUI does it between runs; best effort (a worker that is down has nothing loaded).
 * `service` is the container to free.
 */
export async function freeComfyMemory(service: 'comfyui' | 'comfyui-video'): Promise<void> {
  const base = await serviceEndpoint(service)
  await fetch(`${base}/free`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ unload_models: true, free_memory: true }), signal: AbortSignal.timeout(10_000) }).catch(() => undefined)
}

/** A file a save node listed in a prompt's history (`outputs.<node>.<kind>[]`): where it lives in the worker's folders. */
export type ComfyListedFile = { filename: string; subfolder: string; type: string }
/** One prompt of a worker's history (`GET /history`): what its save nodes listed, per node and history key. */
export type ComfyHistoryEntry = { outputs?: Record<string, Record<string, unknown>> }

/** The caller's signal with a deadline on it, or the deadline alone. */
const within = (signal: AbortSignal | undefined, ms: number) => signal ? AbortSignal.any([signal, AbortSignal.timeout(ms)]) : AbortSignal.timeout(ms)

/**
 * The last `maxItems` prompts a worker ran, as ComfyUI keeps them in memory (`GET /history?max_items=`): what each save node listed
 * under which history key. Conductor fetches a job's one declared output; a workflow's further outputs (an H3 take's latent) are found
 * here by the job's own output file (`run.ts`) and fetched with `fetchWorkerFile`.
 */
export async function workerHistory(worker: ComfyWorker, maxItems: number, signal?: AbortSignal): Promise<Record<string, ComfyHistoryEntry>> {
  const response = await fetch(`${await serviceEndpoint(worker)}/history?max_items=${maxItems}`, { signal: within(signal, 20_000) })
  if (!response.ok) throw new Error(`The engine could not list its history (${response.status}).`)
  return await response.json() as Record<string, ComfyHistoryEntry>
}

/** The files a history entry's node listed under a history key (`images`, `latents`…); empty when it listed none. */
export function listedFiles(entry: ComfyHistoryEntry | undefined, node: string, kind: string): ComfyListedFile[] {
  const files = entry?.outputs?.[node]?.[kind]
  if (!Array.isArray(files)) return []
  return files
    .filter((file): file is Partial<ComfyListedFile> & { filename: string } => !!file && typeof file === 'object' && typeof (file as { filename?: unknown }).filename === 'string')
    .map((file) => ({ filename: file.filename, subfolder: file.subfolder ?? '', type: file.type ?? 'output' }))
}

/** A file in the worker's output, temp or input folder, as a save node listed it (`GET /view`). */
export async function fetchWorkerFile(worker: ComfyWorker, file: ComfyListedFile, timeoutMs: number, signal?: AbortSignal): Promise<Uint8Array> {
  const query = new URLSearchParams({ filename: file.filename, subfolder: file.subfolder, type: file.type })
  const response = await fetch(`${await serviceEndpoint(worker)}/view?${query}`, { signal: within(signal, timeoutMs) })
  if (!response.ok) throw new Error(`The engine could not return ${file.filename} (${response.status}).`)
  return new Uint8Array(await response.arrayBuffer())
}

/**
 * The worker's recent log as ComfyUI keeps it in memory (`GET /internal/logs/raw`: its last writes to stdout and stderr, oldest
 * first), as lines without colour codes. What a run said that its job record does not carry: whether the sparse attention kernel ran
 * (`src/lib/h3/readback.ts`), read right after the run ends.
 */
export async function workerLogLines(worker: ComfyWorker, signal?: AbortSignal): Promise<string[]> {
  const response = await fetch(`${await serviceEndpoint(worker)}/internal/logs/raw`, { signal: within(signal, 10_000) })
  if (!response.ok) throw new Error(`The engine could not return its log (${response.status}).`)
  const body = await response.json() as { entries?: unknown }
  const entries = Array.isArray(body.entries) ? body.entries : []
  return logLinesOf(entries.filter((entry): entry is { m: string } => !!entry && typeof entry === 'object' && typeof (entry as { m?: unknown }).m === 'string'))
}

/**
 * Submits (or reconnects to, if `jobId` already exists) a ComfyUI job to Conductor. The lane is the kind of work; Conductor's
 * pool gives the job its card, so no address travels with it. Idempotent by `jobId`.
 */
export async function submitComfyJob(input: {
  jobId: string
  workspaceId: string
  parentId?: string | null
  /** The kind of work: `comfyui` (default; any card runs it) or `comfyui-video` (video, which runs only on the video-first card). */
  lane?: 'comfyui' | 'comfyui-video'
  /** The service made sure to run before submitting: `comfyui` (default) or `comfyui-video`. */
  service?: 'comfyui' | 'comfyui-video'
  /** Run only on this worker (Merge Exp: its merged models live in one card's RAM); also the service made sure to run. */
  worker?: 'comfyui' | 'comfyui-video'
  graph: WorkflowGraph
  images: { name: string; bytes: Uint8Array }[]
  output: ComfyOutputSpec
  labels?: Record<string, string>
}): Promise<ComfyJobRecord> {
  // the engine may be stopped (after a restart, a swap, or by hand): bring it up first rather than meet the gateway's 503
  await ensureServiceRunning(input.worker ?? input.service ?? 'comfyui')
  const record = await conductorJson<ComfyJobRecord>('/jobs', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      id: input.jobId, workspaceId: input.workspaceId, parentId: input.parentId ?? null, lane: input.lane ?? 'comfyui', ...input.worker && { worker: input.worker },
      payload: {
        kind: 'comfyui', graph: input.graph,
        images: input.images.map((image) => ({ name: image.name, data: base64(image.bytes) })),
        output: input.output, labels: input.labels,
      },
    }),
  })
  // every ComfyUI job of the app (image runs, video, Scratch takes, tools) is submitted here with its final graph: Weightroom is told which model files it loads
  try { reportModelUse(input.graph) } catch { /* never fails a submitted job */ }
  return record
}

/** The job's record, or null when Conductor has none; throws when Conductor cannot be asked. */
export async function getComfyJob(jobId: string, workspaceId: string): Promise<ComfyJobRecord | null> {
  const response = await conductorFetch(`/jobs/${encodeURIComponent(jobId)}?workspace=${encodeURIComponent(workspaceId)}`)
  if (response.status === 404) return null
  if (!response.ok) throw new Error(`Conductor job request failed (${response.status}).`)
  return await response.json() as ComfyJobRecord
}

export async function cancelComfyJob(jobId: string, workspaceId: string): Promise<void> {
  await conductorJson(`/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ workspaceId }),
  }).catch(() => {})
}

export type ComfyJobLaneView = { lane: JobLane; capacity: number; running: number; queued: number }
export type ComfyJobQueueView = { at: number; lanes: ComfyJobLaneView[]; workers: JobWorkerView[]; own: ComfyJobRecord[]; othersAhead: number }

/** This workspace's engine jobs (ComfyUI), for the AI queue window's job lane. */
export async function listComfyJobs(workspaceId: string): Promise<ComfyJobQueueView> {
  return await conductorJson<ComfyJobQueueView>(`/jobs?workspace=${encodeURIComponent(workspaceId)}`)
}

/** The finished job's output image (or, with `index`, its `index`th output; `part: 'companion'` its trace's JSON). */
export async function fetchComfyOutput(jobId: string, workspaceId: string, timeoutMs = 60_000, which: { index?: number; part?: 'companion' } = {}): Promise<Uint8Array> {
  const query = `${which.index === undefined ? '' : `&index=${which.index}`}${which.part ? `&part=${which.part}` : ''}`
  const response = await conductorFetch(`/jobs/${encodeURIComponent(jobId)}/output?workspace=${encodeURIComponent(workspaceId)}${query}`, { timeoutMs })
  if (!response.ok) throw new Error(`Conductor could not return the job's output (${response.status}).`)
  return new Uint8Array(await response.arrayBuffer())
}

const terminal = (state: JobState) => state === 'done' || state === 'failed' || state === 'cancelled'

/**
 * Follows a submitted job to a terminal state from Conductor's `job.state` events on the workspace scope
 * (no deadline). The record is read once at the start, on a terminal event and after a bus `resync` (a
 * reconnect may have missed events), so a job that finished meanwhile, or across a restart, is still seen.
 * `onPreview` gets the job's live frames (Conductor's `job.preview`) as they arrive; they are not read back.
 */
/**
 * How often a followed job's record is read again besides its events. The hub is fire and forget: a terminal `job.state` that
 * never arrives would leave the run waiting for good (a finished picture never saved), so a lost event costs at most this long.
 */
const FOLLOW_RECHECK_MS = 15_000

export async function followComfyJob(jobId: string, workspaceId: string, signal: AbortSignal, onProgress?: (progress: ComfyProgress) => void, onPreview?: (frame: PreviewFrame) => void, recheckMs = FOLLOW_RECHECK_MS): Promise<ComfyJobRecord> {
  const { subscribe } = await import('../events/bus')
  signal.throwIfAborted()
  return await new Promise<ComfyJobRecord>((resolve, reject) => {
    let settled = false
    let reading = false
    let again = false
    const settle = (finish: () => void) => {
      if (settled) return
      settled = true
      clearInterval(recheck)
      subscription.unsubscribe()
      signal.removeEventListener('abort', abort)
      finish()
    }
    const abort = () => settle(() => reject(signal.reason))
    /** `quiet`: a recheck, which never fails the run when Conductor cannot be asked (the next one asks again). */
    async function read(quiet = false) {
      if (reading) { again = true; return }
      reading = true
      try {
        do {
          again = false
          const record = await getComfyJob(jobId, workspaceId)
          if (settled) return
          if (!record) return settle(() => reject(new Error('Conductor no longer has a record of this job.')))
          if (record.progress) onProgress?.(record.progress)
          if (terminal(record.state)) return settle(() => resolve(record))
        } while (again)
      } catch (error) {
        // Conductor could not be asked: the run fails (retryable) rather than following a job it cannot see.
        if (!quiet) settle(() => reject(error))
      } finally { reading = false }
    }
    const recheck = setInterval(() => { void read(true) }, recheckMs)
    const subscription = subscribe(`workspace:${workspaceId}`, undefined, (event) => {
      if (event.topic === 'resync') { void read(); return }
      if (event.topic === 'job.preview') {
        const frame = event.payload as { jobId: string; at: number; mime: string; data: string }
        if (frame.jobId === jobId) onPreview?.({ at: frame.at, mime: frame.mime, data: frame.data })
        return
      }
      if (event.topic !== 'job.state') return
      const update = event.payload as { jobId: string; state: JobState; progress?: ComfyProgress | null }
      if (update.jobId !== jobId) return
      if (update.progress) onProgress?.(update.progress)
      if (terminal(update.state)) void read()
    })
    signal.addEventListener('abort', abort, { once: true })
    void read()
  })
}
/** Marks an image/edit workflow's single-image parameter for Conductor's upload step. */
export function uploadMarker(name: string): UploadMarker {
  return { __upload: name }
}

export function isWorkflowImage(value: unknown): value is WorkflowImage {
  return !!value && typeof value === 'object' && 'bytes' in (value as Record<string, unknown>) && (value as Record<string, unknown>).bytes instanceof Uint8Array
}
