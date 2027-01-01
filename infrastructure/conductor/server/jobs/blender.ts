import type { BlenderJobPayload } from '../../../blender/contracts/api.ts'
import type { JobProgress } from '../../contracts/jobs.ts'
import type { JobExecutionOutcome, JobExecutionOutput } from '../../contracts/plugins.ts'

/**
 * The Blender set service (infrastructure/blender): submit one job (the payload's tool, `render_set` when it names none, or
 * `render_shot`, or any other tool with its own arguments), follow it by polling, fetch every file it lists (PNG plates and stills,
 * MP4 videos, the camera JSON) with its mime. A tool with its own arguments also gets its JSON answer back, as `result.json`.
 * The service is deterministic and CPU-bound, so it has its own lane and never competes with ComfyUI for a card. A failed
 * render is the service rejecting the work; an unreachable service is retryable. Cancellation reaches the service's own job.
 */

const TIMING = { submitMs: 15_000, requestMs: 15_000, pollMs: 300, unreachableMax: 60 }

export class BlenderRejectedError extends Error {}

const base = (url: string) => url.replace(/\/+$/, '')

type BlenderFileEntry = string | { name: string; mime?: string; size?: number }
type BlenderJob = { id: string; state: 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled'; progress: number; message: string; result?: { files?: BlenderFileEntry[]; [key: string]: unknown }; error?: { message?: string } | null }

const mimeFor = (name: string): string => {
  const lower = name.toLowerCase()
  if (lower.endsWith('.png')) return 'image/png'
  if (lower.endsWith('.json')) return 'application/json'
  if (lower.endsWith('.mp4')) return 'video/mp4'
  if (lower.endsWith('.glb')) return 'model/gltf-binary'
  if (lower.endsWith('.blend')) return 'application/x-blender'
  return 'application/octet-stream'
}

/** The JSON answer of a tool submitted with its own arguments, returned beside its files. */
export const BLENDER_RESULT_FILE = 'result.json'

function sleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((done, fail) => {
    const abort = () => { clearTimeout(timer); fail(signal.reason) }
    const timer = setTimeout(() => { signal.removeEventListener('abort', abort); done() }, ms)
    signal.addEventListener('abort', abort, { once: true })
    if (signal.aborted) abort()
  })
}

async function request(url: string, init: RequestInit & { timeoutMs?: number } = {}): Promise<Response> {
  const { timeoutMs = TIMING.requestMs, signal, ...rest } = init
  const timeout = AbortSignal.timeout(timeoutMs)
  return await fetch(url, { ...rest, signal: signal ? AbortSignal.any([signal, timeout]) : timeout })
}

async function readJob(root: string, id: string, signal: AbortSignal): Promise<BlenderJob> {
  const response = await request(`${root}/jobs/${encodeURIComponent(id)}`, { signal })
  if (!response.ok) throw new Error(`The Blender service answered ${response.status}.`)
  return await response.json() as BlenderJob
}

export async function cancelBlenderJob(blenderUrl: string, id: string): Promise<void> {
  await request(`${base(blenderUrl)}/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: '{}' }).catch(() => {})
}

export async function executeBlenderJob(input: {
  payload: BlenderJobPayload
  signal: AbortSignal
  onPromptId?: (id: string) => void
  onProgress?: (progress: JobProgress) => void
}): Promise<JobExecutionOutcome> {
  const { payload, signal } = input
  if (payload.kind !== 'blender') throw new Error('blender lane received a non-blender payload.')
  const root = base(payload.blenderUrl)
  signal.throwIfAborted()
  const submitted = await request(`${root}/jobs`, {
    method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ tool: payload.tool ?? 'render_set', arguments: 'arguments' in payload ? payload.arguments : { spec: payload.spec } }), timeoutMs: TIMING.submitMs, signal,
  })
  const body = await submitted.json().catch(() => null) as BlenderJob | null
  if (!submitted.ok || !body || typeof body.id !== 'string') {
    if (submitted.status >= 400 && submitted.status < 500 && ![408, 429].includes(submitted.status)) throw new BlenderRejectedError(body?.error?.message ?? `The Blender service refused the set (${submitted.status}).`)
    throw new Error(`The Blender service did not accept the job (${submitted.status}).`)
  }
  const id = body.id
  input.onPromptId?.(id)
  // Conductor cancels by engine.cancel as well; a direct caller's abort reaches the service too.
  const onAbort = () => { void cancelBlenderJob(payload.blenderUrl, id) }
  signal.addEventListener('abort', onAbort, { once: true })
  let last = ''
  let failures = 0
  let job = body
  while (job.state === 'queued' || job.state === 'running') {
    signal.throwIfAborted()
    const progress: JobProgress = { stage: job.message || 'Rendering the set', value: Math.round((job.progress ?? 0) * 100), max: 100, queued: job.state === 'queued' }
    const key = JSON.stringify(progress)
    if (key !== last) { last = key; input.onProgress?.(progress) }
    await sleep(TIMING.pollMs, signal)
    try {
      job = await readJob(root, id, signal)
      failures = 0
    } catch (error) {
      signal.throwIfAborted()
      if (++failures >= TIMING.unreachableMax) throw new Error('The Blender service is unreachable.')
    }
  }
  signal.removeEventListener('abort', onAbort)
  if (job.state === 'failed') throw new BlenderRejectedError(job.error?.message || 'The set render failed.')
  if (job.state === 'cancelled') throw new BlenderRejectedError('The set render was cancelled.')
  const files = job.result?.files ?? []
  const outputs: JobExecutionOutput[] = []
  for (const file of files) {
    const rawName = typeof file === 'string' ? file : file?.name
    if (typeof rawName !== 'string' || !rawName) continue
    const name = rawName.replace(/^\/+/, '')
    const response = await request(`${root}/jobs/${encodeURIComponent(id)}/files/${name}`, { signal })
    if (!response.ok) throw new Error(`The Blender service could not return ${name} (${response.status}).`)
    const bytes = new Uint8Array(await response.arrayBuffer())
    const mime = (typeof file === 'object' && file !== null && typeof file.mime === 'string' ? file.mime : null) ?? mimeFor(name)
    const size = (typeof file === 'object' && file !== null && typeof file.size === 'number' ? file.size : null) ?? bytes.byteLength
    outputs.push({ file: { filename: name.split('/').pop() ?? name, subfolder: '', type: 'blender', size }, mime, bytes })
  }
  if ('arguments' in payload) {
    const bytes = new TextEncoder().encode(JSON.stringify(job.result ?? {}))
    outputs.push({ file: { filename: BLENDER_RESULT_FILE, subfolder: '', type: 'blender', size: bytes.length }, mime: 'application/json', bytes })
  }
  return { bytes: outputs[0]?.bytes ?? new Uint8Array(), outputs }
}
