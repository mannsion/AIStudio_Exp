import type { AnatomyJobStatus } from '../../../anatomy/contracts/api.ts'
import type { AnatomyJobPayload, JobProgress } from '../../contracts/jobs.ts'
import type { JobExecutionOutcome, JobExecutionOutput } from '../../contracts/plugins.ts'

/**
 * The anatomy worker (infrastructure/anatomy, contract in `anatomy/contracts/api.ts`): CPU geometry ops (ray-cast passes,
 * medial axis, weight solves, tissue). Conductor posts the op under the Conductor job's own id (the service is idempotent by
 * id, so a resubmission after a lost acknowledgement joins the same job), follows its SSE status and polls whenever the
 * stream is unavailable or ends early. Following has no deadline; only single requests are time-bounded. Like the media
 * service, the outputs are scratch files the service keeps: they come back as descriptors (no bytes), the app downloads them
 * and then deletes the job's files. One job at a time, on its own lane, never in a GPU lane.
 */

const TIMING = { submitMs: 15_000, requestMs: 10_000, pollMs: 1_000, unreachableMax: 30 }

/** The service refused or failed the work (not a transport fault): not retryable, message is the service's own text. */
export class AnatomyRejectedError extends Error {}

const TERMINAL = new Set<AnatomyJobStatus['state']>(['succeeded', 'failed', 'cancelled'])

const base = (url: string) => url.replace(/\/+$/, '')

async function request(url: string, init: RequestInit & { timeoutMs?: number } = {}): Promise<Response> {
  const { timeoutMs = TIMING.requestMs, signal, ...rest } = init
  const timeout = AbortSignal.timeout(timeoutMs)
  return await fetch(url, { ...rest, signal: signal ? AbortSignal.any([signal, timeout]) : timeout })
}

function errorText(body: unknown, status: number): string {
  if (body && typeof body === 'object') {
    const error = (body as Record<string, unknown>).error
    if (typeof error === 'string' && error.trim()) return error
    if (error && typeof error === 'object' && typeof (error as Record<string, unknown>).message === 'string') return (error as { message: string }).message
  }
  return `The anatomy worker answered ${status}.`
}

/** Best-effort service-side cancel of a job, by the id Conductor submitted it under. */
export async function cancelAnatomyJob(anatomyUrl: string, id: string): Promise<void> {
  await request(`${base(anatomyUrl)}/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST' }).catch(() => {})
}

function toProgress(status: AnatomyJobStatus, payload: AnatomyJobPayload): JobProgress {
  if (status.state === 'queued') return { stage: payload.label ?? 'Queued', value: 0, max: 0, queued: true }
  const progress = status.progress
  return { stage: progress?.stage || payload.label || `Running ${status.op}`, value: progress?.value ?? 0, max: progress?.max ?? 0, queued: false }
}

/** Server-sent `status` events of a job until the stream ends; each carries an AnatomyJobStatus JSON. */
async function* statusEvents(url: string, signal: AbortSignal): AsyncGenerator<AnatomyJobStatus> {
  const response = await fetch(url, { headers: { accept: 'text/event-stream' }, signal })
  if (!response.ok || !response.body) { await response.body?.cancel().catch(() => {}); throw new Error(`Anatomy events answered ${response.status}.`) }
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) return
      buffer += decoder.decode(value, { stream: true }).replaceAll('\r\n', '\n')
      let end: number
      while ((end = buffer.indexOf('\n\n')) >= 0) {
        const block = buffer.slice(0, end)
        buffer = buffer.slice(end + 2)
        const data = block.split('\n').filter((line) => line.startsWith('data:')).map((line) => line.slice(5).replace(/^ /, '')).join('\n')
        if (!data) continue
        try { yield JSON.parse(data) as AnatomyJobStatus } catch { /* a malformed event is skipped; the poll fallback reads the truth */ }
      }
    }
  } finally {
    await reader.cancel().catch(() => {})
  }
}

function sleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((done, fail) => {
    const abort = () => { clearTimeout(timer); fail(signal.reason) }
    const timer = setTimeout(() => { signal.removeEventListener('abort', abort); done() }, ms)
    signal.addEventListener('abort', abort, { once: true })
    if (signal.aborted) abort()
  })
}

/**
 * Post the op under `jobId`, follow it to a terminal state and describe its outputs. `onPromptId` reports the job id as the
 * cancel handle before the one POST. A failed job throws the service's own error text.
 */
export async function executeAnatomyJob(input: {
  jobId: string
  payload: AnatomyJobPayload
  signal: AbortSignal
  onPromptId?: (id: string) => void
  onProgress?: (progress: JobProgress) => void
  /** Tests only: shorter waits. */
  timing?: Partial<typeof TIMING>
}): Promise<JobExecutionOutcome> {
  const { jobId, payload, signal } = input
  if (payload.kind !== 'anatomy') throw new Error('anatomy lane received a non-anatomy payload.')
  const timing = { ...TIMING, ...input.timing }
  const root = base(payload.anatomyUrl)
  const jobUrl = `${root}/jobs/${encodeURIComponent(jobId)}`
  signal.throwIfAborted()
  input.onPromptId?.(jobId)

  let last = ''
  const apply = (status: AnatomyJobStatus): AnatomyJobStatus | null => {
    if (TERMINAL.has(status.state)) return status
    const progress = toProgress(status, payload)
    const key = JSON.stringify(progress)
    if (key !== last) { last = key; input.onProgress?.(progress) }
    return null
  }

  const submitted = await request(`${root}/jobs`, {
    method: 'POST', headers: { 'content-type': 'application/json' }, timeoutMs: timing.submitMs, signal,
    body: JSON.stringify({ id: jobId, op: payload.op, params: payload.params, inputs: payload.inputs }),
  })
  const body = await submitted.json().catch(() => null) as AnatomyJobStatus | null
  if (!submitted.ok || !body || typeof body.state !== 'string') {
    // A 4xx is the service refusing the op; anything else is a transport fault the app may retry.
    if (submitted.status >= 400 && submitted.status < 500 && ![408, 429].includes(submitted.status)) throw new AnatomyRejectedError(errorText(body, submitted.status))
    throw new Error(`The anatomy worker did not accept the job (${submitted.status}).`)
  }
  let terminal = apply(body)

  let failures = 0
  while (!terminal) {
    signal.throwIfAborted()
    try {
      for await (const status of statusEvents(`${jobUrl}/events`, signal)) {
        failures = 0
        terminal = apply(status)
        if (terminal) break
      }
    } catch { signal.throwIfAborted() }
    if (terminal) break
    // The stream ended or never opened: read the job once, then wait before the next attempt.
    try {
      const response = await request(jobUrl, { signal })
      if (response.ok) {
        failures = 0
        terminal = apply(await response.json() as AnatomyJobStatus)
      } else if (response.status === 404) throw new AnatomyRejectedError('The anatomy worker lost the job.')
      else { await response.body?.cancel().catch(() => {}); failures++ }
    } catch (error) {
      signal.throwIfAborted()
      if (error instanceof AnatomyRejectedError) throw error
      failures++
    }
    if (failures >= timing.unreachableMax) throw new Error('The anatomy worker is unreachable.')
    if (!terminal) await sleep(timing.pollMs, signal)
  }

  if (terminal.state === 'failed') throw new AnatomyRejectedError(terminal.error?.message?.trim() || `The ${payload.op} job failed.`)
  if (terminal.state === 'cancelled') throw new AnatomyRejectedError(terminal.error?.message?.trim() || `The ${payload.op} job was cancelled.`)
  const outputs: JobExecutionOutput[] = (terminal.outputs ?? []).map((item) => ({
    file: { filename: item.name, subfolder: '', type: 'anatomy', size: item.size }, mime: item.mime, bytes: new Uint8Array(),
  }))
  return { bytes: new Uint8Array(), outputs }
}
