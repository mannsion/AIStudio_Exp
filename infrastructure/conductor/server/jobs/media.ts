import type { JobProgress } from '../../contracts/jobs.ts'
import type { JobExecutionOutcome, JobExecutionOutput } from '../../contracts/plugins.ts'
import type { MediaJobSpec, MediaJobStatus } from '../../../media/contracts/api.ts'
import type { MediaJobPayload } from '../../contracts/jobs.ts'

/**
 * Media service execution (infrastructure/media, contract in `media/contracts/api.ts`). Conductor submits the spec under the
 * Conductor job's own id (the service is idempotent by id, so a resubmission after a lost acknowledgement joins the same
 * job), follows its SSE status stream and falls back to polling whenever the stream is unavailable or ends early. Like
 * ComfyUI, following has no deadline; only single requests are time-bounded. The service's outputs are scratch files it
 * keeps: they come back as descriptors (no bytes), the app downloads them from the media service and then deletes them.
 */

const TIMING = { submitMs: 15_000, requestMs: 10_000, pollMs: 1_000, unreachableMax: 30 }

/** The service refused or failed the work (not a transport fault): not retryable, message is the service's own text. */
export class MediaRejectedError extends Error {}

const STAGES: Record<MediaJobSpec['op'], string> = {
  probe: 'Probing media', frames: 'Extracting frames', thumbnail: 'Creating thumbnail', transcode: 'Transcoding video', normalize: 'Levelling sound', assemble: 'Assembling video',
  analyze: 'Analyzing media', waveform: 'Drawing a waveform', audio: 'Cutting audio', lipsync: 'Reading mouth shapes',
  sequence: 'Making a video of frames',
}

const TERMINAL = new Set(['done', 'failed', 'cancelled'])

async function request(url: string, init: RequestInit & { timeoutMs?: number } = {}): Promise<Response> {
  const { timeoutMs = TIMING.requestMs, signal, ...rest } = init
  const timeout = AbortSignal.timeout(timeoutMs)
  return await fetch(url, { ...rest, signal: signal ? AbortSignal.any([signal, timeout]) : timeout })
}

const base = (mediaUrl: string) => mediaUrl.replace(/\/+$/, '')

function errorText(body: unknown, status: number): string {
  if (body && typeof body === 'object') {
    const error = (body as Record<string, unknown>).error
    if (typeof error === 'string' && error.trim()) return error
    if (error && typeof error === 'object' && typeof (error as Record<string, unknown>).message === 'string') return (error as { message: string }).message
  }
  return `The media service answered ${status}.`
}

/** Best-effort service-side cancel of a job, by the id Conductor submitted it under. */
export async function cancelMediaJob(mediaUrl: string, id: string): Promise<void> {
  await request(`${base(mediaUrl)}/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST' }).catch(() => {})
}

function toProgress(status: MediaJobStatus, payload: MediaJobPayload): JobProgress {
  const stage = payload.label ?? STAGES[status.op] ?? 'Processing media'
  if (status.state === 'queued') return { stage: payload.label ?? 'Queued', value: 0, max: 0, queued: true }
  const total = status.progress?.totalFrames ?? 0
  return { stage, value: Math.min(status.progress?.frame ?? 0, total || Infinity), max: total, queued: false }
}

/** Server-sent `status` events of a job until the stream ends; each carries a MediaJobStatus JSON. */
async function* statusEvents(url: string, signal: AbortSignal): AsyncGenerator<MediaJobStatus> {
  const response = await fetch(url, { headers: { accept: 'text/event-stream' }, signal })
  if (!response.ok || !response.body) { await response.body?.cancel().catch(() => {}); throw new Error(`Media events answered ${response.status}.`) }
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
        try { yield JSON.parse(data) as MediaJobStatus } catch { /* a malformed event is skipped; the poll fallback reads the truth */ }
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
 * Submit the spec under `jobId`, follow it to a terminal state and describe its outputs. `onPromptId` reports the job id
 * as the cancel handle before the one POST. A failed job throws the service's own error text.
 */
export async function executeMediaJob(input: {
  jobId: string
  payload: MediaJobPayload
  signal: AbortSignal
  onPromptId?: (id: string) => void
  onProgress?: (progress: JobProgress) => void
  /** Tests only: shorter waits. */
  timing?: Partial<typeof TIMING>
}): Promise<JobExecutionOutcome> {
  const { jobId, payload, signal } = input
  const timing = { ...TIMING, ...input.timing }
  const root = base(payload.mediaUrl)
  const jobUrl = `${root}/jobs/${encodeURIComponent(jobId)}`
  signal.throwIfAborted()
  input.onPromptId?.(jobId)

  let last = ''
  const apply = (status: MediaJobStatus): MediaJobStatus | null => {
    if (!TERMINAL.has(status.state)) {
      const progress = toProgress(status, payload)
      const key = JSON.stringify(progress)
      if (key !== last) { last = key; input.onProgress?.(progress) }
      return null
    }
    return status
  }

  const submitted = await request(`${root}/jobs`, {
    method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ id: jobId, spec: payload.spec }), timeoutMs: timing.submitMs, signal,
  })
  const body = await submitted.json().catch(() => null) as MediaJobStatus | null
  if (!submitted.ok || !body || typeof body.state !== 'string') {
    // A 4xx is the service refusing the spec; anything else is a transport fault the app may retry.
    if (submitted.status >= 400 && submitted.status < 500 && ![408, 429].includes(submitted.status)) throw new MediaRejectedError(errorText(body, submitted.status))
    throw new Error(`The media service did not accept the job (${submitted.status}).`)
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
        terminal = apply(await response.json() as MediaJobStatus)
      } else if (response.status === 404) throw new MediaRejectedError('The media service lost the job.')
      else { await response.body?.cancel().catch(() => {}); failures++ }
    } catch (error) {
      signal.throwIfAborted()
      if (error instanceof MediaRejectedError) throw error
      failures++
    }
    if (failures >= timing.unreachableMax) throw new Error('The media service is unreachable.')
    if (!terminal) await sleep(timing.pollMs, signal)
  }

  if (terminal.state === 'failed') throw new MediaRejectedError(terminal.error?.trim() || 'The media job failed.')
  if (terminal.state === 'cancelled') throw new MediaRejectedError(terminal.error?.trim() || 'The media job was cancelled.')
  const outputs: JobExecutionOutput[] = terminal.outputs.map((item) => ({
    file: { filename: item.name, subfolder: '', type: 'media', size: item.size }, mime: item.mime, bytes: new Uint8Array(),
  }))
  return { bytes: new Uint8Array(), outputs, ...terminal.probe && { probe: terminal.probe } }
}
