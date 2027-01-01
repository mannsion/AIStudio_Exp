import type { AnatomyJobStatus } from '../../../../../infrastructure/anatomy/contracts/api'
import type { AnatomyJobPayload } from '../../../../../infrastructure/conductor/contracts/jobs'
import type { JsonObject } from '~/lib/json'
import { uuidv7 } from '~/lib/ids'
import { cancelComfyJob, conductorJson, followComfyJob, type ComfyJobRecord } from '../comfy/client'
import { serviceEndpoint, stackServiceEndpoint } from '../services/connections'
import { ensureServiceRunning } from '../services/ensure'

/**
 * The app's side of the anatomy worker (infrastructure/anatomy): one op per job on Conductor's `anatomy` lane. The app uploads
 * the job's scratch files through the gateway, Conductor posts the op under the same id and follows it, then the app reads
 * the service's own status (the op's JSON answer and its outputs), downloads every output and deletes the job's scratch files.
 * A job id is fresh per call, because both Conductor and the service answer a re-used id with the first job. `onWatch` hears
 * what the op works out as it goes (its `job.watch` state, read from the service's own status stream while the job runs, and the
 * last one from the finished job's status), one call at a time: a listener that answers a promise is waited for, so it can fetch
 * the job's files (`job.file`) in order while they are still there.
 */

/** The running job's scratch files, as an `onWatch` listener reads them: the bytes, or null when the service has none by that name. */
export type AnatomyJobFiles = { file(name: string): Promise<Uint8Array | null> }

export type AnatomyRunInput = {
  op: string
  params: JsonObject
  inputs: { name: string; bytes: Uint8Array }[]
  workspaceId: string
  /** `false` keeps CPU-only work off the ComfyUI card the anatomy lane may share: it starts at once; absent or `true` waits for the card. */
  gpu?: boolean
  signal: AbortSignal
  onProgress?: (progress: { stage: string; value: number; max: number }) => void
  onWatch?: (data: JsonObject, job: AnatomyJobFiles) => void | Promise<void>
  /**
   * A job submitted earlier to follow again instead of submitting a new one (an app restart left it running on the worker): its
   * inputs are already there. A job Conductor no longer knows fails the run.
   */
  resume?: string
  /** Hears the job's id once it is submitted (or resumed), so the caller can keep it and follow it again after a restart. */
  onSubmitted?: (jobId: string) => void | Promise<void>
}

/** How long to wait before asking again for the status stream of a job the service has not been handed yet (Conductor queues it). */
const WATCH_RETRY_MS = 400

/** Follows the job's status stream until it ends or `stop` aborts, handing each `watch` state to `deliver` (waited for). */
async function followWatch(base: string, jobId: string, stop: AbortSignal, deliver: (watch: unknown) => Promise<void>): Promise<void> {
  while (!stop.aborted) {
    const response = await fetch(`${base}/jobs/${encodeURIComponent(jobId)}/events`, { signal: stop }).catch(() => null)
    if (!response?.ok || !response.body) {
      await response?.body?.cancel().catch(() => {})
      await new Promise((resolve) => setTimeout(resolve, WATCH_RETRY_MS))
      continue
    }
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
    let buffer = ''
    try {
      while (true) {
        const { value, done } = await reader.read()
        if (done) return
        buffer += value
        let end: number
        while ((end = buffer.indexOf('\n\n')) >= 0) {
          const block = buffer.slice(0, end)
          buffer = buffer.slice(end + 2)
          const data = block.split('\n').filter((line) => line.startsWith('data: ')).map((line) => line.slice(6)).join('\n')
          if (!data) continue
          const status = JSON.parse(data) as AnatomyJobStatus
          await deliver(status.watch)
          if (status.state === 'succeeded' || status.state === 'failed' || status.state === 'cancelled') return
        }
      }
    } catch {
      return
    } finally {
      reader.cancel().catch(() => {})
    }
  }
}

const file = (base: string, job: string, name: string) => `${base}/files/${encodeURIComponent(job)}/${name.split('/').map(encodeURIComponent).join('/')}`

export async function runAnatomy(input: AnatomyRunInput): Promise<{ result: JsonObject; files: Map<string, Uint8Array> }> {
  const { signal } = input
  signal.throwIfAborted()
  await ensureServiceRunning('anatomy', { signal })
  const base = await serviceEndpoint('anatomy')
  const jobId = input.resume ?? `anatomy-${uuidv7()}`
  const cancel = () => { void cancelComfyJob(jobId, input.workspaceId) }
  signal.addEventListener('abort', cancel, { once: true })
  try {
    if (!input.resume) {
      for (const item of input.inputs) {
        const response = await fetch(file(base, jobId, item.name), { method: 'PUT', signal, body: item.bytes as BodyInit })
        if (!response.ok) throw new Error(`The anatomy worker refused '${item.name}' (${response.status}).`)
      }
      const payload: AnatomyJobPayload = { kind: 'anatomy', anatomyUrl: await stackServiceEndpoint('anatomy'), op: input.op, params: input.params, inputs: input.inputs.map((item) => item.name) }
      await conductorJson<ComfyJobRecord>('/jobs', {
        method: 'POST', headers: { 'content-type': 'application/json' }, signal,
        body: JSON.stringify({ id: jobId, workspaceId: input.workspaceId, parentId: null, lane: 'anatomy', payload, ...(input.gpu === undefined ? {} : { gpu: input.gpu }) }),
      })
    }
    await input.onSubmitted?.(jobId)
    const watching = new AbortController()
    const onWatch = input.onWatch
    const job: AnatomyJobFiles = {
      async file(name) {
        const response = await fetch(file(base, jobId, name), { signal })
        if (!response.ok) {
          await response.body?.cancel().catch(() => {})
          return null
        }
        return new Uint8Array(await response.arrayBuffer())
      },
    }
    let last = ''
    /** Hands a new watch state to the listener (an unchanged one is skipped) and waits for it. */
    const deliver = async (watch: unknown) => {
      if (!onWatch || !watch) return
      const text = JSON.stringify(watch)
      if (text === last) return
      last = text
      try {
        await onWatch(watch as JsonObject, job)
      } catch { /* a listener's failure never stops the job */ }
    }
    const stopWatching = () => watching.abort()
    signal.addEventListener('abort', stopWatching, { once: true })
    const watched = onWatch ? followWatch(base, jobId, watching.signal, deliver).catch(() => {}) : null
    let record: ComfyJobRecord
    try {
      record = await followComfyJob(jobId, input.workspaceId, signal, (progress) => input.onProgress?.({ stage: progress.stage, value: progress.value, max: progress.max }))
    } finally {
      // the stream stops here; the finished job's status carries its last state
      watching.abort()
      signal.removeEventListener('abort', stopWatching)
      await watched
    }
    if (record.state === 'cancelled') throw new DOMException('Cancelled', 'AbortError')
    if (record.state === 'failed') throw new Error(record.error ?? `The anatomy ${input.op} job failed.`)
    // The service's own status carries the op's JSON answer and every file it wrote.
    const response = await fetch(`${base}/jobs/${encodeURIComponent(jobId)}`, { signal })
    if (!response.ok) throw new Error(`The anatomy worker could not report the ${input.op} job (${response.status}).`)
    const status = await response.json() as AnatomyJobStatus
    await deliver(status.watch)
    const files = new Map<string, Uint8Array>()
    for (const output of status.outputs ?? []) {
      const download = await fetch(file(base, jobId, output.name), { signal })
      if (!download.ok) throw new Error(`The anatomy worker could not return '${output.name}' (${download.status}).`)
      files.set(output.name, new Uint8Array(await download.arrayBuffer()))
    }
    return { result: (status.result ?? {}) as JsonObject, files }
  } finally {
    signal.removeEventListener('abort', cancel)
    await fetch(`${base}/files/${encodeURIComponent(jobId)}`, { method: 'DELETE' }).catch(() => {})
  }
}
