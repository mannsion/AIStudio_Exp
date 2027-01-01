import type { MediaAnalysis, MediaJobStatus, MediaProbe, MediaJobSpec } from '../../../../../infrastructure/media/contracts/api'
import type { MediaJobPayload } from '../../../../../infrastructure/conductor/contracts/jobs'
import { cancelComfyJob, conductorJson, followComfyJob, type ComfyJobRecord } from '../comfy/client'
import { serviceEndpoint, stackServiceEndpoint } from '../services/connections'
import { ensureServiceRunning } from '../services/ensure'

/**
 * The app's side of the media service (infrastructure/media): upload a job's input files, submit a job on
 * Conductor's `media` lane, follow it, read what it wrote. The app reaches the service through the gateway; Conductor
 * gets the address the stack reaches (`mediaUrl`). Scratch files belong to the job id until `cleanup`.
 */
export type MediaInput = { name: string; bytes?: Uint8Array; stream?: ReadableStream<Uint8Array> }
export type MediaRunOptions = {
  workspaceId: string
  jobId: string
  parentId?: string | null
  signal?: AbortSignal
  onProgress?: (progress: { stage: string; value: number; max: number }) => void
}
export type MediaOutput = { name: string; mime: string; size: number }

const file = (base: string, job: string, name: string) => `${base}/files/${encodeURIComponent(job)}/${encodeURIComponent(name)}`

async function upload(base: string, job: string, input: MediaInput, signal?: AbortSignal): Promise<void> {
  if (!input.bytes && !input.stream) throw new Error(`Media input '${input.name}' has no content.`)
  const response = await fetch(file(base, job, input.name), {
    method: 'PUT', signal, body: input.stream ?? input.bytes as BodyInit,
    ...input.stream && { duplex: 'half' } as RequestInit,
  })
  if (!response.ok) throw new Error(`The media service refused '${input.name}' (${response.status}).`)
}

async function run(spec: MediaJobSpec, inputs: MediaInput[], options: MediaRunOptions): Promise<{ outputs: MediaOutput[]; probe?: MediaProbe; analysis?: MediaAnalysis }> {
  const signal = options.signal ?? new AbortController().signal
  signal.throwIfAborted()
  await ensureServiceRunning('media', { signal })
  const base = await serviceEndpoint('media')
  for (const input of inputs) await upload(base, options.jobId, input, signal)
  const payload: MediaJobPayload = { kind: 'media', mediaUrl: await stackServiceEndpoint('media'), spec }
  await conductorJson<ComfyJobRecord>('/jobs', {
    method: 'POST', headers: { 'content-type': 'application/json' }, signal,
    body: JSON.stringify({ id: options.jobId, workspaceId: options.workspaceId, parentId: options.parentId ?? null, lane: 'media', payload }),
  })
  const cancel = () => { void cancelComfyJob(options.jobId, options.workspaceId) }
  signal.addEventListener('abort', cancel, { once: true })
  try {
    const record = await followComfyJob(options.jobId, options.workspaceId, signal, (progress) => options.onProgress?.({ stage: progress.stage, value: progress.value, max: progress.max }))
    if (record.state === 'cancelled') throw new DOMException('Cancelled', 'AbortError')
    if (record.state === 'failed') throw new Error(record.error ?? 'The media job failed.')
    // The service's own status carries each output's mime, a probe's result and an analysis.
    const status = await fetch(`${base}/jobs/${encodeURIComponent(options.jobId)}`, { signal }).then((response) => response.ok ? response.json() as Promise<MediaJobStatus> : null).catch(() => null)
    const outputs = status?.outputs ?? (record.outputs ?? []).map((item) => ({ name: item.filename, mime: 'application/octet-stream', size: item.size ?? 0 }))
    return { outputs, ...status?.probe && { probe: status.probe }, ...status?.analysis && { analysis: status.analysis } }
  } finally {
    signal.removeEventListener('abort', cancel)
  }
}

async function download(jobId: string, name: string): Promise<ReadableStream<Uint8Array>> {
  const response = await fetch(file(await serviceEndpoint('media'), jobId, name))
  if (!response.ok || !response.body) throw new Error(`The media service could not return '${name}' (${response.status}).`)
  return response.body
}

async function cleanup(jobId: string): Promise<void> {
  await fetch(`${await serviceEndpoint('media')}/files/${encodeURIComponent(jobId)}`, { method: 'DELETE' }).catch(() => {})
}

export const media = { run, download, cleanup }
