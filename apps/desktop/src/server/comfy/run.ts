import { cancelComfyJob, type ComfyJobRecord, fetchComfyOutput, fetchWorkerFile, followComfyJob, isWorkflowImage, listedFiles, type PreviewFrame, submitComfyJob, uploadMarker, workerHistory } from './client'
import { loadWorkflow, randomSeed, resolveGraph, resolveParameters, type WorkflowDefinition, type WorkflowValue } from './workflows'
import { ensureServiceRunning } from '../services/ensure'
import { serviceEndpoint } from '../services/connections'
import type { ComfyWorker } from '../../../../../infrastructure/conductor/contracts/jobs'

/**
 * Runs one ComfyUI workflow template to its declared output and returns the bytes: load the template, compile the
 * parameters (images become upload markers), submit on the given Conductor lane, follow the job to its end and fetch the
 * output, and the further outputs asked for (`extras`) from the worker that ran it. Used by features that do not track a run of their own (Scratch's takes); the job id is
 * stable, so a repeated call reuses the one job. Aborting the signal cancels the job.
 *
 * `images` holds every media input by parameter name, whatever its kind: the workflow's parameter type says what it is.
 * Pictures travel inside the job (Conductor uploads them); videos and audio are too big for a job request, so they go
 * straight to the named `service`'s temp folder (like the media service's files) and the graph names them as `aistudio/<name> [temp]`; only a job that runs on that container may carry them: video work, or a `comfyui` job pinned to that `worker`.
 */
export type RunWorkflowInput = {
  workflow: string
  params: Record<string, unknown>
  images: Record<string, { bytes: Uint8Array; name?: string }>
  /** The kind of work: `comfyui` runs on any card, `comfyui-video` only on the video-first card. */
  lane: 'comfyui' | 'comfyui-video'
  /** The container whose temp folder takes the job's videos and audio and that is made sure to run: `videoEngine().service` for video work, else `comfyui`. */
  service: 'comfyui' | 'comfyui-video'
  /** Run only on this worker (a model that runs on one engine only); absent, any card of the lane. */
  worker?: 'comfyui' | 'comfyui-video'
  workspaceId: string
  jobId: string
  parentId?: string | null
  /** `audio`: a song or sound (MiniMax Music 3), which Conductor fetches as one binary file, like a video */
  output: 'image' | 'video' | 'audio' | 'mesh'
  /**
   * Further outputs the workflow declares (`outputs.<name>`), fetched after the run from the worker that ran it: Conductor fetches
   * the one declared output, the others are found in the worker's history by that file and read with `/view`. Each comes back as its
   * first listed file's bytes, null when the run listed none (a save node dropped by its `_when`): an H3 take's `latent`.
   */
  extras?: readonly string[]
  /** Collect every file listed by these output nodes, in worker order. */
  extraLists?: readonly string[]
  signal?: AbortSignal
  onProgress?: (progress: { stage: string; value: number; max: number }) => void
  /** Each live preview frame of the job as ComfyUI samples it (Conductor's `job.preview`), when the caller wants them. */
  onPreview?: (frame: PreviewFrame) => void
}

export type RunWorkflowResult = {
  bytes: Uint8Array
  mime: string
  /** The worker that ran the job (null when Conductor did not say). */
  worker?: ComfyWorker | null
  /** The further outputs asked for (`extras`), by name: bytes, or null when the run listed none or the worker could not be asked. */
  extras?: Record<string, Uint8Array | null>
  extraLists?: Record<string, Uint8Array[]>
}

function sniffMime(bytes: Uint8Array, output: RunWorkflowInput['output']): string {
  const at = (offset: number, text: string) => [...text].every((char, index) => bytes[offset + index] === char.charCodeAt(0))
  if (output === 'audio') {
    if (at(0, 'fLaC')) return 'audio/flac'
    if (at(0, 'OggS')) return 'audio/ogg'
    if (at(0, 'RIFF') && at(8, 'WAVE')) return 'audio/wav'
    return 'audio/mpeg'
  }
  if (output === 'video') {
    if (bytes[0] === 0x1a && bytes[1] === 0x45 && bytes[2] === 0xdf && bytes[3] === 0xa3) return 'video/webm'
    return 'video/mp4'
  }
  if (output === 'mesh') return at(0, 'glTF') ? 'model/gltf-binary' : 'application/octet-stream'
  if (bytes[0] === 0xff && bytes[1] === 0xd8) return 'image/jpeg'
  if (at(0, 'RIFF') && at(8, 'WEBP')) return 'image/webp'
  return 'image/png'
}

const EXTENSIONS: Record<string, string> = { mp4: 'mp4', webm: 'webm', mov: 'mov', mkv: 'mkv', wav: 'wav', mp3: 'mp3', ogg: 'ogg', flac: 'flac', m4a: 'm4a', aac: 'aac', opus: 'opus', safetensors: 'safetensors' }

/** The file extension to give an uploaded video or audio: the display name's own if known, else sniffed from the bytes. */
function mediaExtension(name: string, bytes: Uint8Array): string {
  const own = EXTENSIONS[name.slice(name.lastIndexOf('.') + 1).toLowerCase()]
  if (name.includes('.') && own) return own
  const at = (offset: number, text: string) => [...text].every((char, index) => bytes[offset + index] === char.charCodeAt(0))
  if (bytes[0] === 0x1a && bytes[1] === 0x45 && bytes[2] === 0xdf && bytes[3] === 0xa3) return 'webm'
  if (at(4, 'ftyp')) return 'mp4'
  if (at(0, 'RIFF') && at(8, 'WAVE')) return 'wav'
  if (at(0, 'OggS')) return 'ogg'
  if (at(0, 'fLaC')) return 'flac'
  if (at(0, 'ID3') || (bytes[0] === 0xff && (bytes[1] & 0xe0) === 0xe0)) return 'mp3'
  return 'mp4'
}

/** Puts a video or audio file in the engine's RAM-only temp folder (`aistudio/`) and returns the name LoadVideo/LoadAudio take. */
async function uploadMedia(base: string, label: string, bytes: Uint8Array, signal: AbortSignal): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes as BufferSource))
  const hash = [...digest.slice(0, 8)].map((byte) => byte.toString(16).padStart(2, '0')).join('')
  const stem = label.replace(/\.[A-Za-z0-9]+$/, '').replace(/[^A-Za-z0-9._-]/g, '_')
  const name = `${hash}-${stem}.${mediaExtension(label, bytes)}`
  const form = new FormData()
  form.append('image', new Blob([bytes as BlobPart]), name)
  form.append('overwrite', 'true')
  form.append('type', 'temp')
  form.append('subfolder', 'aistudio')
  const response = await fetch(`${base}/upload/image`, { method: 'POST', body: form, signal: AbortSignal.any([signal, AbortSignal.timeout(600_000)]) })
  if (!response.ok) throw new Error(`The engine refused '${label}' (${response.status}).`)
  const result = await response.json() as { name?: string; subfolder?: string }
  return `${result.subfolder ? `${result.subfolder}/${result.name ?? name}` : result.name ?? name} [temp]`
}

export async function runWorkflow(input: RunWorkflowInput): Promise<RunWorkflowResult> {
  const signal = input.signal ?? new AbortController().signal
  signal.throwIfAborted()
  const definition = await loadWorkflow(input.workflow)
  const values = resolveParameters(definition, { ...input.params as Record<string, WorkflowValue | undefined>, ...Object.fromEntries(Object.entries(input.images).map(([key, image]) => [key, { name: image.name ?? key, bytes: image.bytes }])) }, randomSeed)
  const images: { name: string; bytes: Uint8Array }[] = []
  const media: { name: string; label: string; bytes: Uint8Array }[] = []
  const submitted: Record<string, WorkflowValue> = {}
  for (const [name, value] of Object.entries(values)) {
    if (isWorkflowImage(value) && ['video', 'audio'].includes(definition.parameters[name]?.type)) { media.push({ name, label: value.name, bytes: value.bytes }); submitted[name] = null }
    else if (isWorkflowImage(value)) {
      // a mesh keeps its file's extension (`mesh.glb`): its loader reads the format from the name
      const file = definition.parameters[name]?.type === 'mesh' ? `${name}${/\.[A-Za-z0-9]{1,8}$/.exec(value.name)?.[0].toLowerCase() ?? '.glb'}` : name
      images.push({ name: file, bytes: value.bytes })
      submitted[name] = uploadMarker(file) as unknown as WorkflowValue
    }
    else submitted[name] = value
  }
  // videos live in one container's temp folder, so the job must run there: video work (the video lane), or a job pinned to the container the files went to
  if (media.length && input.lane !== 'comfyui-video' && input.worker !== input.service) throw new Error('Videos and audio travel only with video work, or with a job pinned to the engine that holds them.')
  const declared = definition.outputs[input.output] ?? Object.values(definition.outputs)[0]
  if (!declared) throw new Error(`Workflow '${input.workflow}' declares no output.`)
  for (const name of [...input.extras ?? [], ...input.extraLists ?? []]) if (!definition.outputs[name]) throw new Error(`Workflow '${input.workflow}' declares no output '${name}'.`)
  await ensureServiceRunning(input.service, { signal, onStarting: () => input.onProgress?.({ stage: input.service === 'comfyui-video' ? 'Starting the video engine' : 'Starting the image engine', value: 0, max: 1 }) })
  if (media.length) {
    input.onProgress?.({ stage: 'Sending the clips', value: 0, max: media.length })
    const base = await serviceEndpoint(input.service)
    for (const [index, file] of media.entries()) {
      submitted[file.name] = await uploadMedia(base, file.label, file.bytes, signal)
      input.onProgress?.({ stage: 'Sending the clips', value: index + 1, max: media.length })
    }
  }
  const graph = resolveGraph(definition, submitted as Record<string, string | number | boolean | null>)
  await submitComfyJob({
    jobId: input.jobId, workspaceId: input.workspaceId, parentId: input.parentId ?? null, lane: input.lane, service: input.service,
    ...input.worker ? { worker: input.worker } : {},
    graph, images, output: { node: String(declared.node), kind: declared.kind, as: input.output === 'image' ? 'images' : 'videos' },
  })
  const cancel = () => { void cancelComfyJob(input.jobId, input.workspaceId) }
  signal.addEventListener('abort', cancel, { once: true })
  try {
    const record = await followComfyJob(input.jobId, input.workspaceId, signal, (progress) => input.onProgress?.({ stage: progress.stage, value: progress.value, max: progress.max }), input.onPreview)
    if (record.state === 'cancelled') throw new DOMException('Cancelled', 'AbortError')
    if (record.state === 'failed') throw new Error(record.error?.trim() || 'The engine ended the job as failed without giving a reason.')
    const bytes = await fetchComfyOutput(input.jobId, input.workspaceId, input.output === 'video' || input.output === 'mesh' ? 600_000 : input.output === 'audio' ? 300_000 : 120_000)
    signal.throwIfAborted()
    const extras = input.extras?.length ? await fetchExtras(definition, declared, input, record, signal) : {}
    const extraLists = input.extraLists?.length ? await fetchExtraLists(definition, declared, input, record, signal) : {}
    return { bytes, mime: sniffMime(bytes, input.output), worker: record.worker, extras, extraLists }
  } finally {
    signal.removeEventListener('abort', cancel)
  }
}

async function fetchExtraLists(definition: WorkflowDefinition, declared: { node: string | number; kind: string }, input: RunWorkflowInput, record: ComfyJobRecord, signal: AbortSignal): Promise<Record<string, Uint8Array[]>> {
  const worker: ComfyWorker = record.worker ?? input.service
  const primary = record.outputs?.[0]
  if (!primary) throw new Error('Conductor did not identify the output video; frame collection cannot continue.')
  const history = await workerHistory(worker, HISTORY_ITEMS, signal)
  const entry = Object.values(history).find((item) => listedFiles(item, String(declared.node), declared.kind).some((file) => file.filename === primary.filename && file.subfolder === primary.subfolder))
  if (!entry) throw new Error('The worker no longer lists the output video; frame collection cannot continue.')
  const result: Record<string, Uint8Array[]> = {}
  for (const name of input.extraLists ?? []) {
    const spec = definition.outputs[name]!
    const files = listedFiles(entry, String(spec.node), spec.kind)
    if (!files.length) throw new Error(`The worker returned no files for ${name}.`)
    result[name] = []
    for (const file of files) result[name]!.push(await fetchWorkerFile(worker, file, EXTRA_TIMEOUT_MS, signal))
  }
  return result
}

/** How long a further output may take to come down (an H3 take's AV latent is tens of megabytes). */
const EXTRA_TIMEOUT_MS = 600_000
/** How many of the worker's newest prompts are searched for the job's: it just ended, so it is among them. */
const HISTORY_ITEMS = 16

/**
 * The further outputs a run asked for (`input.extras`): the job's prompt is found in the worker's history by the output file Conductor
 * fetched (`record.outputs[0]`), and each extra's node is read under its own history key. An extra the run listed nothing for is null
 * (its save node was dropped); a worker that cannot be asked loses the extras with a warning, never the run.
 */
async function fetchExtras(definition: WorkflowDefinition, declared: { node: string | number; kind: string }, input: RunWorkflowInput, record: ComfyJobRecord, signal: AbortSignal): Promise<Record<string, Uint8Array | null>> {
  const names = input.extras ?? []
  const extras: Record<string, Uint8Array | null> = Object.fromEntries(names.map((name) => [name, null]))
  const worker: ComfyWorker = record.worker ?? input.service
  try {
    const primary = record.outputs?.[0]
    if (!primary) throw new Error('Conductor did not say which file the job made.')
    const history = await workerHistory(worker, HISTORY_ITEMS, signal)
    const entry = Object.values(history).find((item) => listedFiles(item, String(declared.node), declared.kind).some((file) => file.filename === primary.filename && file.subfolder === primary.subfolder))
    if (!entry) throw new Error('the worker no longer lists the job in its history.')
    for (const name of names) {
      const spec = definition.outputs[name]!
      const [file] = listedFiles(entry, String(spec.node), spec.kind)
      if (file) extras[name] = await fetchWorkerFile(worker, file, EXTRA_TIMEOUT_MS, signal)
      signal.throwIfAborted()
    }
  } catch (error) {
    if (signal.aborted) throw error
    console.warn(`[comfy] The ${names.join(', ')} output of job ${input.jobId} could not be fetched: ${error instanceof Error ? error.message : error}`)
  }
  return extras
}
