import { type ComfyJobPayload, DEFAULT_TRACE_BYTES_MAX, DEFAULT_VIDEO_BYTES_MAX, type JobProgress } from '../../contracts/jobs.ts'
import type { JobExecutionOutput, PreviewFrame } from '../../contracts/plugins.ts'

/**
 * ComfyUI execution, moved here from the app's `src/server/comfy/client.ts`.
 * The rules: the prompt UUID is assigned
 * before a single POST (never resubmitted on a lost acknowledgement), progress
 * monitoring has no deadline, and only individual requests are time-bounded.
 * Workflow-template loading (placeholder substitution, `_when`/`_otherwise`)
 * stays app-side; this module only executes an already-compiled API graph.
 *
 * Following a prompt is push-driven: ComfyUI's websocket reports the prompt's
 * progress and end, and its queue broadcasts; history and queue are read when
 * the socket (re)opens, when it reports a change, and at the unseen deadline.
 * Only while the socket is down do they poll (`disconnectedPollMs`), since
 * nothing else can say when the prompt finished.
 */

const TIMING = {
  defaultMs: 15_000, submitMs: 15_000, uploadMs: 60_000, downloadMs: 60_000, controlMs: 10_000,
  historyMs: 10_000, queueMs: 10_000, disconnectedPollMs: 1_000, reconnectMs: 5_000,
  // An unacknowledged submission ComfyUI never queued: it adds a prompt to its queue before answering, so one
  // missing from both queue and history this long after the POST was never received. While ComfyUI cannot be
  // read at that point, the check repeats every `unseenRetryMs`.
  unseenMs: 60_000, unseenRetryMs: 2_000,
  // After `/free`: ComfyUI unloads between prompts, so the next prompt waits until its worker has picked the flag up.
  freeSettleMs: 3_000,
  // Live previews: at most one a `previewMs`, the newest frame of each window (two a second).
  previewMs: 500,
}

type ComfyOutputFile = { filename: string; subfolder: string; type: string }
type ComfyHistoryEntry = {
  status?: { status_str?: string; completed?: boolean; messages?: [string, Record<string, unknown>][] }
  outputs?: Record<string, Record<string, unknown>>
}

async function request(url: string, init: RequestInit & { timeoutMs?: number } = {}): Promise<Response> {
  const { timeoutMs = TIMING.defaultMs, signal, ...rest } = init
  const timeout = AbortSignal.timeout(timeoutMs)
  return await fetch(url, { ...rest, signal: signal ? AbortSignal.any([signal, timeout]) : timeout })
}

async function json<T>(url: string, init: RequestInit & { timeoutMs?: number } = {}): Promise<T> {
  const response = await request(url, init)
  if (!response.ok) throw new Error(`ComfyUI ${new URL(url).pathname} answered ${response.status}.`)
  return await response.json() as T
}

function rejectionReason(body: Record<string, unknown>): string {
  const reasons: string[] = []
  const nodeErrors = (body.node_errors ?? {}) as Record<string, { class_type?: string; errors?: { message?: string; details?: string }[] }>
  for (const nodeError of Object.values(nodeErrors)) {
    for (const detail of nodeError.errors ?? []) reasons.push(`${nodeError.class_type ?? 'Node'}: ${detail.message ?? 'invalid'}${detail.details ? ` (${detail.details})` : ''}`)
  }
  if (reasons.length) return reasons.join('; ')
  const error = body.error as { message?: string } | undefined
  return error?.message ?? 'ComfyUI did not accept the workflow.'
}

function stageLabel(graph: Record<string, unknown>, nodeId: string, labels: Record<string, string>): string {
  const node = graph[nodeId] as { class_type?: string; _meta?: { title?: string } } | undefined
  if (!node) return 'Processing workflow'
  if (node._meta?.title) return node._meta.title
  return labels[node.class_type ?? ''] ?? (node.class_type ?? '').replace(/(?<=[a-z0-9])(?=[A-Z])|_/g, ' ')
}

function failureMessage(failure: Record<string, unknown> | null, graph: Record<string, unknown>, interrupted: boolean): string {
  const reason = typeof failure?.exception_message === 'string' && failure.exception_message.trim()
    ? failure.exception_message.trim()
    : interrupted ? 'ComfyUI interrupted the workflow.' : 'ComfyUI did not complete the workflow.'
  let nodeType = typeof failure?.node_type === 'string' ? failure.node_type : ''
  if (!nodeType && failure?.node_id !== undefined) nodeType = (graph[String(failure.node_id)] as { class_type?: string } | undefined)?.class_type ?? ''
  return `Generation ${interrupted ? 'interrupted' : 'failed'}${nodeType ? ` in ${nodeType}` : ''}: ${reason}`
}

/** Resolves on `wake()` or at `until` (never, when null); rejects when `signal` aborts. */
function createWaker(signal: AbortSignal) {
  let woken = false
  let resume: (() => void) | null = null
  return {
    wake() { woken = true; resume?.() },
    sleep(until: number | null) {
      if (woken) { woken = false; return Promise.resolve() }
      return new Promise<void>((done, fail) => {
        const finish = () => { resume = null; woken = false; if (timer) clearTimeout(timer); signal.removeEventListener('abort', abort); done() }
        const abort = () => { resume = null; if (timer) clearTimeout(timer); fail(signal.reason) }
        const timer = until === null ? null : setTimeout(finish, Math.max(0, until - Date.now()))
        resume = finish
        signal.addEventListener('abort', abort, { once: true })
        if (signal.aborted) abort()
      })
    },
  }
}

async function uploadImage(baseUrl: string, image: { name: string; data: string }, signal?: AbortSignal): Promise<string> {
  const bytes = Uint8Array.from(atob(image.data), (char) => char.codePointAt(0)!)
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))
  const hash = [...digest.slice(0, 8)].map((byte) => byte.toString(16).padStart(2, '0')).join('')
  const name = `${hash}-${image.name.replace(/[^A-Za-z0-9._-]/g, '_')}`
  const form = new FormData()
  form.append('image', new Blob([bytes], { type: 'image/png' }), name)
  form.append('overwrite', 'true')
  form.append('type', 'temp')
  form.append('subfolder', 'aistudio')
  const result = await json<{ name: string; subfolder?: string }>(`${baseUrl}/upload/image`, { method: 'POST', body: form, timeoutMs: TIMING.uploadMs, signal })
  return `${result.subfolder ? `${result.subfolder}/${result.name}` : result.name} [temp]`
}

/** Substitutes `<imageN>`-style placeholders the app leaves for uploaded names: image inputs arrive as `{ __upload: "<name>" }`. */
function resolveUploads(graph: Record<string, unknown>, uploaded: Record<string, string>): Record<string, unknown> {
  const resolved = structuredClone(graph) as Record<string, { inputs?: Record<string, unknown> }>
  for (const node of Object.values(resolved)) {
    if (!node.inputs) continue
    for (const [key, value] of Object.entries(node.inputs)) {
      if (value && typeof value === 'object' && '__upload' in (value as Record<string, unknown>)) {
        const token = (value as Record<string, unknown>).__upload as string
        if (!(token in uploaded)) throw new Error(`Job graph references an unresolved upload '${token}'.`)
        node.inputs[key] = uploaded[token]
      }
    }
  }
  return resolved
}

async function downloadOutput(baseUrl: string, file: ComfyOutputFile, signal?: AbortSignal, cap?: number): Promise<Uint8Array> {
  const query = new URLSearchParams({ filename: file.filename, subfolder: file.subfolder ?? '', type: file.type })
  const response = await request(`${baseUrl}/view?${query}`, { timeoutMs: TIMING.downloadMs, signal })
  if (!response.ok) throw new Error(`ComfyUI could not return ${file.filename} (${response.status}).`)
  // A declared length past the cap is refused before the body is read into memory.
  const declared = Number(response.headers.get('content-length'))
  if (cap !== undefined && Number.isFinite(declared) && declared > cap) {
    await response.body?.cancel().catch(() => {})
    throw new Error(`ComfyUI rejected the output: ${file.filename} takes the output past the ${cap} byte limit.`)
  }
  return new Uint8Array(await response.arrayBuffer())
}

/**
 * Unloads a worker's models and frees its memory (`POST /free`), then waits for ComfyUI to do it: the pool asks for this
 * when video takes a card other work ran on, so H3 gets the whole card. Best effort (H3 retries an out-of-memory take).
 */
export async function freeWorker(baseUrl: string, signal: AbortSignal, settleMs: number = TIMING.freeSettleMs): Promise<void> {
  await request(`${baseUrl}/free`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ unload_models: true, free_memory: true }), timeoutMs: TIMING.controlMs, signal }).catch(() => {})
  await new Promise((resolve) => setTimeout(resolve, settleMs))
  signal.throwIfAborted()
}

export async function cancelComfyPrompt(baseUrl: string, promptId: string): Promise<void> {
  const body = (value: unknown) => ({ method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(value), timeoutMs: TIMING.controlMs })
  await request(`${baseUrl}/queue`, body({ delete: [promptId] })).catch(() => {})
  await request(`${baseUrl}/interrupt`, body({ prompt_id: promptId })).catch(() => {})
}

function singleOutput(entry: ComfyHistoryEntry, node: string, kind: string): ComfyOutputFile {
  const files = entry.outputs?.[node]?.[kind]
  if (!Array.isArray(files) || files.length !== 1 || typeof files[0]?.filename !== 'string') throw new Error('The workflow did not produce exactly one image.')
  return files[0] as ComfyOutputFile
}

const MIME: Record<string, string> = { png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', webp: 'image/webp', json: 'application/json', mp4: 'video/mp4', webm: 'video/webm', gif: 'image/gif' }
const mimeOf = (filename: string) => MIME[filename.slice(filename.lastIndexOf('.') + 1).toLowerCase()] ?? 'application/octet-stream'

/** Every file the declared nodes list under the output's history key, in node then listing order. */
function listedOutputs(entry: ComfyHistoryEntry, output: ComfyJobPayload['output']): ComfyOutputFile[] {
  const listed: ComfyOutputFile[] = []
  for (const node of [output.node, ...output.nodes ?? []]) {
    const files = entry.outputs?.[node]?.[output.kind]
    if (files === undefined) continue
    if (!Array.isArray(files) || !files.every((file) => typeof file?.filename === 'string')) throw new Error(`The workflow listed malformed ${output.kind} for node ${node}.`)
    for (const file of files as ComfyOutputFile[]) listed.push({ filename: file.filename, subfolder: file.subfolder ?? '', type: file.type })
  }
  return listed
}

/**
 * Resolve the declared outputs of a finished prompt. `images` keeps today's exactly-one rule unless `many`;
 * `traces` fetches binary files under a byte cap and pairs a listed `<stem>.json` with its file; `files` returns
 * descriptors only and never calls /view; `videos` fetches binary like `images` (exactly one unless `many`) under a byte cap
 * (`maxBytes`, default DEFAULT_VIDEO_BYTES_MAX) with the file's extension giving the mime type. The history key is whatever the
 * workflow's `output.kind` names (core SaveVideo lists its file under `images` with `animated`; custom savers use `gifs`).
 */
async function collectOutputs(baseUrl: string, entry: ComfyHistoryEntry, output: ComfyJobPayload['output'], signal: AbortSignal): Promise<JobExecutionOutput[]> {
  const as = output.as ?? 'images'
  if (as === 'videos') {
    const listed = listedOutputs(entry, output)
    if (!listed.length) throw new Error(`The workflow produced no videos (no ${output.kind} listed).`)
    if (listed.length !== 1 && !output.many) throw new Error('The workflow did not produce exactly one video.')
    const cap = output.maxBytes ?? DEFAULT_VIDEO_BYTES_MAX
    let total = 0
    const videos: JobExecutionOutput[] = []
    for (const file of listed) {
      const bytes = await downloadOutput(baseUrl, file, signal, cap - total)
      total += bytes.length
      if (total > cap) throw new Error(`ComfyUI rejected the output: ${file.filename} takes the videos past the ${cap} byte limit.`)
      videos.push({ file: { ...file, size: bytes.length }, mime: mimeOf(file.filename), bytes })
    }
    return videos
  }
  if (as === 'images' && !output.many) {
    const file = singleOutput(entry, output.node, output.kind)
    return [{ file: { filename: file.filename, subfolder: file.subfolder ?? '', type: file.type }, mime: mimeOf(file.filename), bytes: await downloadOutput(baseUrl, file, signal) }]
  }
  const listed = listedOutputs(entry, output)
  if (!listed.length) throw new Error(`The workflow produced no ${as === 'images' ? 'images' : as === 'traces' ? 'trace files' : 'output files'}.`)
  if (as === 'files') return listed.map((file) => ({ file: { ...file }, mime: mimeOf(file.filename), bytes: new Uint8Array() }))
  const stem = (name: string) => name.replace(/\.[^./]+$/, '')
  const companions = new Map<string, ComfyOutputFile>()
  const mains: ComfyOutputFile[] = []
  if (as === 'traces') {
    const mainStems = new Set(listed.filter((file) => !file.filename.toLowerCase().endsWith('.json')).map((file) => `${file.subfolder}/${stem(file.filename)}`))
    for (const file of listed) {
      const key = `${file.subfolder}/${stem(file.filename)}`
      if (file.filename.toLowerCase().endsWith('.json') && mainStems.has(key)) companions.set(key, file)
      else mains.push(file)
    }
  } else mains.push(...listed)
  const cap = as === 'traces' ? output.maxBytes ?? DEFAULT_TRACE_BYTES_MAX : output.maxBytes ?? Infinity
  let total = 0
  const take = async (file: ComfyOutputFile) => {
    const bytes = await downloadOutput(baseUrl, file, signal)
    total += bytes.length
    if (total > cap) throw new Error(`ComfyUI rejected the output: ${file.filename} takes the ${as} past the ${cap} byte limit.`)
    return bytes
  }
  const outputs: JobExecutionOutput[] = []
  for (const file of mains) {
    const companionFile = companions.get(`${file.subfolder}/${stem(file.filename)}`)
    const bytes = await take(file)
    const result: JobExecutionOutput = { file: { ...file, size: bytes.length }, mime: mimeOf(file.filename), bytes }
    if (companionFile) result.companion = { filename: companionFile.filename, bytes: await take(companionFile) }
    outputs.push(result)
  }
  return outputs
}

/** One preview picture: when it came in, its mime type and its bytes. */
type PreviewImage = { at: number; mime: PreviewFrame['mime']; bytes: Uint8Array }

/**
 * The image in one of ComfyUI's binary websocket frames, or null for any other event. A frame starts with a 4-byte big-endian event
 * id. Event 1 is a preview: a 4-byte image type (1 JPEG, 2 PNG), then the image. Event 4 is a preview with metadata: a 4-byte JSON
 * length, the JSON (its `image_type` is the image's mime type) and the image; ComfyUI sends it only to a client that declares the
 * metadata feature. Events 2 and 3 are not images.
 */
function previewImage(frame: ArrayBuffer): Omit<PreviewImage, 'at'> | null {
  if (frame.byteLength < 8) return null
  const view = new DataView(frame)
  const event = view.getUint32(0)
  if (event === 1) {
    const code = view.getUint32(4)
    const mime = code === 1 ? 'image/jpeg' : code === 2 ? 'image/png' : null
    return mime ? { mime, bytes: new Uint8Array(frame, 8) } : null
  }
  if (event === 4) {
    const end = 8 + view.getUint32(4)
    if (frame.byteLength < end) return null
    let metadata: { image_type?: unknown } | null = null
    try { metadata = JSON.parse(new TextDecoder().decode(new Uint8Array(frame, 8, end - 8))) } catch { return null }
    const type = metadata?.image_type
    return type === 'image/jpeg' || type === 'image/png' ? { mime: type, bytes: new Uint8Array(frame, end) } : null
  }
  return null
}

/** Standard base64 of a picture's bytes, encoded in chunks so a large preview never overflows the arguments of `String.fromCharCode`. */
function base64(bytes: Uint8Array): string {
  let binary = ''
  for (let index = 0; index < bytes.length; index += 0x8000) binary += String.fromCharCode(...bytes.subarray(index, index + 0x8000))
  return btoa(binary)
}

/**
 * Thins one job's previews to the newest frame per `intervalMs`. The first goes out at once; a frame that comes within the window
 * waits for the window to end and replaces any older waiting frame. `close` sends a waiting frame now, so the job's last picture is
 * never lost, and drops every frame that comes after it.
 */
function previewThrottle(intervalMs: number, send: (image: PreviewImage) => void) {
  let waiting: PreviewImage | null = null
  let timer: ReturnType<typeof setTimeout> | null = null
  let sentAt = 0
  let open = true
  const flush = () => {
    if (timer !== null) clearTimeout(timer)
    timer = null
    const image = waiting
    if (!image) return
    waiting = null
    sentAt = Date.now()
    send(image)
  }
  return {
    push(image: PreviewImage) {
      if (!open) return
      waiting = image
      if (timer !== null) return
      const wait = sentAt + intervalMs - Date.now()
      if (wait > 0) timer = setTimeout(flush, wait)
      else flush()
    },
    close() {
      flush()
      open = false
    },
  }
}

export type ComfyJobOutcome = { bytes: Uint8Array; outputs: JobExecutionOutput[] }

/**
 * Upload images, submit the graph (prompt id assigned before the one POST),
 * follow it to a terminal state with no deadline, and download the declared
 * output(s): one image by default, or a list / trace files / descriptors only per `payload.output.as`. `onPromptId` lets the caller cancel the in-flight prompt.
 * Live previews reach `onPreview` as they come, thinned to two a second (the last one always goes out).
 */
export async function executeComfyJob(input: {
  payload: ComfyJobPayload
  /** The worker the pool gave the job. */
  baseUrl: string
  /** Free the worker's memory first (`freeWorker`). */
  clear?: boolean
  signal: AbortSignal
  onPromptId?: (promptId: string) => void
  onProgress?: (progress: JobProgress) => void
  /** Live previews, the newest frame of each window (`previewThrottle`). */
  onPreview?: (frame: PreviewFrame) => void
  /** Tests only: shorter waits. */
  timing?: Partial<typeof TIMING>
}): Promise<ComfyJobOutcome> {
  const { payload, signal } = input
  const timing = { ...TIMING, ...input.timing }
  const baseUrl = input.baseUrl
  const labels = payload.labels ?? {}
  if (input.clear) {
    input.onProgress?.({ stage: 'Freeing the card', value: 0, max: 0, queued: false })
    await freeWorker(baseUrl, signal, timing.freeSettleMs)
  }

  const uploaded: Record<string, string> = {}
  for (const image of payload.images) uploaded[image.name] = await uploadImage(baseUrl, image, signal)
  const graph = resolveUploads(payload.graph, uploaded)

  const clientId = crypto.randomUUID().replaceAll('-', '')
  const promptId = crypto.randomUUID()
  const progress: JobProgress = { stage: 'Queued', value: 0, max: 0, queued: true }
  let currentNode = ''
  type Outcome = { kind: 'failed' | 'interrupted'; failure: Record<string, unknown> | null }
  let outcome: Outcome | null = null
  const emit = () => input.onProgress?.({ ...progress })
  const setStage = (nodeId: string, stage: string) => {
    if (currentNode !== nodeId || progress.stage !== stage) { currentNode = nodeId; progress.stage = stage; progress.value = 0; progress.max = 0 }
    progress.queued = false
  }

  const waker = createWaker(signal)
  // What the next turn of the follow loop reads: set by socket events, the socket opening and timed checks.
  const due = { history: false, queue: false }
  const check = (history: boolean, queue: boolean) => { due.history ||= history; due.queue ||= queue; waker.wake() }
  // Previews go out as `onPreview` frames: the newest of each `previewMs` window (see previewThrottle).
  const previews = previewThrottle(timing.previewMs, (image) => input.onPreview?.({ at: image.at, mime: image.mime, data: base64(image.bytes) }))
  let socket: WebSocket | null = null
  let connected = false
  const connect = () => {
    try {
      const url = new URL(baseUrl)
      url.pathname = `${url.pathname.replace(/\/+$/, '')}/ws`
      url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
      url.searchParams.set('clientId', clientId)
      const opened = new WebSocket(url)
      // Previews are binary frames. This socket is the job's own (its clientId), so every frame on it belongs to this job, prompt id or not.
      opened.binaryType = 'arraybuffer'
      opened.onmessage = (message) => {
        if (message.data instanceof ArrayBuffer) {
          const image = previewImage(message.data)
          if (image) previews.push({ at: Date.now(), ...image })
          return
        }
        if (typeof message.data !== 'string') return
        let event: { type?: string; data?: Record<string, unknown> }
        try { event = JSON.parse(message.data) } catch { return }
        const data = event.data ?? {}
        // The queue changed (broadcast to every client): our position or start may have changed.
        if (event.type === 'status') return check(false, true)
        if (data.prompt_id !== promptId) return
        switch (event.type) {
          case 'execution_start': setStage('', 'Starting workflow'); break
          case 'executing':
            if (data.node !== null && data.node !== undefined) setStage(String(data.node), stageLabel(graph, String(data.node), labels))
            else if (!outcome) { setStage('', 'Finishing workflow'); check(true, false) }
            break
          case 'execution_cached': if (!currentNode) setStage('', 'Reusing cached stages'); break
          case 'execution_success': setStage('', 'Finishing workflow'); check(true, false); break
          case 'progress':
            if (data.node) setStage(String(data.node), stageLabel(graph, String(data.node), labels))
            if (typeof data.value === 'number' && typeof data.max === 'number' && data.max > 0) { progress.value = data.value; progress.max = data.max }
            break
          case 'execution_error': outcome = { kind: 'failed', failure: data }; waker.wake(); break
          case 'execution_interrupted': outcome = { kind: 'interrupted', failure: data }; waker.wake(); break
          default: return
        }
        emit()
      }
      // Whatever happened before the socket opened is read once it is open.
      opened.onopen = () => { if (socket === opened) { connected = true; check(true, true) } }
      opened.onclose = () => { if (socket === opened) { socket = null; connected = false; waker.wake() } }
      opened.onerror = () => {}
      socket = opened
    } catch { socket = null }
  }

  try {
    signal.throwIfAborted()
    connect()
    input.onPromptId?.(promptId)
    let unconfirmed = false
    let submitError = ''
    try {
      const response = await request(`${baseUrl}/prompt`, {
        method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ prompt: graph, client_id: clientId, prompt_id: promptId }),
        timeoutMs: timing.submitMs, signal,
      })
      const body = await response.json().catch(() => ({})) as Record<string, unknown>
      const nodeErrors = body.node_errors && Object.keys(body.node_errors as object).length > 0
      if ((!response.ok && response.status >= 400 && response.status < 500 && ![408, 429].includes(response.status)) || (!body.prompt_id && (body.error || nodeErrors))) {
        throw new Error(`ComfyUI rejected the workflow: ${rejectionReason(body)}`)
      }
      if (!body.prompt_id) unconfirmed = true
    } catch (error) {
      signal.throwIfAborted()
      if (error instanceof Error && error.message.startsWith('ComfyUI rejected')) throw error
      submitError = error instanceof Error ? error.message : String(error)
      console.warn(`[comfyui] submission of ${promptId} not acknowledged: ${submitError}`)
      unconfirmed = true
    }
    if (unconfirmed) { progress.stage = 'Checking submitted workflow'; emit() } else emit()
    const submittedAt = Date.now()
    let seen = !unconfirmed

    let nextPoll = 0
    let nextReconnect = Date.now() + timing.reconnectMs
    let nextUnseenCheck = submittedAt + timing.unseenMs
    let entry: ComfyHistoryEntry | null = null
    while (!entry) {
      signal.throwIfAborted()
      const ended = outcome as Outcome | null
      if (ended) throw new Error(failureMessage(ended.failure, graph, ended.kind === 'interrupted'))
      const now = Date.now()
      if (!socket && now >= nextReconnect) { connect(); nextReconnect = now + timing.reconnectMs }
      if (!connected && now >= nextPoll) { due.history = due.queue = true; nextPoll = now + timing.disconnectedPollMs }
      if (!seen && now >= nextUnseenCheck) { due.history = due.queue = true; nextUnseenCheck = now + timing.unseenRetryMs }
      if (due.history) {
        due.history = false
        try {
          const history = await json<Record<string, ComfyHistoryEntry>>(`${baseUrl}/history/${promptId}`, { timeoutMs: timing.historyMs, signal })
          const found = history[promptId]
          if (found) seen = true
          const status = found?.status
          const terminalMessage = status?.messages?.some(([type]) => type === 'execution_error' || type === 'execution_interrupted')
          if (found && ((status?.status_str === 'success' && status.completed) || ['error', 'failed', 'interrupted'].includes(status?.status_str ?? '') || terminalMessage)) {
            if (status?.status_str === 'success' && status.completed) { entry = found; break }
            const message = status?.messages?.findLast(([type]) => type === 'execution_error' || type === 'execution_interrupted')
            const interrupted = status?.status_str === 'interrupted' || message?.[0] === 'execution_interrupted'
            throw new Error(failureMessage(message?.[1] ?? null, graph, interrupted))
          }
        } catch (error) {
          signal.throwIfAborted()
          if (error instanceof Error && error.message.startsWith('Generation ')) throw error
        }
      }
      if (due.queue) {
        due.queue = false
        try {
          const queue = await json<{ queue_running?: unknown[][]; queue_pending?: unknown[][] }>(`${baseUrl}/queue`, { timeoutMs: timing.queueMs, signal })
          const running = (queue.queue_running ?? []).some((item) => item[1] === promptId)
          const pending = [...(queue.queue_pending ?? [])].sort((a, b) => Number(a[0]) - Number(b[0]))
          const index = pending.findIndex((item) => item[1] === promptId)
          if (running || index >= 0) seen = true
          else if (!seen && Date.now() - submittedAt >= timing.unseenMs) throw new Error(`ComfyUI never received the workflow${submitError ? ` (${submitError})` : ''}.`)
          // Left the queue: its history holds the outcome.
          else if (seen) due.history = true
          if (running && progress.queued) { progress.queued = false; progress.stage = connected ? 'Running' : 'Running (status polling)'; emit() }
          else if (index >= 0) {
            const ahead = (queue.queue_running ?? []).length + index
            progress.queued = true
            progress.stage = `Queued (${ahead} ${ahead === 1 ? 'job' : 'jobs'} ahead)`
            emit()
          }
        } catch (error) {
          signal.throwIfAborted()
          if (error instanceof Error && error.message.startsWith('ComfyUI never received')) throw error
        }
      }
      if (due.history || due.queue) continue
      // Connected: sleep until the socket reports something (or the unseen deadline). Disconnected: until the next
      // poll or reconnect attempt.
      const deadlines = [...!seen ? [nextUnseenCheck] : [], ...!connected ? [nextPoll, ...!socket ? [nextReconnect] : []] : []]
      await waker.sleep(deadlines.length ? Math.min(...deadlines) : null)
    }
    const outputs = await collectOutputs(baseUrl, entry, payload.output, signal)
    return { bytes: outputs[0].bytes, outputs }
  } finally {
    // The last picture still waiting goes out before the job ends; no preview comes after it.
    previews.close()
    const open = socket as WebSocket | null
    socket = null
    try { open?.close() } catch { /* already closed */ }
  }
}
