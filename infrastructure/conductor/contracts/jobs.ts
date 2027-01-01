/**
 * Conductor's execution-job contract: local engine lanes (ComfyUI) and
 * their jobs, separate from the cloud-provider model-request queue in
 * `server/types.ts`/`server/queue.ts`. Dependency-free, same pattern as
 * `policy.ts`: the desktop app imports these types (type-only) from here.
 *
 * Routes (see `server/handler.ts`; same bearer auth as every other route):
 *   POST   /jobs                     JobSubmitRequest → JobRecord (idempotent by id)
 *   GET    /jobs/:id?workspace=      JobRecord (404 if unknown or not owned by that workspace)
 *   POST   /jobs/:id/cancel          { workspaceId } → JobRecord (cascades to children)
 *   GET    /jobs?workspace=          JobQueueView (own jobs in full, others only as a count)
 *   GET    /jobs/:id/output?workspace=[&index=n][&part=companion] raw bytes of a finished job's output (comfyui: the
 *          `index`th fetched file, default 0, or its companion JSON). A `files` job has no bytes: 404.
 *   GET    /jobs/events?workspace=    SSE: `jobs` events (JobQueueView JSON) on every change,
 *          plus a `: ping` comment on policy.queue.sseHeartbeatMs. Mirrors /queue/events but scoped to jobs.
 *   POST   /workspaces/:id/seal      cancel every job (and their children) owned by that workspace
 */

/**
 * The kind of work a job is, which decides where it may run. `comfyui`: ComfyUI work any card runs (pictures, edits,
 * enhance, Model Studio renders, music); `comfyui-video`: video, which runs only on the video-first card and goes ahead of
 * every waiting `comfyui` job; `media`: the FFmpeg media service (infrastructure/media); `engine`: one run of a
 * one-shot engine container (infrastructure/engines) on a whole card; `anatomy`: the CPU anatomy worker (infrastructure/anatomy), one job at a time.
 *
 * Conductor's pool (server/jobs/pool.ts) gives a job its worker when one frees up.
 */
export type JobLane = 'comfyui' | 'comfyui-video' | 'media' | 'engine' | 'blender' | 'anatomy'
export const JOB_LANES: readonly JobLane[] = ['comfyui', 'comfyui-video', 'media', 'engine', 'blender', 'anatomy']
export type JobState = 'queued' | 'running' | 'done' | 'failed' | 'cancelled'

/**
 * The two ComfyUI containers, which run the same work: `comfyui-video` is the video-first card (video runs only there, and
 * any other job takes it while no video waits), `comfyui` the other card. With the video engine turned off, `comfyui` runs
 * everything, video included.
 */
export type ComfyWorker = 'comfyui' | 'comfyui-video'
export const COMFY_WORKERS: readonly ComfyWorker[] = ['comfyui-video', 'comfyui']

/** One image to upload before submission; `data` is base64 (JSON-transportable, bounded by the body-size policy). */
export type ComfyJobImage = { name: string; data: string }

/**
 * What a ComfyUI job returns. `videos`: like `images` (exactly one file unless `many`), capped by `maxBytes` (default
 * DEFAULT_VIDEO_BYTES_MAX); the `output.kind` names the history key the workflow's save node lists (core SaveVideo: `images`).
 * `images` (the default): fetched through /view, exactly one file unless `many`. `traces`:
 * fetched the same way as binary, capped by `maxBytes` (all files plus companions), a listed `<stem>.json` kept as the
 * file's companion. `files`: only descriptors come back, the bytes are never fetched.
 */
export type ComfyOutputType = 'images' | 'traces' | 'files' | 'videos'

/** Default cap for `videos` outputs when the job names none. */
export const DEFAULT_VIDEO_BYTES_MAX = 1_073_741_824

/** Default and ceiling-free cap for `traces` when the job names none (the studio policy's `trace.bytesMax`). */
export const DEFAULT_TRACE_BYTES_MAX = 33_554_432

/** One output file ComfyUI wrote: where it lives and, once known, how large it is. */
export type JobOutputFile = { filename: string; subfolder: string; type: string; size?: number }

/** One entry of a finished job's output list; `index` addresses it on `GET /jobs/:id/output`. */
export type JobOutputItem = JobOutputFile & { index: number; /** Filename of the companion JSON fetched with it (traces only); read with `part=companion`. */ companion?: string }

export type ComfyJobPayload = {
  kind: 'comfyui'
  /** Already-compiled API graph (placeholders resolved, optional nodes dropped) — workflow-template loading stays app-side. */
  graph: Record<string, unknown>
  images: ComfyJobImage[]
  /**
   * The node that produces the output and the history key it lists files under (`images` for SaveImage-style nodes).
   * `as` is the declared kind (default `images`); `many` lets the workflow list several files (returned as a list, in
   * order) instead of exactly one; `nodes` adds further nodes whose files join the list; `maxBytes` caps `traces`.
   */
  output: { node: string; kind: string; as?: ComfyOutputType; many?: boolean; nodes?: string[]; maxBytes?: number }
  /** Optional node-class-type → human label map for progress text (falls back to a humanized class_type). */
  labels?: Record<string, string>
}

/**
 * A media service job (infrastructure/media/contracts/api.ts): the app uploads the job's scratch files first, Conductor
 * submits `spec` under the job's own id, follows it, and lists the service's outputs (scratch names the app downloads and
 * then deletes). `mediaUrl` is where Conductor reaches the service.
 */
export type MediaJobPayload = {
  kind: 'media'
  mediaUrl: string
  spec: import('../../media/contracts/api.ts').MediaJobSpec
  /** Optional op label for progress text ("Assembling the film"). */
  label?: string
}

/** The card an engine job runs on: `fast` the strongest card, `other` the second one, `cpu` none (it starts at once). */
export type EngineCard = 'fast' | 'other' | 'cpu'
export const ENGINE_CARDS: readonly EngineCard[] = ['fast', 'other', 'cpu']

/**
 * One run of an engine image (`aistudio-engine-<engine>:local`, infrastructure/engines). Its `folder` under the engines' jobs root is
 * mounted as `/job`: the app wrote `/job/in` before submitting and reads `/job/out` after. The container exits when the tool ends, so
 * its card is free again at once. `live`: it keeps serving on this port on the stack's network until the job is cancelled.
 */
export type EngineJobPayload = {
  kind: 'engine'
  engine: string
  tool: string
  folder: string
  card: EngineCard
  /** Progress text before the tool's first line ("Building the shape"). */
  label?: string
  live?: { port: number; route: string }
}

/**
 * An anatomy worker job (infrastructure/anatomy/contracts/api.ts): the app uploads the job's scratch files first, Conductor
 * posts the op under the job's own id, follows it, and lists the files it wrote (scratch names the app downloads and then
 * deletes). `anatomyUrl` is where Conductor reaches the service.
 */
export type AnatomyJobPayload = {
  kind: 'anatomy'
  anatomyUrl: string
  op: string
  params: Record<string, unknown>
  /** The scratch files the op reads, uploaded under the job id before submission. */
  inputs: string[]
  /** Optional label for progress text while the job waits. */
  label?: string
}

export type JobPayload = ComfyJobPayload | MediaJobPayload | EngineJobPayload | import('../../blender/contracts/api.ts').BlenderJobPayload | AnatomyJobPayload

export type JobSubmitRequest = {
  /** Caller-supplied stable id: submitting the same id twice reuses the one job, never double-runs it. */
  id: string
  workspaceId: string
  /** An agent turn's tool-call/image-run children name their turn's job id here; cancelling the parent cascades. */
  parentId?: string | null
  lane: JobLane
  /** A ComfyUI job only: run on this worker alone (ignored when it is not an enabled pool worker). */
  worker?: ComfyWorker
  payload: JobPayload
}

export type JobProgress = { stage: string; value: number; max: number; queued: boolean }

export type JobRecord = {
  id: string
  workspaceId: string
  parentId: string | null
  lane: JobLane
  /** The ComfyUI container running or that ran the job, set when it starts; null while it waits and for media jobs. */
  worker: ComfyWorker | null
  /** The card an engine job runs or ran on, by name, set when it starts. */
  card?: string
  state: JobState
  queuedAt: number
  startedAt: number | null
  finishedAt: number | null
  progress: JobProgress | null
  error: string | null
  /** True when the failure is Conductor-side (unreachable engine, lost connection) rather than a workflow rejection — the app can offer Retry. */
  retryable: boolean
  /** True once a 'done' job's output has been fetched via GET /jobs/:id/output (informational; output stays retrievable until retention evicts it). */
  collected: boolean
  /** A done comfyui job's outputs in order (absent for jobs not finished). Bytes are fetched per `index`; `files` jobs have none to fetch. */
  outputs?: JobOutputItem[]
  /** A done media `probe` job's result (its stream and container facts); such a job has no outputs to fetch. */
  probe?: import('../../media/contracts/api.ts').MediaProbe
}

/**
 * One kind of work across every workspace: how many run and wait. `capacity`: the workers that can run it now (ComfyUI
 * work: the cards that are up; video: 1).
 */
export type JobLaneView = { lane: JobLane; capacity: number; running: number; queued: number }

/**
 * One ComfyUI container: whether the pool can give it work (`up`: healthy), whether it is the one that runs video, and the
 * kind of job it runs now (null: idle).
 */
export type JobWorkerView = { worker: ComfyWorker; up: boolean; video: boolean; running: Exclude<JobLane, 'media'> | null }

/** One GPU as the job pool sees it: `fast` is the strongest card, `running` the engine job holding it, `queued` the engine jobs waiting for it. */
export type JobCardView = { id: string; name: string; fast: boolean; running: string | null; queued: number }

/** In-memory usage counters (reset on restart). Shared by the job view (own workspace) and the proxy queue snapshot (per provider). */
export type UsageCounters = {
  /** Final attempts (requests or jobs). */
  requests: number
  failed: number
  /** 429 responses seen, including retried attempts. */
  throttled: number
  inputTokens: number
  outputTokens: number
  /** Sum of provider-reported cost; 0 when providers report none. */
  costUsd: number
}

export type JobQueueView = {
  at: number
  lanes: JobLaneView[]
  /** The ComfyUI containers, video-first first. */
  workers: JobWorkerView[]
  /** The GPUs, the fast one first. */
  cards: JobCardView[]
  /** This workspace's jobs, oldest first. */
  own: JobRecord[]
  /** Other workspaces' queued jobs ahead of this one's own queued jobs — count only, never their content. */
  othersAhead: number
  /** This workspace's own usage across relayed requests and jobs; never another workspace's. */
  usage: UsageCounters
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

function text(value: unknown, field: string): string {
  if (typeof value !== 'string' || !value.trim()) throw new Error(`${field} must contain text.`)
  return value
}

function parseMediaPayload(payload: Record<string, unknown>): MediaJobPayload {
  if (payload.kind !== 'media') throw new Error('The media lane takes a "media" payload.')
  const mediaUrl = text(payload.mediaUrl, 'payload.mediaUrl')
  if (!isRecord(payload.spec) || typeof payload.spec.op !== 'string' || !payload.spec.op.trim()) throw new Error('payload.spec must be a JSON object with an op.')
  if (payload.label !== undefined && typeof payload.label !== 'string') throw new Error('payload.label must be text.')
  return { kind: 'media', mediaUrl, spec: payload.spec as MediaJobPayload['spec'], ...payload.label !== undefined && { label: payload.label } }
}

/** The two Blender tools a job may name: one still plate of a set, or a whole shot's previz over every frame. */
function parseBlenderPayload(payload: Record<string, unknown>): import('../../blender/contracts/api.ts').BlenderJobPayload {
  if (payload.kind !== 'blender') throw new Error('The blender lane takes a "blender" payload.')
  const blenderUrl = text(payload.blenderUrl, 'payload.blenderUrl')
  const tool = payload.tool === undefined ? 'render_set' : payload.tool
  // any other tool (render_character, bake_surface, …) carries its own arguments, checked by the Blender service's own schema
  if (payload.arguments !== undefined) {
    const named = text(tool, 'payload.tool')
    if (!/^[a-z][a-z0-9_]{0,63}$/.test(named)) throw new Error('payload.tool must be a tool name.')
    if (!isRecord(payload.arguments)) throw new Error('payload.arguments must be a JSON object.')
    return { kind: 'blender', blenderUrl, tool: named, arguments: payload.arguments }
  }
  if (tool !== 'render_set' && tool !== 'render_shot') throw new Error('payload.tool must be "render_set" or "render_shot", or name a tool with its own arguments.')
  // a payload that named no tool is the set renderer's and goes through as it came (the job submitter defaults the tool)
  const named: { tool?: 'render_set' } = payload.tool === undefined ? {} : { tool: 'render_set' }
  const spec = payload.spec
  if (!isRecord(spec)) throw new Error('payload.spec must be a JSON object.')
  if (typeof spec.width !== 'number' || !Number.isFinite(spec.width) || spec.width < 16) throw new Error('payload.spec.width must be a positive number.')
  if (typeof spec.height !== 'number' || !Number.isFinite(spec.height) || spec.height < 16) throw new Error('payload.spec.height must be a positive number.')
  if (!isRecord(spec.camera)) throw new Error('payload.spec.camera must be an object.')
  if (!isRecord(spec.floor)) throw new Error('payload.spec.floor must be an object.')
  if (tool === 'render_shot') {
    if (!Array.isArray(spec.pieces)) throw new Error('payload.spec.pieces must be a list.')
    if (!Array.isArray(spec.people)) throw new Error('payload.spec.people must be a list.')
    if (!Array.isArray(spec.camera.keys)) throw new Error('payload.spec.camera.keys must be a list.')
    if (typeof spec.frames !== 'number' || !Number.isFinite(spec.frames) || spec.frames < 1) throw new Error('payload.spec.frames must be a positive number.')
    return { kind: 'blender', blenderUrl, tool, spec: spec as import('../../blender/contracts/api.ts').BlenderShotSpec }
  }
  if (!Array.isArray(spec.boxes)) throw new Error('payload.spec.boxes must be a list.')
  return { kind: 'blender', blenderUrl, ...named, spec: spec as import('../../blender/contracts/api.ts').BlenderSetSpec }
}

function parseAnatomyPayload(payload: Record<string, unknown>): AnatomyJobPayload {
  if (payload.kind !== 'anatomy') throw new Error('The anatomy lane takes an "anatomy" payload.')
  const anatomyUrl = text(payload.anatomyUrl, 'payload.anatomyUrl')
  const op = text(payload.op, 'payload.op')
  if (!isRecord(payload.params)) throw new Error('payload.params must be a JSON object.')
  if (!Array.isArray(payload.inputs) || !payload.inputs.every((name) => typeof name === 'string' && name.trim() !== '')) throw new Error('payload.inputs must be a list of file names.')
  if (payload.label !== undefined && typeof payload.label !== 'string') throw new Error('payload.label must be text.')
  return { kind: 'anatomy', anatomyUrl, op, params: payload.params, inputs: payload.inputs as string[], ...payload.label !== undefined && { label: payload.label } }
}

const ENGINE_NAME = /^[a-z0-9][a-z0-9-]{0,40}$/
const ENGINE_TOOL = /^[a-z0-9][a-z0-9_-]{0,60}$/
const ENGINE_FOLDER = /^[A-Za-z0-9][A-Za-z0-9_-]{0,120}$/

function parseEnginePayload(payload: Record<string, unknown>): EngineJobPayload {
  if (payload.kind !== 'engine') throw new Error('The engine lane takes an "engine" payload.')
  const engine = text(payload.engine, 'payload.engine')
  const tool = text(payload.tool, 'payload.tool')
  const folder = text(payload.folder, 'payload.folder')
  if (!ENGINE_NAME.test(engine)) throw new Error('payload.engine must be an engine name.')
  if (!ENGINE_TOOL.test(tool)) throw new Error('payload.tool must be a tool name.')
  if (!ENGINE_FOLDER.test(folder)) throw new Error('payload.folder must be a folder name.')
  if (!ENGINE_CARDS.includes(payload.card as EngineCard)) throw new Error('payload.card must be "fast", "other" or "cpu".')
  if (payload.label !== undefined && typeof payload.label !== 'string') throw new Error('payload.label must be text.')
  let live: EngineJobPayload['live']
  if (payload.live !== undefined) {
    if (!isRecord(payload.live) || !Number.isInteger(payload.live.port) || typeof payload.live.route !== 'string' || !ENGINE_TOOL.test(payload.live.route)) throw new Error('payload.live must name a port and a route.')
    live = { port: payload.live.port as number, route: payload.live.route }
  }
  return { kind: 'engine', engine, tool, folder, card: payload.card as EngineCard, ...payload.label !== undefined && { label: payload.label }, ...live && { live } }
}

/** Minimal structural validation (not a full schema): enough to reject malformed submissions safely. */
export function parseJobSubmitRequest(value: unknown): JobSubmitRequest {
  if (!isRecord(value)) throw new Error('A job submission must be a JSON object.')
  const id = text(value.id, 'id')
  const workspaceId = text(value.workspaceId, 'workspaceId')
  const parentId = value.parentId === undefined || value.parentId === null ? null : text(value.parentId, 'parentId')
  if (!JOB_LANES.includes(value.lane as JobLane)) throw new Error('lane must be "comfyui", "comfyui-video", "media", "engine", "blender" or "anatomy".')
  const lane = value.lane as JobLane
  if (value.worker !== undefined && value.worker !== null && !COMFY_WORKERS.includes(value.worker as ComfyWorker)) throw new Error('worker must be "comfyui" or "comfyui-video".')
  const worker = value.worker as ComfyWorker | undefined | null
  const payload = value.payload
  if (!isRecord(payload)) throw new Error('payload must be a JSON object.')
  if (lane === 'media') return { id, workspaceId, parentId, lane, payload: parseMediaPayload(payload) }
  if (lane === 'engine') return { id, workspaceId, parentId, lane, payload: parseEnginePayload(payload) }
  if (lane === 'blender') return { id, workspaceId, parentId, lane, payload: parseBlenderPayload(payload) }
  if (lane === 'anatomy') return { id, workspaceId, parentId, lane, payload: parseAnatomyPayload(payload) }
  if (payload.kind !== 'comfyui') throw new Error('Unsupported job payload kind.')
  if (!isRecord(payload.graph)) throw new Error('payload.graph must be a JSON object.')
  if (!Array.isArray(payload.images) || !payload.images.every((image) => isRecord(image) && typeof image.name === 'string' && typeof image.data === 'string')) {
    throw new Error('payload.images must be a list of { name, data }.')
  }
  const output = payload.output
  if (!isRecord(output) || typeof output.node !== 'string' || typeof output.kind !== 'string') throw new Error('payload.output must name a node and kind.')
  if (output.as !== undefined && output.as !== 'images' && output.as !== 'traces' && output.as !== 'files' && output.as !== 'videos') throw new Error('payload.output.as must be "images", "traces", "files" or "videos".')
  if (output.many !== undefined && typeof output.many !== 'boolean') throw new Error('payload.output.many must be a boolean.')
  if (output.nodes !== undefined && (!Array.isArray(output.nodes) || !output.nodes.every((node) => typeof node === 'string'))) throw new Error('payload.output.nodes must be a list of node ids.')
  if (output.maxBytes !== undefined && (typeof output.maxBytes !== 'number' || !Number.isFinite(output.maxBytes) || output.maxBytes <= 0)) throw new Error('payload.output.maxBytes must be a positive number.')
  const labels = payload.labels
  if (labels !== undefined && (!isRecord(labels) || !Object.values(labels).every((entry) => typeof entry === 'string'))) throw new Error('payload.labels must map class types to strings.')
  return {
    id, workspaceId, parentId, lane, ...worker && { worker },
    payload: {
      kind: 'comfyui', graph: payload.graph as Record<string, unknown>,
      images: payload.images as ComfyJobImage[], output: {
        node: output.node, kind: output.kind,
        ...output.as !== undefined && { as: output.as as ComfyOutputType }, ...output.many !== undefined && { many: output.many },
        ...output.nodes !== undefined && { nodes: output.nodes as string[] }, ...output.maxBytes !== undefined && { maxBytes: output.maxBytes },
      },
      labels: labels as Record<string, string> | undefined,
    },
  }
}
