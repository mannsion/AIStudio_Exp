import type { QueueAction } from '~/lib/ai-queue/api'
import bootstrap from '../../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }
import type { AgentSessionWork, ImageRunWork, ProxyAgentRun, ProxyLane, ProxyRequest, ProxySession, WorkQueue, JobWorkerView } from '~/lib/ai-queue/types'

/** ai-queue/types.ts does not re-export RequestState; derive it from ProxyRequest instead of reaching past that file. */
type ReqState = ProxyRequest['state']

/**
 * Pure helpers behind the AI queue window: counting, grouping, filtering and
 * labelling. Kept free of React/data-fetching so they are easy to unit test
 * (see tests/ai-queue/queue-model.test.ts); queue-view.tsx renders with them.
 */

export type QueueFilter = 'active' | 'all'

// --- summary / badge counts -------------------------------------------------

export type QueueCounts = { running: number; waiting: number }

/** Running (in progress right now) vs. waiting (behind something else) across proxy requests, agent turns/queues and image runs. */
export function queueCounts(data: WorkQueue): QueueCounts {
  let running = 0
  let waiting = 0
  if (data.proxy.ok) {
    for (const request of data.proxy.requests) {
      if (request.state === 'running' || request.state === 'streaming') running++
      else if (request.state === 'queued') waiting++
    }
    for (const run of data.proxy.runs) if (run.state === 'running') running++
  }
  for (const agent of data.agents) {
    if (agent.turn?.running) running++
    waiting += agent.queued.length
  }
  for (const image of data.images) if (image.job.running) running++
  return { running, waiting }
}

/** "3 running · 2 waiting", or "Idle" when nothing is in flight. */
export function queueSummaryText(counts: QueueCounts): string {
  if (counts.running === 0 && counts.waiting === 0) return 'Idle'
  return `${counts.running} running · ${counts.waiting} waiting`
}

/** Total active items, for the top bar badge (hidden at 0). */
export function queueBadgeCount(data: WorkQueue): number {
  const counts = queueCounts(data)
  return counts.running + counts.waiting
}

/** Whether anything is running right now (drives the top bar's animated indicator). */
export function queueIsBusy(data: WorkQueue): boolean {
  return queueCounts(data).running > 0
}

// --- requests: active/finished, grouping, labelling -------------------------

const ACTIVE_REQUEST_STATES: ReadonlySet<ReqState> = new Set(['queued', 'running', 'streaming'])

export function isRequestActive(state: ReqState): boolean {
  return ACTIVE_REQUEST_STATES.has(state)
}

/** Active filter: active requests only. All filter: active requests plus the most recent finished ones, capped. */
export function visibleRequests(requests: ProxyRequest[], filter: QueueFilter, finishedCap: number): ProxyRequest[] {
  const active = requests.filter((request) => isRequestActive(request.state))
  if (filter === 'active') return active
  const finished = requests.filter((request) => !isRequestActive(request.state)).slice(0, finishedCap)
  return [...active, ...finished]
}

/** Proxy agent runs for the filter: running ones only for 'active'. */
export function visibleRuns(runs: ProxyAgentRun[], filter: QueueFilter): ProxyAgentRun[] {
  return filter === 'active' ? runs.filter((run) => run.state === 'running') : runs
}

const REQUEST_STATE_LABEL: Record<ReqState, string> = {
  queued: 'Queued', running: 'Running', streaming: 'Streaming',
  done: 'Done', failed: 'Failed', cancelled: 'Cancelled', dropped: 'Dropped',
}

/** The state pill's text: a queued request shows its place in line instead of the word "Queued". */
export function requestStateLabel(request: Pick<ProxyRequest, 'state' | 'position'>): string {
  if (request.state === 'queued' && request.position != null) return `#${request.position} in line`
  return REQUEST_STATE_LABEL[request.state]
}

/** Who asked for a request: an agent's label, a proxy-side agent run, or nothing (plain app call). */
export function requestSessionLabel(request: ProxyRequest, sessions: ProxySession[]): string | null {
  if (request.origin.kind === 'agent') return `proxy agent: ${request.origin.agent}`
  if (!request.sessionId) return null
  return sessions.find((session) => session.id === request.sessionId)?.label ?? null
}

/** "waiting 3s" / "running 12s" / "took 4s", against a caller-supplied now (so it can tick live). */
export function requestTiming(request: ProxyRequest, now: number, formatElapsed: (ms: number) => string): string {
  if (request.state === 'queued') return `waiting ${formatElapsed(now - request.queuedAt)}`
  if (request.finishedAt != null) return `took ${formatElapsed(request.finishedAt - (request.startedAt ?? request.queuedAt))}`
  if (request.startedAt != null) return `running ${formatElapsed(now - request.startedAt)}`
  return formatElapsed(now - request.queuedAt)
}

function tokenCount(value: number) {
  return value >= 1000 ? `${(value / 1000).toFixed(1)}k` : String(value)
}

/** "1.2k in · 340 out", or null when the provider reported no usage. */
export function formatUsage(usage: ProxyRequest['usage']): string | null {
  if (!usage || (usage.input == null && usage.output == null)) return null
  const part = (value: number | null) => value == null ? '—' : tokenCount(value)
  return `${part(usage.input)} in · ${part(usage.output)} out`
}

export const agentSessionIds = (agents: AgentSessionWork[]): Set<string> => new Set(agents.map((agent) => agent.sessionId))

/** A session's own requests, for nesting under its agent card. */
export function requestsForSession(requests: ProxyRequest[], sessionId: string): ProxyRequest[] {
  return requests.filter((request) => request.sessionId === sessionId)
}

/** Requests not owned by any agent card shown in this window. */
export function unassignedRequests(requests: ProxyRequest[], agentIds: Set<string>): ProxyRequest[] {
  return requests.filter((request) => !(request.sessionId && agentIds.has(request.sessionId)))
}

export type LaneGroup = { provider: string; label: string; requests: ProxyRequest[] }

/** Groups requests by provider lane, ordered like the lanes strip (unknown providers, if any, trail at the end). */
export function groupRequestsByLane(requests: ProxyRequest[], lanes: ProxyLane[]): LaneGroup[] {
  const byProvider = new Map<string, ProxyRequest[]>()
  for (const request of requests) {
    const list = byProvider.get(request.provider)
    if (list) list.push(request)
    else byProvider.set(request.provider, [request])
  }
  const order = [...lanes.map((lane) => lane.provider), ...byProvider.keys()]
  const seen = new Set<string>()
  const groups: LaneGroup[] = []
  for (const provider of order) {
    if (seen.has(provider) || !byProvider.has(provider)) continue
    seen.add(provider)
    groups.push({ provider, label: lanes.find((lane) => lane.provider === provider)?.label ?? provider, requests: byProvider.get(provider)! })
  }
  return groups
}

/** Lane chip mode: "per model · N boxes", "parallel · up to N", or "one at a time". */
export function laneModeLabel(lane: ProxyLane): string {
  if (lane.modelConcurrency) {
    return lane.poolSize !== undefined && lane.poolSize !== null
      ? `per model · ${lane.poolSize} ${lane.poolSize === 1 ? 'box' : 'boxes'}`
      : 'per model'
  }
  return lane.parallel ? `parallel · up to ${lane.limit}` : 'one at a time'
}

// --- agents -------------------------------------------------------------

export function isAgentActive(agent: AgentSessionWork): boolean {
  return Boolean(agent.turn?.running) || agent.queued.length > 0
}

export function visibleAgents(agents: AgentSessionWork[], filter: QueueFilter): AgentSessionWork[] {
  return filter === 'active' ? agents.filter(isAgentActive) : agents
}

/** What the turn's activity line says: the live activity, or a phase-appropriate placeholder. */
export function turnActivityLabel(turn: NonNullable<AgentSessionWork['turn']>): string {
  if (turn.activity) return turn.activity
  switch (turn.phase) {
    case 'queued': return 'Waiting for the agent runtime…'
    case 'compacting': return 'Summarizing the earlier conversation…'
    case 'thinking': return 'Thinking…'
    case 'working': return 'Working…'
    case 'complete': return 'Done'
    case 'cancelled': return 'Stopped'
    case 'error': return 'Failed'
  }
}

// --- image runs -----------------------------------------------------------

export function isImageActive(image: ImageRunWork): boolean {
  return image.job.running
}

/** Active filter: running runs only. All filter: running runs plus the most recently finished, capped. */
export function visibleImages(images: ImageRunWork[], filter: QueueFilter, finishedCap: number): ImageRunWork[] {
  const active = images.filter(isImageActive)
  if (filter === 'active') return active
  const finished = images.filter((image) => !isImageActive(image))
    .sort((a, b) => (b.job.finishedAt ?? 0) - (a.job.finishedAt ?? 0))
    .slice(0, finishedCap)
  return [...active, ...finished]
}

// --- engine lanes -----------------------------------------------------------

/** A Conductor job lane's name: the kind of work it carries (pictures any card runs, video, media). */
export function jobLaneLabel(lane: string): string {
  switch (lane) {
    case 'comfyui': return 'Pictures'
    case 'comfyui-video': return 'Video'
    case 'media': return 'Media'
    case 'engine': return '3D engines'
    case 'blender': return 'Blender renders'
    case 'anatomy': return 'Anatomy'
    default: return lane
  }
}

/** A ComfyUI container's name: the catalog label of its service (Image engine, Video engine). */
export function workerLabel(worker: string): string {
  return bootstrap.services.find((service) => service.id === worker)?.label ?? worker
}

/** A ComfyUI container with its GPU: "Image engine · NVIDIA GeForce RTX 4090", or its name alone when the GPU is unknown. */
export function workerOnGpu(worker: string, gpus: Record<string, string>): string {
  const gpu = gpus[worker]
  return gpu ? `${workerLabel(worker)} · ${gpu}` : workerLabel(worker)
}

/** What a ComfyUI container is doing: off (not healthy), video, picture work, standing aside for a 3D engine on its card, or idle. */
export function workerDoing(view: JobWorkerView): 'off' | 'video' | 'picture' | 'engine' | 'idle' {
  if (!view.up) return 'off'
  if (view.running === 'engine') return 'engine'
  if (view.running === 'comfyui-video') return 'video'
  if (view.running === 'comfyui') return 'picture'
  return 'idle'
}

// --- pending-action matching ------------------------------------------------

/** Structural equality for QueueAction, so a row can tell "my button" from "some other button" apart while an action is in flight. */
export function actionsEqual(a: QueueAction, b: QueueAction): boolean {
  if (a.kind !== b.kind) return false
  switch (a.kind) {
    case 'stop-agent': return b.kind === 'stop-agent' && a.sessionId === b.sessionId
    case 'cancel-queued': return b.kind === 'cancel-queued' && a.sessionId === b.sessionId && a.messageId === b.messageId
    case 'cancel-request': return b.kind === 'cancel-request' && a.requestId === b.requestId
    case 'remove-request': return b.kind === 'remove-request' && a.requestId === b.requestId
    case 'cancel-proxy-session': return b.kind === 'cancel-proxy-session' && a.sessionId === b.sessionId
    case 'flush': return b.kind === 'flush' && a.provider === b.provider
    case 'clear-finished': return b.kind === 'clear-finished'
    case 'cancel-image': return b.kind === 'cancel-image' && a.ownerKind === b.ownerKind && a.ownerId === b.ownerId
    case 'cancel-job': return b.kind === 'cancel-job' && a.jobId === b.jobId
    case 'stop-all': return b.kind === 'stop-all'
  }
}

export function isPendingAction(pending: QueueAction | null, action: QueueAction): boolean {
  return pending != null && actionsEqual(pending, action)
}
