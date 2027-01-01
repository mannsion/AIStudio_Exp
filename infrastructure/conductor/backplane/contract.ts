import type { AgentQueuedView, AgentTurnView } from '../contracts/agents.ts'
import type { ComfyWorker, JobLane, JobProgress, JobQueueView, JobState } from '../contracts/jobs.ts'
import type { SetupGpuStatus } from '../contracts/setup-status.ts'
import type { ControlOperation, ControlService } from '../server/control/types.ts'

/**
 * The AIStudio event backplane contract, the one definition the app and Conductor share.
 *
 * - An event is a topic published on a scope. Every topic has exactly one publishing service (`TOPICS`),
 *   a payload type (`EventPayloads`) and a structural check (`parseEventPayload`) that a receiver applies
 *   to anything that arrives from another process.
 * - Scopes: `global` (never carries workspace details), `workspace:<store id>` (that workspace's state,
 *   only for tabs attached to it) and `session:<tab session id>` (one browser tab).
 * - Subjects: `aistudio.<scope>.<topic>`. The scope is one subject token (`.`, `*`, `>`, `%` and whitespace
 *   percent-escaped); the topic is the rest. Events pass through the hub in Conductor (hub.ts) fire and forget:
 *   delivered to whoever is subscribed then, never stored. An event's `seq` orders it (monotonic, also across a
 *   hub restart); a receiver that reconnects resyncs instead of replaying.
 * - Config keys: `global.conductor` and `workspace.<id>.conductor`, the credential-free effective AI configuration
 *   the app hands Conductor and Conductor keeps live contexts from (current values only, held by the hub).
 */

export type EventScope = 'global' | `workspace:${string}` | `session:${string}`

/** One image run of the app (a hero or an image session makes one image at a time). */
export type ImageJob = {
  id: string
  /** The hero or image session the run belongs to; each owner runs one image at a time. */
  ownerId: string
  /** The hero step or scratch image the run produces. */
  outputId: string
  kind: 'generate' | 'edit' | 'trace' | 'compose' | 'features'
  phase: 'queued' | 'uploading' | 'running' | 'saving' | 'complete' | 'error' | 'cancelled'
  running: boolean
  /** Human-readable stage, e.g. "Sampling image" or "Queued (1 job ahead)". */
  stage: string
  /** Sampling steps done of all; `unit` 'bytes' while the run first fetches or converts what its engine loads. */
  progress: { value: number; max: number; unit?: 'bytes' } | null
  startedAt: number
  finishedAt: number | null
  error: string | null
  /** Set on a failed run: true when the failure was Conductor/transport-side (retrying is likely to help), false for a workflow rejection, undefined while running or on success. */
  retryable?: boolean
}

/** Where a picture's vision record stands (apps/desktop/src/lib/vision/types.ts `VisionRecord`). */
export type VisionRecordState = 'pending' | 'ready' | 'failed' | 'unavailable'

/** The app's vision boot gate (apps/desktop/src/lib/vision/types.ts `VisionBoot`, the same shape). */
export type VisionBootEvent =
  | { state: 'off'; reason: string }
  | { state: 'downloading'; detail: string; progress: { bytesDone: number; bytesTotal: number | null } | null }
  | { state: 'preparing'; detail: string; progress: { done: number; total: number } | null }
  | { state: 'ready'; engine: string; device: string }
  | { state: 'failed'; error: string }

export type EventPayloads = {
  /** Settings documents written (global or workspace scope). */
  'settings.changed': { ids: string[] }
  /** Other storage paths written in this scope (settings documents publish settings.changed). */
  'files.changed': { paths: string[] }
  /** A tab session attached to a workspace or let it go (session scope). */
  'session.attached': { sessionId: string; storeId: string }
  'session.detached': { sessionId: string; storeId: null }
  /** An app image run changed (workspace scope). */
  'image.run': ImageJob
  /** A live preview of an app run (workspace scope): the picture its job is working on, keyed by the item it renders for. */
  'run.preview': { ownerId: string; jobId: string; at: number; mime: string; data: string }
  /** The workspace's allowed image models changed (its NSFW policy). */
  'library.changed': { models: true }
  /** The receiver must refetch everything it shows for this scope. */
  'resync': Record<string, never>
  /** Weightroom's download jobs or installed models changed (global; relayed by the app from Weightroom's own stream). */
  'weightroom.changed': { jobs: boolean; models: boolean }
  /** A provider account sign-in changed: started, showed its code, finished or failed (global). */
  'signin.changed': { providerId: string }
  /** Conductor's services (global). */
  'service.state': { services: ControlService[]; operation: ControlOperation | null; docker: { state: 'available' | 'unavailable'; message: string | null } }
  /** Runtime setup completion and readiness, and a revision that changes with any progress of it (global). */
  'setup.state': { complete: boolean; ready: boolean; revision: string }
  /** GPU discovery (global). */
  'gpu.inventory': SetupGpuStatus
  /** The workspace's view of Conductor's job lanes. */
  'queue.changed': JobQueueView
  /** One of the workspace's Conductor jobs changed. */
  'job.state': { jobId: string; lane: JobLane; worker: ComfyWorker | null; state: JobState; progress: JobProgress | null; error: string | null }
  /** A live preview of one of the workspace's ComfyUI jobs: a picture of its work so far. Never stored, and never part of its state. */
  'job.preview': { jobId: string; lane: string; at: number; mime: 'image/jpeg' | 'image/png'; data: string }
  /** Conductor's model request queue changed (global; no details: it spans workspaces). */
  'proxy.changed': Record<string, never>
  /** An agent session's running (or last) turn and its waiting requests (workspace scope). */
  'agent.turn': { sessionId: string; turn: AgentTurnView | null; queued: AgentQueuedView[] }
  /** A picture's vision record changed (workspace scope); `path` is the picture's store path. */
  'vision.attached': { path: string; state: VisionRecordState }
  /** A picture's metadata changed (workspace scope); `key` is `source:ref` (src/lib/pictures/types.ts `pictureKey`). */
  'picture.changed': { key: string }
  /** The vision boot gate moved (global). */
  'vision.boot': VisionBootEvent
  /**
   * A plugin's live, in-memory state for `key` changed (workspace scope); `state` is that plugin's own shape, which its pages
   * check (Character Studio: a character's work queue, keyed by the character).
   */
  'plugin.state': { plugin: string; key: string; state: unknown }
  /** A character's stored record changed or it was deleted (workspace scope; apps/desktop/src/plugins/characters, re-read it). */
  'characters.changed': { characterId: string; removed: boolean }
  /** What a character's work is doing now (workspace scope): its `LiveState` (apps/desktop/src/plugins/characters/contracts/types.ts). */
  'characters.live': { characterId: string; run: unknown; queued: unknown[]; preview: unknown }
}

export type EventTopic = keyof EventPayloads

/** Which service publishes each topic. A topic has exactly one publisher. */
export const TOPICS = {
  'settings.changed': 'app', 'files.changed': 'app', 'session.attached': 'app', 'session.detached': 'app',
  'image.run': 'app', 'run.preview': 'app', 'library.changed': 'app', 'resync': 'app', 'weightroom.changed': 'app', 'signin.changed': 'app',
  'service.state': 'conductor', 'setup.state': 'conductor', 'gpu.inventory': 'conductor', 'queue.changed': 'conductor',
  'job.state': 'conductor', 'job.preview': 'conductor', 'proxy.changed': 'conductor', 'agent.turn': 'conductor',
  'vision.attached': 'app', 'vision.boot': 'app', 'picture.changed': 'app', 'plugin.state': 'app',
  'characters.changed': 'app', 'characters.live': 'app',
} as const satisfies Record<EventTopic, 'app' | 'conductor'>

export type AppTopic = { [T in EventTopic]: typeof TOPICS[T] extends 'app' ? T : never }[EventTopic]
export type ConductorTopic = { [T in EventTopic]: typeof TOPICS[T] extends 'conductor' ? T : never }[EventTopic]

export type HubEvent<T extends EventTopic = EventTopic> = { [K in T]: { scope: EventScope; topic: K; seq: number; at: number; payload: EventPayloads[K] } }[T]

export const isEventTopic = (value: string): value is EventTopic => Object.hasOwn(TOPICS, value)

export function isEventScope(value: string): value is EventScope {
  return value === 'global' || /^(workspace|session):[-_=a-zA-Z0-9]+$/.test(value)
}

const isRecord = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)
const isText = (value: unknown): value is string => typeof value === 'string'
const isTexts = (value: unknown): value is string[] => Array.isArray(value) && value.every(isText)
const isArray = (value: unknown): value is unknown[] => Array.isArray(value)
const optionalRecord = (value: unknown) => value === null || isRecord(value)
const RECORD_STATES: readonly string[] = ['pending', 'ready', 'failed', 'unavailable']
const isNumber = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)

function checkVisionBoot(p: Record<string, unknown>): boolean {
  switch (p.state) {
    case 'off': return isText(p.reason)
    case 'downloading': return isText(p.detail) && (p.progress === null || (isRecord(p.progress) && isNumber(p.progress.bytesDone) && (p.progress.bytesTotal === null || isNumber(p.progress.bytesTotal))))
    case 'preparing': return isText(p.detail) && (p.progress === null || (isRecord(p.progress) && isNumber(p.progress.done) && isNumber(p.progress.total)))
    case 'ready': return isText(p.engine) && isText(p.device)
    case 'failed': return isText(p.error)
    default: return false
  }
}

/** Structural checks: the fields each receiver relies on, not a full schema of nested service records. */
const CHECKS: { [T in EventTopic]: (payload: Record<string, unknown>) => boolean } = {
  'settings.changed': (p) => isTexts(p.ids),
  'files.changed': (p) => isTexts(p.paths),
  'session.attached': (p) => isText(p.sessionId) && isText(p.storeId),
  'session.detached': (p) => isText(p.sessionId) && p.storeId === null,
  'image.run': (p) => isText(p.id) && isText(p.ownerId) && isText(p.outputId) && isText(p.phase) && typeof p.running === 'boolean' && isText(p.stage) && typeof p.startedAt === 'number' && optionalRecord(p.progress),
  'run.preview': (p) => isText(p.ownerId) && isText(p.jobId) && isNumber(p.at) && isText(p.mime) && isText(p.data),
  'library.changed': (p) => p.models === true,
  'resync': () => true,
  'service.state': (p) => isArray(p.services) && p.services.every((service) => isRecord(service) && isText(service.id) && isText(service.state)) && isRecord(p.docker) && optionalRecord(p.operation),
  'setup.state': (p) => typeof p.complete === 'boolean' && typeof p.ready === 'boolean' && isText(p.revision),
  'weightroom.changed': (p) => typeof p.jobs === 'boolean' && typeof p.models === 'boolean',
  'signin.changed': (p) => isText(p.providerId),
  'gpu.inventory': (p) => optionalRecord(p.inventory) && optionalRecord(p.progress),
  'queue.changed': (p) => isArray(p.lanes) && isArray(p.own) && p.own.every((job) => isRecord(job) && isText(job.id)) && typeof p.othersAhead === 'number',
  'job.state': (p) => isText(p.jobId) && isText(p.lane) && isText(p.state) && optionalRecord(p.progress),
  'job.preview': (p) => isText(p.jobId) && isText(p.lane) && isNumber(p.at) && (p.mime === 'image/jpeg' || p.mime === 'image/png') && isText(p.data),
  'proxy.changed': () => true,
  'agent.turn': (p) => isText(p.sessionId) && optionalRecord(p.turn) && (p.turn === null || (isRecord(p.turn) && isText(p.turn.id) && typeof p.turn.running === 'boolean' && isArray(p.turn.activity))) && isArray(p.queued),
  'vision.attached': (p) => isText(p.path) && isText(p.state) && RECORD_STATES.includes(p.state),
  'vision.boot': checkVisionBoot,
  'picture.changed': (p) => isText(p.key),
  'plugin.state': (p) => isText(p.plugin) && isText(p.key) && isRecord(p.state),
  'characters.changed': (p) => isText(p.characterId) && typeof p.removed === 'boolean',
  'characters.live': (p) => isText(p.characterId) && optionalRecord(p.run) && isArray(p.queued) && optionalRecord(p.preview),
}

/** The payload when it has the shape `topic` promises, otherwise null (drop it). */
export function parseEventPayload<T extends EventTopic>(topic: T, payload: unknown): EventPayloads[T] | null {
  return isRecord(payload) && CHECKS[topic](payload) ? payload as EventPayloads[T] : null
}

// ---- Subjects and config keys ----------------------------------------------------------------------

export const GLOBAL_CONFIG_KEY = 'global.conductor'
export const WORKSPACE_CONFIG_KEYS = 'workspace.*.conductor'

/** Config keys allow only these characters; a store id outside them is never published. */
export const isConfigKeySafe = (storeId: string) => /^[-_=a-zA-Z0-9]+$/.test(storeId)
export const workspaceConfigKey = (storeId: string) => `workspace.${storeId}.conductor`
/** The store id a workspace config key names, or null. */
export function workspaceOfConfigKey(key: string): string | null {
  return /^workspace\.([-_=a-zA-Z0-9]+)\.conductor$/.exec(key)?.[1] ?? null
}

const escapeToken = (value: string) => value.replace(/[%.*>\s]/g, (char) => `%${char.charCodeAt(0).toString(16).padStart(2, '0')}`)

export function eventSubject(scope: EventScope, topic: EventTopic): string {
  return `aistudio.${escapeToken(scope)}.${topic}`
}

/** The scope and topic a subject carries, or null for anything outside the contract. */
export function parseEventSubject(subject: string): { scope: EventScope; topic: EventTopic } | null {
  const parts = subject.split('.')
  if (parts[0] !== 'aistudio' || parts.length < 3) return null
  let scope: string
  try { scope = decodeURIComponent(parts[1]) } catch { return null }
  const topic = parts.slice(2).join('.')
  return isEventScope(scope) && isEventTopic(topic) ? { scope, topic } : null
}

/** The wire body of one stream message. */
export type EventEnvelope<T extends EventTopic = EventTopic> = { at: number; payload: EventPayloads[T] }

const encoder = new TextEncoder()
const decoder = new TextDecoder()
export const encodeJson = (value: unknown) => encoder.encode(JSON.stringify(value))
export const decodeJson = <T>(data: Uint8Array): T => JSON.parse(decoder.decode(data)) as T

/** One received stream message as a checked event, or null when its subject or payload breaks the contract. */
export function decodeEvent(subject: string, data: Uint8Array, seq: number): HubEvent | null {
  const route = parseEventSubject(subject)
  if (!route) return null
  let body: { at?: unknown; payload?: unknown }
  try { body = decodeJson(data) } catch { return null }
  const payload = parseEventPayload(route.topic, body?.payload ?? {})
  if (!payload) return null
  return { scope: route.scope, topic: route.topic, seq, at: typeof body.at === 'number' ? body.at : Date.now(), payload } as HubEvent
}
