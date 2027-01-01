import type { ImageJob } from '../image-runs/types'
import type {
  ProxyAgentRun, ProxyLane, ProxyRequest, ProxySession,
} from '../../../../../infrastructure/conductor/server/types'
import type { JobLane, JobLaneView, JobRecord, JobWorkerView } from '../../../../../infrastructure/conductor/contracts/jobs'

/**
 * Everything the app has in flight, for the AI queue window: the proxy's model
 * requests (per provider lane: parallel or one at a time), the app's agent
 * sessions (a running turn and messages waiting behind it), and ComfyUI image
 * runs. Work keeps going when the screen that started it is closed.
 */
export type { ProxyAgentRun, ProxyLane, ProxyRequest, ProxySession, RequestState } from '../../../../../infrastructure/conductor/server/types'

export type ProxyQueue =
  | { ok: true; lanes: ProxyLane[]; sessions: ProxySession[]; requests: ProxyRequest[]; runs: ProxyAgentRun[] }
  | { ok: false; error: string }

/** An app agent conversation with work running or waiting. */
export type AgentSessionWork = {
  /** '<profile id>:<subject id>', also the proxy session id. */
  sessionId: string
  profileId: string
  /** e.g. "Hero designer" */
  profileName: string
  /** e.g. "Mira" */
  subjectLabel: string
  /** Route that shows the conversation. */
  href: string
  turn: {
    id: string
    phase: 'queued' | 'compacting' | 'thinking' | 'working' | 'complete' | 'cancelled' | 'error'
    running: boolean
    startedAt: number
    finishedAt: number | null
    /** What it is doing now: the running activity's label, or null while thinking. */
    activity: string | null
    model: string
    error: string | null
  } | null
  /** Requests waiting for the running turn to finish, oldest first. */
  queued: { messageId: string; text: string; createdAt: number }[]
}

/** A ComfyUI run (heroes and image sessions); these do not go through the AI proxy. */
export type ImageRunWork = {
  job: ImageJob
  ownerKind: string
  /** Hero or session name. */
  label: string
  href: string
}

/** Conductor's execution-job lanes (kinds of work) and ComfyUI workers for the open workspace; separate from the proxy's model-request queue. */
export type EngineJobQueue =
  | {
      ok: true; lanes: JobLaneView[]; workers: JobWorkerView[]; jobs: JobRecord[]
      /** Each ComfyUI container's GPU by name ("NVIDIA GeForce RTX 4090"), from its saved device and Conductor's inventory; absent when unknown. */
      gpus: Record<string, string>
    }
  | { ok: false; error: string }

export type { JobLane, JobRecord, JobWorkerView }

export type WorkQueue = {
  at: number
  proxy: ProxyQueue
  engine: EngineJobQueue
  agents: AgentSessionWork[]
  images: ImageRunWork[]
}
