import type { AgentServices } from '~/server/agents/services'
import type { SubjectStore } from '~/server/agents/subjects'
import type { FileStore } from '~/server/storage/file-store'
import type { AppPolicies } from '~/lib/policies/schema'
import type { StoredPicture } from '~/lib/pictures/types'
import type { RunParameters } from '~/lib/image-inference/loras'
import type { ImageJob } from '~/lib/image-runs/types'
import type {
  Feature, Fingerprint, ForgeComposeSpec, ForgeCreate, ForgeFolder, ForgeHunt, ForgeLibrary, ForgeRecipe, ForgeRender, ForgeRenderSummary, ForgeRenderTag, ForgeSession,
  ForgeSessionSummary, ForgeSetup, TraceHeader,
} from '../contracts/types'
import type { MergeAnalysisResult, MergeArchitectureId, MergeExperiment, MergeKind, MergeLibrary, MergePresetLibrary, MergeRender, MergeTraceHeader } from '../contracts/merge'

/** A render the store records as queued: its id (made by the caller), recipe, label and tags. */
export type ForgeRenderInit = { id: string; recipe: ForgeRecipe; label: string; tags: ForgeRenderTag[] }

/** Where a folder or session lands when moved: an engine line, and a folder of it (null: the line's root). */
export type ForgeMoveTarget = { line: string; folder: string | null }
export type ForgeMoveResult = { sessions: number; folders: number; line: string; changedLine: boolean }

/**
 * The library, sessions, renders, traces, hunts and fingerprints of the open workspace (session-store.ts). Every change to
 * a document is one serialized read-modify-write of the store's queue (`files().serial`), as in Image Edit; a render's
 * change also updates its session's index.json, so the renders column never waits for a scan.
 */
export type ForgeStore = {
  /** Bound to the workspace open now (and these policies) for work that outlives the request: a turn, a queue. */
  capture(policies?: AppPolicies): Promise<ForgeStore>
  /** The workspace store this store writes to (its FileStore key), to scope queues and caches. */
  readonly key: string
  /** The workspace's FileStore this store writes to (the vision step reads and writes beside the pictures). */
  readonly source: FileStore

  // ---- Library: lines' defaults and the folder tree ----
  library(): Promise<ForgeLibrary>
  createFolder(input: { name: string; line: string; parent: string | null }): Promise<ForgeFolder>
  renameFolder(folderId: string, name: string): Promise<ForgeFolder>
  /** Removes the folder only: its sessions and folders move up to its parent (the line's root when it had none). */
  removeFolder(folderId: string): Promise<{ movedSessions: number; movedFolders: number }>
  /**
   * Moves a session or folder under `to`; to another line everything inside follows it (a session keeps its setup, except a
   * model, which never crosses lines). `blocked` sees every session the move touches and may refuse it with a reason.
   */
  move(item: { kind: 'session' | 'folder'; id: string }, to: ForgeMoveTarget, blocked?: (sessions: ForgeSessionSummary[]) => string | null): Promise<ForgeMoveResult>
  /** A line's default setup for new sessions (only the fields given change). */
  setLineSetup(line: string, setup: Partial<ForgeSetup>): Promise<ForgeLibrary>

  // ---- Sessions ----
  /** Every session, newest first (the summaries read each session's index; rebuilt when missing). */
  sessions(): Promise<ForgeSessionSummary[]>
  session(sessionId: string): Promise<ForgeSession | null>
  createSession(input: ForgeCreate): Promise<ForgeSession>
  /** One serialized read-modify-write of the session (rack, concept, setup, signatures, drafts, task, status…); `updatedAt` is set here. */
  updateSession(sessionId: string, change: (session: ForgeSession) => ForgeSession): Promise<ForgeSession>
  /** Removes the session and everything in it (the caller stops its work and its agent first). */
  deleteSession(sessionId: string): Promise<void>

  // ---- Renders ----
  /** The session's renders, oldest first (the index; rebuilt from the renders when missing). */
  renders(sessionId: string): Promise<ForgeRenderSummary[]>
  render(sessionId: string, renderId: string): Promise<ForgeRender | null>
  /** Records renders as queued (one write each); returns them in the order given. */
  addRenders(sessionId: string, work: readonly ForgeRenderInit[]): Promise<ForgeRender[]>
  /** A queued render starts running (workflow and parameters as planned, before the run records its own). */
  startRender(sessionId: string, renderId: string, planned: { workflow: string; parameters: RunParameters }): Promise<ForgeRender>
  /** Saves the picture, marks the render complete with what its run recorded. */
  completeRender(sessionId: string, renderId: string, png: Uint8Array, recorded: RunParameters): Promise<ForgeRender>
  failRender(sessionId: string, renderId: string, status: 'failed' | 'cancelled', error: string | null): Promise<ForgeRender>
  /** A failed or cancelled render goes back to the queue as it was. */
  requeueRender(sessionId: string, renderId: string): Promise<ForgeRender>
  /** One serialized read-modify-write of a render (scores, verdict, features, tags); id, session and recipe stay as they are. */
  updateRender(sessionId: string, renderId: string, change: (render: ForgeRender) => ForgeRender): Promise<ForgeRender>
  /** Merges into a finished render's picture block (vision, judge, lineage) through the store's queue; false when the render is gone or unfinished. */
  setRenderPicture(sessionId: string, renderId: string, patch: Partial<StoredPicture>): Promise<boolean>
  /** Removes renders with their pictures, masks and traces (the caller cancels their work first); returns how many were removed. */
  deleteRenders(sessionId: string, renderIds: readonly string[]): Promise<number>
  /** Renders left queued or running, oldest first (a restart's leftovers, or work waiting its turn). */
  pending(sessionId: string): Promise<ForgeRender[]>

  readImage(sessionId: string, renderId: string): Promise<Uint8Array | null>
  /** A thumbnail covering `edge` pixels, made from the picture. */
  thumbnail(sessionId: string, renderId: string, edge: number): Promise<{ bytes: Uint8Array; type: string } | null>

  // ---- Feature masks (white = the feature) ----
  writeMask(sessionId: string, renderId: string, featureId: string, png: Uint8Array): Promise<void>
  readMask(sessionId: string, renderId: string, featureId: string): Promise<Uint8Array | null>

  // ---- Traces ----
  /** Saves a render's trace (header and data, within `studio.trace.bytesMax`) and records it on the render. */
  writeTrace(sessionId: string, renderId: string, header: TraceHeader, data: Uint8Array): Promise<ForgeRender>
  readTraceHeader(sessionId: string, renderId: string): Promise<TraceHeader | null>
  readTraceData(sessionId: string, renderId: string): Promise<Uint8Array | null>

  // ---- Hunts ----
  hunts(sessionId: string): Promise<ForgeHunt[]>
  hunt(sessionId: string, huntId: string): Promise<ForgeHunt | null>
  /** Creates or replaces a hunt (`updatedAt` is set here). */
  saveHunt(sessionId: string, hunt: ForgeHunt): Promise<ForgeHunt>
  updateHunt(sessionId: string, huntId: string, change: (hunt: ForgeHunt) => ForgeHunt): Promise<ForgeHunt>

  // ---- Fingerprints (what a LoRA was found to do, by sha256) ----
  fingerprints(): Promise<Fingerprint[]>
  fingerprint(sha256: string): Promise<Fingerprint | null>
  /** One serialized read-modify-write; `current` is null for a LoRA with no fingerprint yet. */
  updateFingerprint(sha256: string, change: (current: Fingerprint | null) => Fingerprint): Promise<Fingerprint>
}

/**
 * What a queue runs: a render to make (the store records it as queued first), and whether to trace it. The queue
 * (forge-jobs.ts) widens this for its other kinds (features, compose).
 */
export type ForgeWork = ForgeRenderInit & { trace?: boolean }

/** What a queued run makes: a render, a render's trace, one feature's mask, or a composed LoRA file. */
export type ForgeWorkKind = 'render' | 'trace' | 'features' | 'compose'

/** A run that failed and is not a render's own failure (those are on the render): `retry` runs it again. */
export type ForgeProblem = { renderId: string; kind: ForgeWorkKind; error: string }

export type ForgeQueueState = {
  queued: number
  /** `ownerId` is the live run's id (`ImageJob.ownerId`): the render's own id for a render, longer for its trace and masks. */
  running: { renderId: string; kind: ForgeWorkKind; ownerId: string; job: ImageJob | null }[]
  failed: number
  /** Traces and mask runs that failed in this process. */
  problems: ForgeProblem[]
}

/** The file a compose run wrote: under Weightroom's inbox, `<subfolder>/<filename>` (what `registerLocal` takes as `file`). */
export type ForgeComposed = { filename: string; subfolder: string }

/**
 * The work queue (forge-jobs.ts): renders, traces, mask jobs and composes run one ComfyUI workflow each through the
 * shared image runner, `studio.concurrency` at a time per workspace, oldest first, after the request that queued them
 * has returned.
 */
export type ForgeJobs = {
  /** Queue work on a session (recorded as queued renders) and start the queue; returns the new render ids. */
  enqueue(sessionId: string, work: readonly ForgeWork[]): Promise<{ renderId: string }[]>
  /** Stops queued and running work: one render, or the whole session's. Returns how many stopped. */
  cancel(sessionId: string, target?: { renderId: string }): Promise<number>
  /** Runs a failed or cancelled render again (or, when the render itself is fine, its failed trace or mask runs). */
  retry(sessionId: string, renderId: string): Promise<void>
  /**
   * Traces a finished render: the same recipe re-run with the tracer on and the masks of its segmented features. Queues
   * the run and returns; the trace lands on the render (`store.writeTrace`).
   */
  trace(sessionId: string, renderId: string): Promise<void>
  /**
   * Names the features of a finished render and queues one SAM 3 run for each (`store.writeMask`, then the feature's
   * `mask` is set). A name already on the render keeps its id and score and is segmented again with the new phrase.
   * Returns the render's features as they are now.
   */
  dissect(sessionId: string, renderId: string, features: readonly { name: string; phrase: string }[]): Promise<Feature[]>
  /**
   * Queues one SAM 3 run per phrase on a finished render, each mask written under the id given (`store.writeMask`), and
   * returns: the render's own features are left as they are, apart from setting `mask` on one of the same id.
   */
  segment(sessionId: string, renderId: string, features: readonly Pick<Feature, 'id' | 'phrase'>[]): Promise<void>
  /** Composes a LoRA file from a spec (no model loaded) and waits for it; the file lands in Weightroom's inbox. */
  compose(sessionId: string, spec: ForgeComposeSpec): Promise<ForgeComposed>
  /** Picks up renders a restart left queued or running (called when a session is opened or its agent starts a turn). */
  resume(sessionId: string): Promise<void>
  state(sessionId: string): Promise<ForgeQueueState>
  /** Waits until the session has nothing queued or running, or `ms` passed, or `signal` aborted; returns the state then. */
  idle(sessionId: string, ms: number, signal?: AbortSignal): Promise<ForgeQueueState>
  /** The live run of a render, if it runs now (or finished in this process). */
  job(ownerId: string): ImageJob | null
  list(): readonly ImageJob[]
  /** The workspace closed or locked: stop its runs (they fail with `reason`; queued renders wait for the session to open again). */
  cancelAll(reason?: string, workspaceId?: string): Promise<void>
}

/**
 * The Merge Exp experiments and test renders of the open workspace (merge/store.ts). Every change to a document is one
 * serialized read-modify-write of the store's queue, and an experiment's change also updates its line in the library.
 */
export type MergeStore = {
  /** Bound to the workspace open now (and these policies) for work that outlives the request: a turn, a queue. */
  capture(policies?: AppPolicies): Promise<MergeStore>
  readonly key: string
  readonly source: FileStore
  library(): Promise<MergeLibrary>
  /** The experiment the page opens next (null: none). */
  setCurrent(id: string | null): Promise<MergeLibrary>
  experiment(id: string): Promise<MergeExperiment | null>
  createExperiment(input: { name: string; mergeKind: MergeKind; architecture?: MergeArchitectureId | null; engine?: string | null }): Promise<MergeExperiment>
  /** One serialized read-modify-write of the experiment; `updatedAt` is set here. */
  updateExperiment(id: string, change: (experiment: MergeExperiment) => MergeExperiment): Promise<MergeExperiment>
  /** Removes the experiment with its renders and conversation (the caller stops its work and its agent first). */
  deleteExperiment(id: string): Promise<void>
  renders(id: string): Promise<MergeRender[]>
  addRenders(id: string, renders: readonly MergeRender[]): Promise<MergeRender[]>
  updateRender(id: string, renderId: string, change: (render: MergeRender) => MergeRender): Promise<MergeRender>
  deleteRenders(id: string, renderIds: readonly string[]): Promise<number>
  writeImage(id: string, renderId: string, png: Uint8Array): Promise<void>
  readImage(id: string, renderId: string): Promise<Uint8Array | null>
  thumbnail(id: string, renderId: string, edge: number): Promise<{ bytes: Uint8Array; type: string } | null>
  /** The result file of a finished analysis (null before it ran). */
  analysisResult(id: string, analysisId: string): Promise<MergeAnalysisResult | null>
  writeAnalysisResult(id: string, analysisId: string, result: MergeAnalysisResult): Promise<void>
  deleteAnalysisResult(id: string, analysisId: string): Promise<void>
  /** The user's weight presets (the workspace's, shared by every experiment). */
  presets(): Promise<MergePresetLibrary>
  /** One serialized read-modify-write of the preset library. */
  updatePresets(change: (library: MergePresetLibrary) => MergePresetLibrary): Promise<MergePresetLibrary>
  /** A render's activation trace: its header and the float16 maps. */
  writeTrace(id: string, renderId: string, header: MergeTraceHeader, bin: Uint8Array): Promise<void>
  readTrace(id: string, renderId: string): Promise<{ header: MergeTraceHeader; bin: Uint8Array } | null>
  /** A region mask of a render (PNG). */
  writeMask(id: string, renderId: string, maskId: string, png: Uint8Array): Promise<void>
  readMask(id: string, renderId: string, maskId: string): Promise<Uint8Array | null>
  deleteMask(id: string, renderId: string, maskId: string): Promise<void>
}

/** What a save run needs beyond the candidate's recipe: the stem of the files, the parts and metadata (JSON text) and the preview pictures. */
export type MergeSaveSpec = { stem: string; parts: string; metadata: string; previews: { name: string; bytes: Uint8Array }[] }
/** The files a save run wrote under Weightroom's inbox: `<subfolder>/<filename>`. */
export type MergeSaved = { files: { filename: string; subfolder: string }[] }

export type MergeQueueState = {
  queued: number
  running: { kind: 'merge' | 'render' | 'save' | 'analyze'; id: string; ownerId: string; job: ImageJob | null }[]
}

/**
 * The Merge Exp work queue (merge/jobs.ts): merges, test renders and saves run one ComfyUI workflow each through the shared
 * image runner, pinned to the merge worker, one at a time per workspace, oldest first.
 */
export type MergeJobs = {
  /** Queues the merge of a candidate recorded as queued. */
  mergeCandidate(experimentId: string, candidateId: string): Promise<void>
  /** Queues renders the store holds as queued. */
  renderQueued(experimentId: string, renderIds: readonly string[]): Promise<void>
  /** Runs the save workflow for a candidate and waits for its files. */
  save(experimentId: string, candidateId: string, spec: MergeSaveSpec): Promise<MergeSaved>
  /** Queues the analysis the experiment's document holds as queued. */
  analyze(experimentId: string, analysisId: string): Promise<void>
  /** Calls `listener` whenever a candidate, render or analysis of the experiment is queued, starts, ends or is stopped; returns the function that stops listening. */
  watch(experimentId: string, listener: (change: { kind: 'merge' | 'render' | 'save' | 'analyze'; id: string }) => void): () => void
  /** The compiled ComfyUI API graph (JSON text) of the experiment's engine generate workflow with the candidate's merge. */
  exportWorkflow(experimentId: string, candidateId: string): Promise<string>
  /** Stops queued and running work: one candidate's merge, one render, one analysis, or the experiment's all. Returns how many stopped. */
  cancel(experimentId: string, target?: { candidate?: string; render?: string; analysis?: string }): Promise<number>
  /** Picks up renders and merges a restart left queued or running. */
  resume(experimentId: string): Promise<void>
  state(experimentId: string): Promise<MergeQueueState>
  /** Waits until the experiment has nothing queued or running, or `ms` passed, or `signal` aborted. */
  idle(experimentId: string, ms: number, signal?: AbortSignal): Promise<MergeQueueState>
  job(ownerId: string): ImageJob | null
  list(): readonly ImageJob[]
  cancelAll(reason?: string, workspaceId?: string): Promise<void>
}

/** Merge Exp's part of the plugin context. */
export type MergeBackend = { store: MergeStore; jobs: MergeJobs }

/** The plugin's private context (`services.plugins.own()`): its stores and its queues. */
export type ModelStudioBackend = { store: ForgeStore; jobs: ForgeJobs; merge: MergeBackend }

export function modelStudioBackend(services: AgentServices): ModelStudioBackend {
  if (services.plugins.owner !== 'model-studio') throw new Error('Model Studio tools require the Model Studio execution context.')
  return services.plugins.own<ModelStudioBackend>()
}

/** The forge agent's conversation store (conversation-store.ts): one conversation per session. */
export type ForgeConversationStore = SubjectStore & { capture(policies?: AppPolicies): Promise<ForgeConversationStore> }
