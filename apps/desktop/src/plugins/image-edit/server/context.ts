import type { AgentServices } from '~/server/agents/services'
import type { SubjectStore } from '~/server/agents/subjects'
import type { AppPolicies } from '~/lib/policies/schema'
import type { RunParameters } from '~/lib/image-inference/loras'
import type { ImageJob } from '~/lib/image-runs/types'
import type { SavedImage } from '~/server/image-runs/runner'
import type {
  EditBoard, EditBoardSummary, EditImport, EditKeep, EditQueueState, EditStack, EditStackSummary, EditSetup, EditVersion, EditWork,
} from '../contracts/types'
import type { ImportJobs } from './import/queue'
import type { ImportStore } from './import/store'
import type { MakeBackend } from '../make/server/context'
import type { DetailImport, DetailQueueState, DetailRequest, DetailSession, DetailSessionSummary, DetailVersion } from '../contracts/detail'

/**
 * The boards, stacks and versions of the open workspace (edit-store.ts). Every change to a stack is one serialized
 * read-modify-write of its stack.json that also updates the board's index.json, so the gallery never waits for a scan.
 */
export type EditStore = {
  /** Bound to the workspace open now (and these policies) for work that outlives the request: a turn, a queue. */
  capture(policies?: AppPolicies): Promise<EditStore>
  /** The workspace store this store writes to (its FileStore key), to scope queues and caches. */
  readonly key: string

  boards(): Promise<EditBoardSummary[]>
  board(boardId: string): Promise<EditBoard | null>
  createBoard(input: { name: string; description?: string }): Promise<EditBoard>
  updateBoard(boardId: string, patch: { name?: string; description?: string; setup?: EditSetup }): Promise<EditBoard>
  /** Removes the board and everything in it (the caller stops its work and its agent first). */
  deleteBoard(boardId: string): Promise<void>

  /** Every stack of the board, newest first (the index; rebuilt from the stacks when it is missing). */
  stacks(boardId: string): Promise<EditStackSummary[]>
  stack(boardId: string, stackId: string): Promise<EditStack | null>
  /** A new stack whose original is this picture. */
  importImage(boardId: string, input: EditImport): Promise<EditStack>
  renameStack(boardId: string, stackId: string, name: string): Promise<EditStack>
  /** Removes stacks and their pictures (the caller cancels their work first); returns how many were removed. */
  deleteStacks(boardId: string, stackIds: readonly string[]): Promise<number>

  /** Records versions as queued on their stacks (one write per stack); returns them in the order of `work`. */
  addVersions(boardId: string, work: readonly (EditWork & { id: string })[]): Promise<EditVersion[]>
  /** A queued version starts running (workflow and parameters as planned, before the run records its own). */
  startVersion(boardId: string, stackId: string, versionId: string, planned: { workflow: string; parameters: RunParameters }): Promise<EditStack>
  /** Saves the picture, marks it complete with what its run recorded, and applies its `then`. */
  completeVersion(boardId: string, stackId: string, versionId: string, png: Uint8Array, recorded: RunParameters): Promise<EditStack>
  /** `completeVersion` for an image run: answers where the picture was saved (its store and path), for the vision step. */
  completeVersionSaved(boardId: string, stackId: string, versionId: string, png: Uint8Array, recorded: RunParameters): Promise<SavedImage>
  failVersion(boardId: string, stackId: string, versionId: string, status: 'failed' | 'cancelled', error: string | null): Promise<EditStack>
  /** A failed or cancelled version goes back to the queue as it was. */
  requeueVersion(boardId: string, stackId: string, versionId: string): Promise<EditStack>

  pick(boardId: string, stackId: string, versionId: string): Promise<EditStack>
  /** The version becomes the original (and the pick); `replace` also deletes the old original. */
  makeOriginal(boardId: string, stackId: string, versionId: string, replace: boolean): Promise<EditStack>
  /** Throws versions out (never the original: make another version the original first); their children move up to their parent. */
  discard(boardId: string, stackId: string, versionIds: readonly string[]): Promise<EditStack>
  /**
   * Keeps only the original (with "pick", the pick too) and throws every other version out, improved ones included. Work
   * still queued or running stays with the versions it starts from or refers to (`needed`: those of work on other stacks);
   * `left` counts the versions kept for it.
   */
  prune(boardId: string, stackId: string, keep: EditKeep, needed: ReadonlySet<string>): Promise<{ stack: EditStack; removed: number; left: number }>
  /** A version's picture as a new stack of its own (the version stays where it was). */
  split(boardId: string, stackId: string, versionId: string): Promise<EditStack>

  readImage(boardId: string, stackId: string, versionId: string): Promise<Uint8Array | null>
  /** A thumbnail covering `edge` pixels: the import's own thumbnail when it is big enough, else one made from the picture. */
  thumbnail(boardId: string, stackId: string, versionId: string, edge: number): Promise<{ bytes: Uint8Array; type: string } | null>
  /** Versions left queued or running, oldest first (a restart's leftovers, or work waiting its turn). */
  pending(boardId: string): Promise<{ stackId: string; version: EditVersion }[]>
}

/**
 * The work queue (edit-jobs.ts): versions run one ComfyUI workflow each through the shared image runner, a few at a time
 * per workspace (policy `edit.concurrency`), oldest first, after the request that queued them has returned.
 */
export type EditJobs = {
  /** Queue work on a board's stacks (recorded as queued versions) and start the queue; returns the new versions. */
  enqueue(boardId: string, work: readonly EditWork[]): Promise<{ stackId: string; versionId: string }[]>
  /** Stops queued and running work: one version, one stack's, or the whole board's. Returns how many stopped. */
  cancel(boardId: string, target?: { stackId: string; versionId?: string }): Promise<number>
  /** Runs a failed or cancelled version again. */
  retry(boardId: string, stackId: string, versionId: string): Promise<void>
  /** Picks up versions a restart left queued or running (called when a board is opened or its agent starts a turn). */
  resume(boardId: string): Promise<void>
  state(boardId: string): Promise<EditQueueState>
  /** Waits until the board has nothing queued or running, or `ms` passed, or `signal` aborted; returns the state then. */
  idle(boardId: string, ms: number, signal?: AbortSignal): Promise<EditQueueState>
  /** The live run of a version, if it runs now (or finished in this process). */
  job(versionId: string): ImageJob | null
  list(): readonly ImageJob[]
  /** The workspace closed or locked: stop its runs (they fail with `reason`; queued versions wait for the board to open again). */
  cancelAll(reason?: string, workspaceId?: string): Promise<void>
}

/**
 * The plugin's backend context: Bulk's store and queue, Detail's (`detail`), Import's (`imports`) and Make's sessions (`make`,
 * make/server/context.ts); the optional parts are left out only by tests that run one part alone.
 */
export type ImageEditBackend = { store: EditStore; jobs: EditJobs; detail?: ImageDetailBackend; imports?: { store: ImportStore; jobs: ImportJobs }; make?: MakeBackend }

export function imageEditBackend(services: AgentServices): ImageEditBackend {
  if (services.plugins.owner !== 'image-edit') throw new Error('Image Edit tools require the Image plugin execution context.')
  return services.plugins.own<ImageEditBackend>()
}

/** The edit agent's conversation store (conversation-store.ts): one conversation per board. */
export type EditConversationStore = SubjectStore & { capture(policies?: AppPolicies): Promise<EditConversationStore> }

// ---- Image › Edit › Detail -------------------------------------------------------------------------------

/** What a queued Detail version is made from: the version it starts from, what it runs, the references it uses (as image 2, 3…). */
export type DetailWork = {
  from: string
  request: DetailRequest
  label: string
  used: { id: string; name: string }[]
  /** versions queued by one request of several variations share it; one version alone has none */
  batch: string | null
  by: 'user' | 'agent'
}

/**
 * The Detail sessions of the open workspace (server/detail/detail-store.ts). Every change to a session is one serialized
 * read-modify-write of its session.json; pictures go through FileStore only.
 */
export type DetailStore = {
  /** Bound to the workspace open now (and these policies) for work that outlives the request: a turn, a queue. */
  capture(policies?: AppPolicies): Promise<DetailStore>
  /** The workspace store this store writes to (its FileStore key), to scope queues and caches. */
  readonly key: string

  /** Every session, newest first. */
  sessions(): Promise<DetailSessionSummary[]>
  session(sessionId: string): Promise<DetailSession | null>
  createSession(input: { name: string; description?: string; setup?: DetailSession['setup'] }): Promise<DetailSession>
  updateSession(sessionId: string, patch: { name?: string; description?: string; setup?: DetailSession['setup'] }): Promise<DetailSession>
  /** Removes the session and everything in it (the caller stops its work and its agent first). */
  deleteSession(sessionId: string): Promise<void>

  /**
   * Brings a PNG in as the main picture (a new original when the session has none, else an `original` version from nowhere,
   * which becomes main) or as a named reference (`referenceName`, else made from `name`); vision reads it in the background.
   */
  importImage(sessionId: string, input: DetailImport): Promise<{ session: DetailSession; versionId: string | null; referenceId: string | null }>
  /** A finished version's picture becomes a reference of its own (the version stays). */
  addReferenceFromVersion(sessionId: string, versionId: string, name: string): Promise<DetailSession>
  renameReference(sessionId: string, referenceId: string, name: string): Promise<DetailSession>
  setReferenceNote(sessionId: string, referenceId: string, note: string): Promise<DetailSession>
  removeReference(sessionId: string, referenceId: string): Promise<DetailSession>

  /** Records versions as queued; returns them in the order of `work`. */
  addVersions(sessionId: string, work: readonly (DetailWork & { id: string })[]): Promise<DetailVersion[]>
  /** A queued version starts running (workflow and parameters as planned, before the run records its own). */
  startVersion(sessionId: string, versionId: string, planned: { workflow: string; parameters: RunParameters }): Promise<DetailSession>
  /** Saves the picture and marks it complete with what its run recorded; answers where it was saved, for the vision step. */
  completeVersionSaved(sessionId: string, versionId: string, png: Uint8Array, recorded: RunParameters): Promise<SavedImage>
  failVersion(sessionId: string, versionId: string, status: 'failed' | 'cancelled', error: string | null): Promise<DetailSession>
  /** A failed or cancelled version goes back to the queue as it was. */
  requeueVersion(sessionId: string, versionId: string): Promise<DetailSession>

  makeMain(sessionId: string, versionId: string): Promise<DetailSession>
  /** The main picture goes back to its parent. */
  undoMain(sessionId: string): Promise<DetailSession>
  /** Throws versions out (never the original); their children move up. */
  discard(sessionId: string, versionIds: readonly string[]): Promise<DetailSession>
  /** Reset: every version goes, the main picture and the original included; the references stay. */
  reset(sessionId: string): Promise<DetailSession>

  /** A version's picture. */
  readImage(sessionId: string, versionId: string): Promise<Uint8Array | null>
  readReferenceImage(sessionId: string, referenceId: string): Promise<Uint8Array | null>
  /** A thumbnail covering `edge` pixels, made from the picture and kept in memory. */
  thumbnail(sessionId: string, kind: 'version' | 'reference', id: string, edge: number): Promise<{ bytes: Uint8Array; type: string } | null>
  /** Versions left queued or running, oldest first (a restart's leftovers, or work waiting its turn). */
  pending(sessionId: string): Promise<DetailVersion[]>
}

/** What to queue on a session: `count` variations of the request (edits and moves), from a version (default: the main picture). */
export type DetailEnqueue = { from?: string; request: DetailRequest; count?: number; label?: string; by: 'user' | 'agent' }

/**
 * The Detail work queue (server/detail/detail-jobs.ts): versions run one ComfyUI workflow each through the shared image
 * runner, a few at a time per workspace (policy `edit.concurrency`), oldest first, after the request that queued them returned.
 */
export type DetailJobs = {
  /** Queues `count` versions of the request (recorded as queued) and starts the queue. Throws a sentence for a request that cannot run (an unknown `{{name}}`, a move that is not one). */
  enqueue(sessionId: string, input: DetailEnqueue): Promise<{ versionIds: string[] }>
  /** Stops queued and running work: the given versions, or the whole session's. Returns how many stopped. */
  cancel(sessionId: string, versionIds?: readonly string[]): Promise<number>
  retry(sessionId: string, versionId: string): Promise<void>
  /** Picks up versions a restart left queued or running (called when a session is opened or its agent starts a turn). */
  resume(sessionId: string): Promise<void>
  state(sessionId: string): Promise<DetailQueueState>
  /** Waits until the session has nothing queued or running, or `ms` passed, or `signal` aborted; returns the state then. */
  idle(sessionId: string, ms: number, signal?: AbortSignal): Promise<DetailQueueState>
  /** The live run of a version, if it runs now (or finished in this process). */
  job(versionId: string): ImageJob | null
  list(): readonly ImageJob[]
  /** The workspace closed or locked: stop its runs (they fail with `reason`; queued versions wait for the session to open again). */
  cancelAll(reason?: string, workspaceId?: string): Promise<void>
}

export type ImageDetailBackend = { store: DetailStore; jobs: DetailJobs }

/** The Detail agent's backend (its tools): the store and the queue. */
export function imageDetailBackend(services: AgentServices): ImageDetailBackend {
  if (services.plugins.owner !== 'image-edit') throw new Error('Image Detail tools require the Image plugin execution context.')
  const { detail } = services.plugins.own<ImageEditBackend>()
  if (!detail) throw new Error('Image Detail is not available in this context.')
  return detail
}

/** The Detail agent's conversation store (detail-conversation-store.ts): one conversation per session. */
export type DetailConversationStore = SubjectStore & { capture(policies?: AppPolicies): Promise<DetailConversationStore> }
