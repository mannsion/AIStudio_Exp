import type { H3Run } from '../domain/h3run'
import type { AgentServices } from '~/server/agents/services'
import type { SubjectStore } from '~/server/agents/subjects'
import type { ImageJob } from '~/lib/image-runs/types'
import type { ActiveImageInference } from '~/lib/image-inference/config'
import type { AppPolicies } from '~/lib/policies/schema'
import type { StoredPicture } from '~/lib/pictures/types'
import type { H3PoseJson } from '~/lib/video/types'
import type { FileStore, StoredFile } from '~/server/storage/file-store'
import type { MediaFile, MediaItem, MediaOrigin, ScratchSession, ScratchSummary, ScratchTake, ScratchView, H3RecipeId } from '../contracts/types'
import type { TakeFileKind } from '../contracts/storage'
import type { ScratchService } from './service-types'
import { videoContext } from '../../server/context'

/**
 * The scratch sessions of the open workspace (store.ts). Every change is one serialized read-modify-write of the document it
 * touches; sessions are listed from their folders.
 */
export type ScratchStore = {
  /** Bound to the workspace open now, for work that outlives the request (a take, a picture, an agent's turn). */
  capture(policies?: AppPolicies): ScratchStore
  /** The workspace store's key (its FileStore key), to scope queues. */
  readonly key: string
  /** The workspace's FileStore this store writes to (the vision step reads and writes beside the pictures). */
  readonly source: FileStore

  sessions(): Promise<ScratchSummary[]>
  session(sessionId: string): Promise<ScratchSession | null>
  /** Saves a new session document (`session.id` is its folder). */
  create(session: ScratchSession): Promise<ScratchSession>
  /** One read-modify-write; `expectedRevision` refuses a stale write (`ScratchConflictError`). The revision and time are raised here. */
  update(sessionId: string, apply: (session: ScratchSession) => ScratchSession, expectedRevision?: number): Promise<ScratchSession>
  /** H3Test's Auto run, null when none was started. */
  run(sessionId: string): Promise<H3Run | null>
  /** One read-modify-write of the run (null removes nothing: it writes `apply`'s result). */
  updateRun(sessionId: string, apply: (run: H3Run | null) => H3Run | null): Promise<H3Run | null>
  /** Deletes the session's folder (the caller stops its work and its agent first). */
  remove(sessionId: string): Promise<void>

  media(sessionId: string): Promise<MediaItem[]>
  mediaItem(sessionId: string, mediaId: string): Promise<MediaItem | null>
  createMedia(sessionId: string, input: { id?: string; kind: MediaItem['kind']; label: string; origin: MediaOrigin; state?: MediaItem['state']; file?: MediaFile | null; picture?: StoredPicture }): Promise<MediaItem>
  /** Merges into a picture's stored `picture` block (vision, judge, lineage) through the store's queue; false when the item is gone or is no picture. */
  mergeMediaPicture(sessionId: string, mediaId: string, patch: Partial<StoredPicture>): Promise<boolean>
  patchMedia(sessionId: string, mediaId: string, patch: Partial<Pick<MediaItem, 'label' | 'state' | 'error' | 'file' | 'origin'>>): Promise<MediaItem>
  /** Writes the media's file (streamed for big ones) and marks it ready with `file`'s facts (its size is measured). */
  saveMediaFile(sessionId: string, mediaId: string, source: Uint8Array | ReadableStream<Uint8Array>, file: Omit<MediaFile, 'bytes'>): Promise<MediaItem>
  saveMediaThumb(sessionId: string, mediaId: string, jpeg: Uint8Array): Promise<void>
  readMediaFile(sessionId: string, mediaId: string): Promise<{ item: MediaItem; bytes: Uint8Array } | null>
  /** Streams the media's file, or null when it has none. */
  openMediaFile(sessionId: string, mediaId: string): Promise<{ item: MediaItem; stream: ReadableStream<Uint8Array> } | null>
  removeMedia(sessionId: string, mediaId: string): Promise<void>

  takes(sessionId: string): Promise<ScratchTake[]>
  take(sessionId: string, takeId: string): Promise<ScratchTake | null>
  /** A new queued take; its number is the session's next. `rowId` is the row of the string it was made for (none: from the draft). */
  createTake(sessionId: string, input: Pick<ScratchTake, 'id' | 'clip' | 'words' | 'prompt' | 'tuning' | 'frames'> & { rowId?: string | null; lane?: H3RecipeId | null; soundFrom?: string }): Promise<ScratchTake>
  patchTake(sessionId: string, takeId: string, patch: Partial<Pick<ScratchTake, 'state' | 'error' | 'recipe' | 'timings' | 'seconds' | 'kept' | 'judgement' | 'files' | 'ending'>>): Promise<ScratchTake>
  /** Writes the clip with writeFrom (large media are streamed, never read whole). */
  saveTakeClip(sessionId: string, takeId: string, source: Uint8Array | ReadableStream<Uint8Array>): Promise<number>
  saveTakeFile(sessionId: string, takeId: string, file: Exclude<TakeFileKind, 'clip'>, bytes: Uint8Array): Promise<void>
  readTakeFile(sessionId: string, takeId: string, file: TakeFileKind): Promise<Uint8Array | null>
  openTakeClip(sessionId: string, takeId: string): Promise<ReadableStream<Uint8Array> | null>
  removeTake(sessionId: string, takeId: string): Promise<void>

  /** Everything the page shows (the live runs are added by the caller). */
  view(sessionId: string): Promise<Omit<ScratchView, 'jobs'> | null>

  stat(path: string): Promise<StoredFile | null>
  /** A file or the inclusive byte range of it as a stream; null when missing. */
  open(path: string, range?: { start: number; end?: number }): Promise<ReadableStream<Uint8Array> | null>
}

/** What a take, a picture or a cut needs from the session when it runs (captured with the request). */
export type RenderInput = { variations?: number; seed?: number | null; recipe?: H3RecipeId }

/**
 * The session's picture setup as it draws now (`pictures`, resolved against what is installed): the engine, model, LoRAs and preset
 * the engine guide is written from, and the size a picture of the clip's shape comes out at; `problem` when it cannot draw.
 */
export type ScratchPictureSetup = { inference: ActiveImageInference | null; size: { width: number; height: number } | null; problem: string | null }

/** Live work (jobs.ts): takes on the video lane, pictures through the image runs, frames and clips through the media service. */
export type ScratchJobs = {
  /** Queues `variations` takes of the draft (each its own record, run in order); refuses a draft with problems. */
  render(sessionId: string, input?: RenderInput): Promise<ScratchTake[]>
  /** Queues `variations` takes of one row of the string (row 1 from its picture, a later row continuing the row above's chosen take). */
  renderRow(sessionId: string, rowId: string, input?: RenderInput): Promise<ScratchTake[]>
  /** Stitches the rows' chosen takes into one video of the bin: a running media item that finishes on its own. */
  stitch(sessionId: string): Promise<MediaItem>
  /** H3Test's Clean sound: the sound pass alone on a finished take, queued as a new take of its video beside it. */
  cleanSound(sessionId: string, takeId: string): Promise<ScratchTake>
  /** `negative`: the agent's, used only where the picture setup sets none. */
  makePicture(sessionId: string, input: { prompt: string; count?: number; aspect?: string; width?: number; height?: number; pose?: H3PoseJson | null; seed?: number | null; label?: string; negative?: string }): Promise<MediaItem[]>
  /** The picture setup as it draws now (Bit's engine guide and State). */
  pictureSetup(sessionId: string): Promise<ScratchPictureSetup>
  editPicture(sessionId: string, input: { source: string; instruction: string; references?: string[]; seed?: number | null }): Promise<MediaItem>
  /** A song with the session's music setup: queued as an audio item that finishes on its own; a failure keeps the item with its reason. */
  makeMusic(sessionId: string, input: { caption: string; lyrics: string; seconds: number; seed?: number | null; label?: string }): Promise<MediaItem>
  extractFrame(sessionId: string, input: { take: string; at: number | 'last' }): Promise<MediaItem>
  /** H3Test: a take's latest closed-mouth frame from its last seconds (vision), as a picture. */
  quietFrame(sessionId: string, takeId: string): Promise<MediaItem>
  cutClip(sessionId: string, input: { take: string; from: number; to: number }, then?: (item: MediaItem | null, error?: string | null) => Promise<void>): Promise<MediaItem>
  /** An uploaded file: videos and audio are probed (video posters made); a picture is refused (pictures come in through Image › Import). */
  importFile(sessionId: string, file: { name: string; type: string; bytes: Uint8Array }): Promise<MediaItem>
  /** A finished PNG added to the bin (a picture copied in from another place, with its metadata). */
  addPicture(sessionId: string, input: { label: string; origin: MediaOrigin; png: Uint8Array; picture: StoredPicture }): Promise<MediaItem>
  /** The take's first-frame poster (made once when it finishes; again on demand). */
  poster(sessionId: string, takeId: string): Promise<void>
  /** The take's last frame as a file beside the clip (for chaining), made on demand. */
  lastFrame(sessionId: string, takeId: string): Promise<Uint8Array>
  /** A take's contact sheets for a judge, made once and kept. */
  sheets(sessionId: string, takeId: string): Promise<{ whole: Uint8Array; opening: Uint8Array }>
  /** Stops a take, a picture or a cut by its id. */
  cancel(sessionId: string, ownerId: string): Promise<boolean>
  /** Stops everything a session runs. */
  cancelSession(sessionId: string): Promise<number>
  /** Waits until the owners (all of the session's when empty) are no longer running, `ms` passes or `signal` aborts. */
  wait(sessionId: string, ownerIds: string[], ms: number, signal?: AbortSignal): Promise<ImageJob[]>
  /** Runs a process that ended left queued or running are marked failed. */
  settle(sessionId: string): Promise<void>
  /** The session's live runs (running, and finished within `keepFinishedMs`); every session's when `sessionId` is omitted. */
  list(sessionId?: string): readonly ImageJob[]
  /** Whether the owner has a live run. */
  running(ownerId: string): boolean
  cancelAll(reason?: string, workspaceId?: string): Promise<void>
}

/** The plugin's own backend: Bit's tools reach everything through the service. */
export type VideoBackend = { store: ScratchStore; jobs: ScratchJobs; service: ScratchService }

/** Scratch's half of the executing Video plugin's context (`../../server/context.ts`). */
export function videoBackend(services: AgentServices): VideoBackend {
  return videoContext(services).scratch
}

/** Bit's conversation store (conversation-store.ts): one conversation per scratch session. */
export type VideoConversationStore = SubjectStore & { capture(policies?: AppPolicies): Promise<VideoConversationStore> }
