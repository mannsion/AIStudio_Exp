import type { H3Words } from '~/lib/video/types'
import type { PictureRef } from '~/lib/pictures/types'
import type { ImageJob } from '~/lib/image-runs/types'
import type { H3PoseJson } from '~/lib/video/types'
import type { PlaceRole } from '../contracts/targets'
import type { PlaceOptions } from '../domain/place'
import type { ScriptLayout } from '../domain/script'
import type { ScratchPictureSetup } from './context'
import type { CheckpointState, MediaItem, ScratchChange, ScratchCheckpoint, ScratchMode, ScratchMusicModel, ScratchSession, ScratchSummary, ScratchTake, ScratchView, TakeJudgement, H3RecipeId } from '../contracts/types'

/**
 * Scratch's one server surface: the page's server functions (client/api.ts) and Bit's tools (server/agent/) both call it, so
 * what the user can do and what Bit can do are the same operations (server/service.ts implements it on the session store and
 * the jobs). Every call works on the open workspace (a turn: its captured one). Long work (takes, pictures, edits, frames,
 * clips) is queued and returns at once with the record in its `running`/`queued` state; `wait` follows it.
 */
export type ScratchService = {
  list(): Promise<ScratchSummary[]>
  view(sessionId: string): Promise<ScratchView | null>
  /** A new session with the defaults (`video` from the first H3 mode, `pictures` krea2, `edits` qwen-image), or a copy of `from`'s setup and draft. */
  create(input: { name?: string; from?: string; kind?: 'string' | 'test' }): Promise<ScratchSession>
  /** Stops the session's work and Bit's turn, then deletes its folder. */
  remove(sessionId: string): Promise<void>
  /** Applies one change (domain/changes.ts); `expectedRevision` refuses a stale write. */
  change(sessionId: string, change: ScratchChange, expectedRevision?: number): Promise<ScratchSession>
  /** The session's script laid out on its rows (domain/script.ts `layOutScript`): what it wrote, kept, added and removed. Nothing renders. */
  applyScript(sessionId: string): Promise<{ session: ScratchSession; layout: ScriptLayout }>

  /** Files dropped, pasted or uploaded: each becomes a ready media item (videos and audio only, within `policies.video.scratch.mediaBytes`). */
  importFiles(sessionId: string, files: { name: string; type: string; bytes: Uint8Array }[]): Promise<MediaItem[]>
  /** Pictures of the app (a drop, the imports picker) copied into the bin by their refs, each keeping the metadata it came with and gaining a lineage step. */
  importPictures(sessionId: string, pictures: readonly PictureRef[]): Promise<MediaItem[]>
  /** Draws `count` pictures with the session's picture look (and `pose`: Krea 2's OpenPose control), in the shape of `aspect` ("16:9"; default the clip's) exactly at the model's own size (`sizeAtModelScale`: H3 takes it unstretched), or at an exact `width`×`height` the model takes. */
  makePicture(sessionId: string, input: { prompt: string; count?: number; aspect?: string; width?: number; height?: number; pose?: H3PoseJson | null; seed?: number | null; label?: string; negative?: string }): Promise<MediaItem[]>
  /** The picture setup as it draws now: its engine resolved against what is installed (the engine guide's), the size a picture of the clip comes out at, or why it cannot draw. */
  pictureSetup(sessionId: string): Promise<ScratchPictureSetup>
  /**
   * A song with MiniMax Music 3 and the session's music setup (`music`): its caption (Global Metadata, Vocal Details,
   * Arrangement), its lyrics with section tags, at most `seconds` long; an audio item in the bin, queued like a picture.
   */
  makeMusic(sessionId: string, input: { caption: string; lyrics: string; seconds: number; seed?: number | null; label?: string }): Promise<MediaItem>
  /** An instruction edit of a picture with the session's edit look; `references` go in as images 2… on engines that take them. */
  editPicture(sessionId: string, input: { source: string; instruction: string; references?: string[]; seed?: number | null }): Promise<MediaItem>
  /** A frame of a ready take as a picture (`last` for chaining). */
  extractFrame(sessionId: string, input: { take: string; at: number | 'last' }): Promise<MediaItem>
  /** A piece of a ready take as a video (2–15 s for a reference video). */
  cutClip(sessionId: string, input: { take: string; from: number; to: number }, then?: (item: MediaItem | null, error?: string | null) => Promise<void>): Promise<MediaItem>
  /** H3Test: a new video at the end continuing `fromRowId`: its words and inputs, its active take's last frame as the start, video 1's active take as the Look reference; it becomes active. */
  continueVideo(sessionId: string, fromRowId: string, words?: Partial<H3Words>): Promise<{ rowId: string; frameFrom: string | null; lookFrom: string | null }>
  /** H3Test: a video's start picture cut again from the last frame of the video before it (its active take), with that video's audio references brought down; how many audio references came. */
  recutStart(sessionId: string, rowId: string): Promise<{ audios: number; look: boolean }>
  /** H3Test: a video's Look reference cut again from video 1's active take (the old cut clips come off). */
  recutLook(sessionId: string, rowId: string): Promise<void>
  /** H3Test: a finished take as a Look reference video of a video (its last 124 frames, about 5 s), placed once it is cut. */
  takeAsReference(sessionId: string, rowId: string, takeId: string): Promise<MediaItem>
  /** A media item's file (a judge looks at the pictures a take was made from). Null when it has none. */
  readMedia(sessionId: string, mediaId: string): Promise<{ item: MediaItem; bytes: Uint8Array } | null>
  renameMedia(sessionId: string, mediaId: string, label: string): Promise<MediaItem>
  /** Refused while the draft or a row uses it, unless `force` (then it is taken out of them too). */
  deleteMedia(sessionId: string, mediaId: string, force?: boolean): Promise<void>
  /**
   * Puts a bin item (or a take: `take:<id>`) into row `rowId` in `role` (domain/row-place.ts): every row takes `last`, guides,
   * pictures, videos and audio clips, the timed audio clip and the control; `first` is row 1's. Refused, with the reason, for a role
   * the row does not take or past H3's counts.
   */
  placeInRow(sessionId: string, rowId: string, input: { media: string; role: PlaceRole; options?: PlaceOptions }): Promise<ScratchSession>
  /** Takes `role` out of row `rowId` (item `index` of a list, else all of it). */
  unplaceInRow(sessionId: string, rowId: string, input: { role: PlaceRole; index?: number }): Promise<ScratchSession>
  /** Moves guide `index` of row `rowId` to `at` seconds. */
  retimeRowGuide(sessionId: string, rowId: string, input: { index: number; at: number }): Promise<ScratchSession>

  /** Queues `variations` takes (default the session's) of the draft as it is now; each its own seed unless `seed` (or the session's) fixes one. Refuses a draft with problems (`h3Problems`), naming them. */
  render(sessionId: string, input?: { variations?: number; seed?: number | null }): Promise<ScratchTake[]>
  /**
   * Queues `variations` takes of row `rowId` (default the session's), each its own seed unless the row's seed (or `seed`) fixes
   * one: row 1 from its first picture (or words alone), a later row continuing the chosen ready take of the row above (refused,
   * naming it, while that row has none). The canvas, mode and tuning are the session's (`video`).
   */
  renderRow(sessionId: string, rowId: string, input?: { variations?: number; seed?: number | null; recipe?: H3RecipeId }): Promise<ScratchTake[]>
  /** The take row `rowId` uses (a ready take of that row); the rows below that continued another take must be rendered again. */
  chooseTake(sessionId: string, rowId: string, takeId: string): Promise<ScratchSession>
  /**
   * Stitches every row's chosen take, in order, into one video in the bin (media origin `stitch`): each continuation's opening
   * 22 frames (the row above's tail) dropped, each clip's sound kept, levelled. Refused while a row has no chosen ready take.
   * Queued like a picture; returns the running media item.
   */
  stitch(sessionId: string): Promise<MediaItem>
  /**
   * H3Test's Clean sound: the sound pass alone (its picture kept, its sound re-denoised on the base model without LoRAs, then levelled)
   * on a finished take, as a new take of the same video (`soundFrom`), queued in the video line; it becomes the active output when the
   * take it cleans was the one made active.
   */
  cleanSound(sessionId: string, takeId: string): Promise<ScratchTake>
  cancelTake(sessionId: string, takeId: string): Promise<void>
  keepTake(sessionId: string, takeId: string, kept: boolean): Promise<ScratchTake>
  deleteTake(sessionId: string, takeId: string): Promise<void>
  /** The take's clip parts, words and tuning (not its seed unless the session fixes one) back into the draft and the session's video setup. */
  reuseTake(sessionId: string, takeId: string): Promise<ScratchSession>
  /** The draft continues this take: its last frames (and sound, with `audio`) open the next clip. */
  continueFrom(sessionId: string, takeId: string, audio: boolean): Promise<ScratchSession>
  /** The take's contact sheets for a judge (made on demand by the media service, kept beside the clip): the whole take and its first second. */
  takeSheets(sessionId: string, takeId: string): Promise<{ whole: Uint8Array; opening: Uint8Array }>
  setJudgement(sessionId: string, takeId: string, judgement: TakeJudgement | null): Promise<ScratchTake>

  /** The session's runs (takes and media by owner id), live or finished in the last minute. */
  jobs(sessionId: string): ImageJob[]
  /** Waits until the named runs (all of the session's when empty) finish or `ms` passes; returns their jobs as they are. */
  wait(sessionId: string, ownerIds: string[], ms: number, signal?: AbortSignal): Promise<ImageJob[]>
  /** Stops every run of the session (or of every session). */
  cancelAll(sessionId?: string): Promise<void>

  /** H3's modes with their files' download state; `start` names a mode whose missing files Weightroom downloads now (else on its first take). */
  modes(start?: string | null): Promise<ScratchMode[]>
  /** Installed H3 LoRAs (name, title, trigger words), style embeddings and checkpoints (models from Civitai or the Hub). */
  /** `strength`: what each LoRA's page recommends, where a new one starts. */
  videoOptions(): Promise<{ loras: { name: string; title: string; trigger: string[]; strength: { recommended: number | null } | null }[]; embeddings: string[]; checkpoints: ScratchCheckpoint[] }>
  /** Readies an H3 checkpoint to run: starts its INT8 ConvRot copy when it needs one (once) and says where it stands. */
  prepareCheckpoint(name: string): Promise<CheckpointState>
  /** Installed MiniMax Music 3 checkpoints, the engine's own default, and its sampling and length bounds. */
  musicOptions(): Promise<{ models: ScratchMusicModel[]; defaultModel: string | null; sampling: { steps: number; cfg: number }; seconds: { min: number; max: number; default: number } }>
  /** An image engine's installed models and LoRAs (for the picture and edit looks). */
  /** `strength`: what the LoRA's page recommends, where a new LoRA starts. */
  lookOptions(engine: string): Promise<{ models: { name: string; title: string }[]; loras: { name: string; title: string; trigger: string[]; strength: { recommended: number | null } | null }[]; defaultModel: string | null }>
}
