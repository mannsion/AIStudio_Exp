import type { H3Run } from '../domain/h3run'
import type { AgentSessionOverrides } from '~/lib/agents/overrides'
import type { JudgeRecord } from '~/lib/pictures/types'
import type { ImageJob } from '~/lib/image-runs/types'
import type { StoredPicture } from '~/lib/pictures/types'
import type { RefineChoice } from '~/lib/image-inference/refine'
import type { FaceChoice } from '~/lib/image-inference/face'
import type { H3Aspect, H3Clip, H3PoseJson, H3Recipe, H3Speaker, H3Sparse, H3Task, H3Tuning, H3Words } from '~/lib/video/types'

/**
 * Video › Scratch: one session is one playground for MiniMax H3 clips (storage.ts lists the files). The draft is what the next
 * take is made from; every take keeps exactly what it was made with (its clip, words, the prompt sent and its tuning), so it
 * can be studied, reused or continued. Media are the session's bin: pictures, videos and audio clips made here, edited,
 * uploaded, dragged in from Image Scratchpad, or cut from takes.
 */

/** The H3 settings every take of the session starts from (the engine's mode; null keeps the mode's own value). */
export type ScratchVideo = {
  mode: string
  steps: number | null
  sampler: string | null
  scheduler: string | null
  shift: { video: number; audio: number } | null
  attention: 'kitchen' | 'pytorch' | null
  sparse: H3Sparse | false | null
  refDetail: 'match' | 'max'
  /** The sound pass after a take (absent: auto, 8 steps, 0.7): the picture frozen, the audio re-denoised on the base model without LoRAs. */
  sound?: { pass: 'auto' | 'on' | 'off'; steps: number; denoise: number }
  /** The session's H3 LoRAs, after the mode's own. A strength of null follows the LoRA's page recommendation (else 1). */
  loras: { name: string; strength: number | null }[]
  /** The canvas: an aspect preset (`h3Canvas`) or `custom` with `size` as set. */
  aspect: H3Aspect | 'custom'
  size: { width: number; height: number }
  /** Which canvas an aspect draws: `fast` (long edge 1216, 16:9 is 1216×704, about 15% faster) or `full` (1344, 16:9 is 1344×768). Absent: full (a session from before the choice). */
  edge?: 'fast' | 'full'
  /** The length a new row starts with, in seconds (4–15, on the frame grid; at most what the video engine's card runs well); each row has its own. */
  seconds: number
  /** A fixed seed, or null for a new one every take. */
  seed: number | null
  /** Takes queued by one Render (1 to `policies.video.scratch.variationsMax`), each its own seed. */
  variations: number
  /** The checkpoint each task loads in place of the mode's (installed H3 models by loader name), null for the mode's own. */
  checkpoints: { frames: string | null; references: string | null }
}

/** How the session makes songs with MiniMax Music 3: its checkpoint (null: the engine's own) and sampling (null: the engine's). */
export type ScratchMusic = { model: string | null; steps: number | null; cfg: number | null }

/**
 * An image engine's look for this session: the picture engine (pictures made here) or the edit engine (edits). `refine` is the
 * pictures' second pass and `face` their face pass (null or absent: the engine's default, `{ mode: 'off' }` none); edits have none.
 */
export type ScratchLook = {
  /** `loras` strength null: the LoRA's page recommendation (else 1); a number is one the user set. */
  engine: string; model: string | null; loras: { name: string; strength: number | null }[]; steps: number | null; refine?: RefineChoice | null; face?: FaceChoice | null
  /** The pictures' size: the shape at H3's own canvas times this (16:9 at 1 is 1344×768); null or absent: the model's own size for the shape (Qwen-Image: 2688×1536). */
  scale?: 1 | 1.5 | 2 | null
  /** ComfyUI sampler and scheduler, CFG and negative prompt; null or absent: the recipe's (the LoRA's or model's page), else the workflow's. */
  sampler?: string | null; scheduler?: string | null; cfg?: number | null; negative?: string | null
}

/**
 * What the next take is made from: the clip's parts by media id (the task, the canvas and the length come from `video` and the
 * parts: `h3TaskOf`) and its words. `continueFrom.key` is a take (`take:<id>`, its clip's last frames) or a video media id.
 */
export type ScratchParts = Omit<H3Clip, 'task' | 'seconds' | 'width' | 'height'>
export type ScratchDraft = { parts: ScratchParts; words: H3Words }

/** A row's inputs besides its first picture (`first`) and its continuation (always the row above's chosen take). */
export type ScratchRowMedia = Pick<ScratchParts, 'last' | 'guides' | 'audioAt' | 'pictures' | 'videos' | 'audios' | 'control'>

/**
 * One row of the string: one MiniMax H3 clip. Row 1 and a new-scene row (`fresh`) open on their `first` picture (a media id;
 * null: from words alone); every other row continues the chosen take of the row above (its last 22 frames pinned at frame 0, `continueFrom`), with that take's
 * sound when `carryAudio` (else MiniMax makes the sound anew). Every row sends all its inputs and its model follows from them
 * (`rowTask`): with a reference (its own or carried, `carryRefs`) the reference model (Ref2VA), its start and end pictures pinned
 * as guides at 0 s and at its end; else the first/last-frame model (FL2VA) with exact start and end frames. Its words are the
 * whole H3 prompt (shots with cuts, speakers and lines, soundscape, music, style, embeddings, or `raw`).
 */
export type ScratchRow = {
  id: string
  words: H3Words
  /** A row that opens a scene (row 1, or a `fresh` row): the start picture (a picture in the bin): its exact first frame, or pinned at 0 s when the row has references. */
  first: string | null
  /**
   * A new scene: the row continues nothing (no take of the row above, no carried sound), opens on its own start picture (`first`,
   * or words alone) and its take joins the one before with a cut. References still carry down (`carryRefs`). Absent: false; row 1
   * always opens a scene.
   */
  fresh?: boolean
  /** Everything else the row is made from: its end picture, guides, references, audio cue and control (all sent). */
  media: ScratchRowMedia
  /** Later rows: the row above's sound carries on into this one; false: MiniMax makes its own. */
  carryAudio: boolean
  /** Later rows: the row above's reference pictures and audio clips (its own and what it carried) carry into this one (`carriedRefs`). */
  carryRefs: boolean
  /** Its own length: 4–15 s on the frame grid (as long as what happens in it; a new row starts at the string's `video.seconds`). */
  seconds: number
  /** A fixed seed, or null for a new one every take. */
  seed: number | null
  /** The take this row uses (in the string, the stitch and as the next row's source); its first finished take by default. */
  chosenTakeId: string | null
  /** The story's spine: what new happens in this row that moves the story on (one sentence), empty until written. */
  beat: string
  /** Where the row leaves everyone at its last frame (who stands where, holding what), the next row's starting point. */
  ends: string
  /**
   * H3Test: this video follows the one above it (its start frame, references and audio) and video 1 (its Look and its look's words),
   * and changes when they do. Every video after the first follows unless this is false (a blank New video, a Copy, or the user's choice).
   */
  linked?: boolean
  /**
   * H3Test: its reference pictures are its own (the user placed or removed one): a follower keeps them as they are while its start
   * frame, audio and look's words still follow. Linking it again gives it the video above's references back.
   */
  ownPictures?: boolean
}

export type ScratchSession = {
  id: string
  name: string
  createdAt: number
  updatedAt: number
  /** Raised by every write; a write naming an older revision is refused (`ScratchConflictError`). */
  revision: number
  /** Set once the session's H3 LoRA strengths were upgraded to follow their pages (a stored 1, the old default, became null); a 1 typed later stays. */
  loraStrengthsFollowPages?: true
  /** The same once for the picture and edit LoRAs. */
  lookLorasFollowPages?: true
  video: ScratchVideo
  /**
   * What a row that opens a scene (row 1, a new-scene row) starts on when Bit renders it: `picture`, one drawn with the picture
   * setup (`pictures`) first, or `words`, H3 from the words alone. Absent: `picture`.
   */
  opening?: 'picture' | 'words'
  /** When Bit last asked for Auto (`start_auto`): the page switches Auto on (the switch under the timeline). */
  autoAskedAt?: number | null
  /**
   * H3Test: the rerender the user asked for, from one video down (`redo_from`, the tile's "Rerender from here"). Auto takes it:
   * it renders that video again and then every video after it, in order, each one from the one above it as it now stands.
   * `feedback` are the user's words on what to put right: with them Bit writes each video's prompt again before it renders,
   * without them the words stand and only the renders are made again. `at` is when it was asked; the page handles it once.
   */
  redo?: { from: string; feedback: string; at: number } | null
  /**
   * `test`: an H3Test session (Video › H3Test): its rows are shots of their own (each its own start picture, none continues another,
   * no references carry), rendered with a recipe (`H3RecipeId`); absent or `string`: a Scratch string.
   */
  kind?: 'string' | 'test'
  /** H3Test: what the user changed in each recipe (its checkpoints and LoRAs); absent: the recipe as shipped (domain/recipes.ts). */
  recipes?: Partial<Record<H3RecipeId, H3RecipeChoice>>
  pictures: ScratchLook
  edits: ScratchLook
  music: ScratchMusic
  draft: ScratchDraft
  /** The string: one row per clip, in order (domain/rows.ts). */
  rows: ScratchRow[]
  /**
   * The string's voices (`S1`…): each with the name the shots call the speaker by and one voice sentence. Every row's lines name
   * one, and each row's prompt says the voice at that speaker's first line in it (`rowDraft`), so a voice reads the same in every row.
   */
  cast: H3Speaker[]
  /** The take on the stage, null while composing. */
  selectedTakeId: string | null
  /** H3Test: the video the user and Bit work on (a row id), null for the first. */
  activeRowId?: string | null
  /** `/sysprompt` replaces the rendered profile Instructions for this session; `/tools` turns tools off or on; `sections` rewrites doc sections. */
  overrides: AgentSessionOverrides
  /** `/rules`: in Bit's State every step. */
  rules: { id: string; text: string }[]
  /** The Writer's script for the string (`write_script`), laid out on the rows by `apply_script`; null before the first. */
  script: ScratchScript | null
}

/**
 * One moment of a script row, in playback order: something someone does (`action`, with the sound it makes), a line someone says
 * (`line`: a cast voice, what they do as they say it, the exact words), or a cut to a new view at a time inside the row (`cut`).
 */
export type ScriptEvent =
  | { kind: 'action'; text: string }
  | { kind: 'line'; speaker: string; action: string; words: string; language: string; voiceover: boolean }
  | { kind: 'cut'; at: number; text: string }

/**
 * One row of the script: its beat (the one new thing that happens) and its cause (what in the row before makes it happen), where
 * it opens and where it ends (a settled moment the next row continues), everyone seen in it, its events in playback order and
 * its sound. `keep` marks a row of the string that stays as it is (its takes with it); its beat and ends are the row's own.
 * `written` is false for a row that is only planned (`plan_script`: its beat and nothing else yet); `write_rows` writes it whole.
 * A stored script from before plans reads as written.
 */
export type ScriptRow = {
  keep: boolean
  written: boolean
  beat: string
  cause: string
  opens: string
  ends: string
  inFrame: string[]
  events: ScriptEvent[]
  soundscape: string
  music: string
  /** Its length in seconds when the Writer states one; absent or null: what its events take (domain/timing.ts). */
  seconds?: number | null
  /** It opens a new scene (a new place or a jump in time): it continues nothing, its `opens` says the place, the light and everyone in full, and it is laid out as a `fresh` row. */
  newScene?: boolean
  /** The changes of clothes that happen in it (domain/wardrobe.ts); absent: none. */
  wardrobe?: WardrobeChange[]
}

/**
 * One change of someone's clothes in a script row: who (a cast name or id), the garments that come off and go on (by their names
 * in the record: "green apron"), and where what came off ends up when the row says so ("on the back of the chair").
 */
export type WardrobeChange = { who: string; off: string[]; on: string[]; where?: string }

/**
 * A voice of the script: its cast id (`S1`…), the name the shots use, how they look and how they sound; `age` when the script
 * states it, and `wears`, what they wear when the story starts (a few words a garment; absent: not on record).
 */
export type ScriptCast = { id: string; name: string; look: string; voice: string; age?: number | null; wears?: string[] }

/**
 * How many rows a request asked for, read in code from the user's own words (lib/video/asked.ts; domain/script.ts `askedRows`):
 * at least `least` and at most `most` rows, and `why` in words ("the request says 40 videos", "3 minutes at 15 s a row").
 */
export type ScriptAsked = {
  least: number; most: number; why: string
  /** The running time the request states, in seconds: held against the rows' seconds once the script is whole. */
  seconds?: number | null
}

/**
 * The Writer's script for the whole string (agent doc toolsets/video-writer; domain/script.ts): the concept it answers (`request`:
 * the user's own words that started the plan, with each later request that changed the story added newest last; a turn that only
 * carries on leaves it as it is, domain/script.ts `conceptOf`), a
 * logline, the cast, the look (`style`, row 1's and so every row's) and one row per row of the string, in order, planned whole
 * first and then written in batches. `asked` is the size the request stated (null when it stated none: the Writer decides);
 * `problems` are what its checks still found when a part was kept after its last send-back, each naming its row; `appliedAt` is
 * when it was last laid out on the rows.
 */
export type ScratchScript = {
  version: number
  at: number
  request: string
  asked: ScriptAsked | null
  logline: string
  style: string
  cast: ScriptCast[]
  rows: ScriptRow[]
  problems: string[]
  appliedAt: number | null
}

export type MediaKind = 'picture' | 'video' | 'audio'

/** Where a media item came from. */
export type MediaOrigin =
  | { by: 'upload'; filename: string | null }
  | { by: 'library'; sessionId: string; imageId: string }
  /** Copied in from another picture of the app (a drop or the imports picker); its metadata came with it (`picture`). */
  | { by: 'picture'; source: string; ref: string }
  | { by: 'generate'; prompt: string; engine: string; model: string | null; loras: { name: string; strength: number }[]; steps: number | null; seed: number; pose: H3PoseJson | null }
  | { by: 'edit'; source: string; instruction: string; references: string[]; engine: string; model: string | null; seed: number }
  | {
    by: 'frame'; take: string; at: number
    /** H3Test: picked as the take's latest frame with every mouth closed (a video that follows starts on it, never mid-word). */
    quiet?: boolean
  }
  | { by: 'clip'; take: string; from: number; to: number }
  | { by: 'music'; caption: string; lyrics: string; seconds: number; seed: number; model: string; steps: number }
  /** The string's chosen takes stitched into one video (each continuation's opening 22 frames dropped). */
  | { by: 'stitch'; takes: string[] }

export type MediaFile = {
  /** The stored file's extension (`mediaData`) and type. */
  ext: string
  type: string
  bytes: number
  /** Pictures and videos. */
  width: number | null
  height: number | null
  /** Videos and audio. */
  seconds: number | null
  /** Videos: whether it has a soundtrack. */
  audio: boolean | null
}

export type MediaItem = {
  id: string
  kind: MediaKind
  /** What the bin and Bit call it ("June, walking", "Take 3, last frame"). */
  label: string
  /** `running` while a picture is made or edited, or a frame or clip is cut. */
  state: 'running' | 'ready' | 'failed'
  file: MediaFile | null
  origin: MediaOrigin
  /** A picture's origin, lineage, vision and judge records (src/lib/pictures); absent on other kinds and on pictures from before it was kept. */
  picture?: StoredPicture
  createdAt: number
  error: string | null
}

export type TakeState = 'queued' | 'running' | 'ready' | 'failed' | 'cancelled'

/** A judge's look at a take (contact sheets beside the clip's parts): a score 0–10, the worst problem, what to fix. */
export type TakeJudgement = {
  at: number
  score: number
  verdict: 'good' | 'morph' | 'drift' | 'jump' | 'wrong-motion' | 'artifacts' | 'other'
  notes: string
  problems: string[]
  fixes: string[]
}

export type ScratchTake = {
  id: string
  /** The row it was made for (null: an older take made from the draft). */
  rowId: string | null
  /** 1, 2, 3… within the session: how the user and Bit name it. */
  number: number
  createdAt: number
  state: TakeState
  error: string | null
  /** Exactly what it was made from: the clip (task, canvas, length, parts by key), the words, the prompt sent, the tuning (its seed). */
  clip: H3Clip
  words: H3Words
  prompt: string
  tuning: H3Tuning
  frames: number
  /** What it ran with, written when it starts. */
  recipe: H3Recipe | null
  timings: { queuedAt: number; startedAt: number | null; finishedAt: number | null }
  /** The finished clip's length. */
  seconds: number | null
  kept: boolean
  judgement: TakeJudgement | null
  /** Its last frame in words (the picture judge's look), so the row after starts where the take really ends; absent until made. */
  ending?: JudgeRecord | null
  /** H3Test: the recipe it was rendered with (its lane in the gallery); absent for a Scratch take. */
  lane?: H3RecipeId | null
  /** H3Test: the output whose sound this one cleaned (Clean sound: the same picture, the sound pass run on it); absent for a render. */
  soundFrom?: string
  /** Which of its derived files exist (the clip exists once `ready`). */
  files: { poster: boolean; last: boolean; sheet: boolean }
}

/** One change to a session: what the page's controls and Bit's tools send (domain/changes.ts applies them). */
export type ScratchChange =
  | { kind: 'name'; name: string }
  | { kind: 'parts'; parts: Partial<ScratchParts> }
  | { kind: 'words'; words: Partial<H3Words> }
  | { kind: 'video'; video: Partial<ScratchVideo> }
  | { kind: 'pictures'; look: Partial<ScratchLook> }
  /** What a row that opens a scene starts on (`opening`). */
  | { kind: 'opening'; opening: 'picture' | 'words' }
  | { kind: 'edits'; look: Partial<ScratchLook> }
  | { kind: 'music'; music: Partial<ScratchMusic> }
  | { kind: 'overrides'; overrides: ScratchSession['overrides'] }
  | { kind: 'rules'; rules: ScratchSession['rules'] }
  | { kind: 'select'; takeId: string | null }
  | { kind: 'active'; rowId: string }
  /** The string: add a row (after `after`, else at the end), change one, remove one, move one to `to` (0-based). */
  | { kind: 'addRow'; after?: string | null; words?: Partial<H3Words> }
  | { kind: 'row'; rowId: string; row: Partial<Omit<ScratchRow, 'id' | 'media'>> & { media?: Partial<ScratchRowMedia> } }
  /** Bit asks the page to switch Auto on (`autoAskedAt`). */
  | { kind: 'autoAsked'; at: number }
  /** H3Test: render this video again and every video after it, in order (`redo`); `rowId` null clears the ask once it is done. */
  | { kind: 'redo'; rowId: string | null; feedback?: string; at: number }
  /** H3Test: a recipe's checkpoints and LoRAs (null: back to the recipe as shipped). */
  | { kind: 'recipe'; recipe: H3RecipeId; choice: H3RecipeChoice | null }
  | { kind: 'removeRow'; rowId: string }
  | { kind: 'moveRow'; rowId: string; to: number }
  /** The length new rows start with (4–15 s, on the grid): every row that still ran the old one moves with it; rows with a length of their own keep it. */
  | { kind: 'length'; seconds: number }
  /** The string's voices, as a whole (ids `S1`…, each once). */
  | { kind: 'cast'; cast: H3Speaker[] }
  /** The Writer's script (null clears it); laying it out on the rows is the service's `applyScript`. */
  | { kind: 'script'; script: ScratchScript | null }

/** The page's one query: the session, its bin, its takes (newest first) and the runs in progress (takes and media by owner id). */
export type ScratchView = { session: ScratchSession; media: MediaItem[]; takes: ScratchTake[]; jobs: ImageJob[]; /** H3Test: its Auto run (`run.json`), null when none was started. */ run?: H3Run | null }

/** A session in the tree and the Scratch home. */
export type ScratchSummary = { id: string; name: string; updatedAt: number; takes: number; cover: { take: string } | { media: string } | null; kind: 'string' | 'test' }

/** H3Test's precooked recipes (domain/recipes.ts), one per MiniMax H3 mode: one button each. */
export const H3_RECIPE_IDS = ['fastest', 'turbo', 'turbo-nsfw', 'fasth3', 'quality', 'quality-fp8'] as const
export type H3RecipeId = (typeof H3_RECIPE_IDS)[number]
/** What the user may change in a recipe: the checkpoint per task (null: the mode's) and the LoRAs (strength null: the LoRA's page). */
export type H3RecipeChoice = { checkpoints?: { frames: string | null; references: string | null }; loras?: { name: string; strength: number | null }[] }

/**
 * An installed MiniMax H3 checkpoint, as /config and Bit list them (models from Civitai or the Hub beside the modes' own).
 * `format` is how its weights are stored: `int8` runs as it is; `bf16`, `fp16` and `fp8` run as their INT8 ConvRot copy,
 * made once beside them (`converted` once it exists); `int4`, `nvfp4` and others run as they are, where ComfyUI can.
 */
export type ScratchCheckpoint = {
  /** Its loader name in ComfyUI's `diffusion_models` (what `video.checkpoints` holds). */
  name: string
  title: string
  /** The task its page or name says it was made for (FL2VA: frames; Ref2VA: references), null when it does not say. */
  task: H3Task | null
  format: 'int8' | 'fp8' | 'bf16' | 'fp16' | 'fp32' | 'int4' | 'nvfp4' | 'other'
  /** Its INT8 ConvRot copy exists already. */
  converted: boolean
  /** A few-step (turbo, distilled) merge: it runs at its own steps and never with a turbo LoRA or turbo mode on top. */
  turbo: boolean
  /** The steps its page or its recipe gives, null when unknown. */
  steps: number | null
  nsfw: boolean
  /** Short notes for the person and Bit: the checkpoint its page names, pruned or full weights, size. */
  notes: string[]
}

/** Where a chosen checkpoint stands before it runs: ready (the name a run loads), its copy being made, running as it is, or not installed. */
export type CheckpointState =
  | { state: 'ready'; runs: string }
  | { state: 'converting'; title: string; progress: number | null }
  | { state: 'as-is'; runs: string; reason: string }
  | { state: 'missing' }

/** An installed MiniMax Music 3 checkpoint (the DiT the songs run on). */
export type ScratchMusicModel = { name: string; title: string; format: string; nsfw: boolean }

/** H3's modes as the page shows them: the catalog mode and whether its files are downloaded (per task). */
export type ScratchMode = {
  id: string
  label: string
  description: string
  steps: { frames: number; references: number }
  /** Whether the mode adds a LoRA per task (the turbo mode's): a turbo merge checkpoint never goes under one. */
  lora: { frames: boolean; references: boolean }
  files: { frames: 'ready' | 'missing' | 'downloading'; references: 'ready' | 'missing' | 'downloading' }
  progress: number | null
}
