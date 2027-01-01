/**
 * MiniMax H3, the one video model (open weights, ComfyUI core nodes `comfy_extras/nodes_minimax_h3.py`): what one clip is made
 * from. Shared by every plugin that makes H3 clips (Scratch and Scripts), the pure planning and prompt code beside this
 * file (`h3.ts`, `h3-prompt.ts`) and the server runner (`src/server/video/h3.ts`). Pure data: media are opaque keys the caller
 * maps to bytes when it runs.
 */

/**
 * Which H3 checkpoint and workflow a clip runs on.
 * - `frames`: the first/last-frame model (FL2VA, workflow `minimax-h3-fl2va`): words only, an exact first frame, an exact last
 *   frame, both, pictures guiding frames between, continuing a clip from its last frames, an audio clip placed at a time.
 * - `references`: the reference model (Ref2VA, workflow `minimax-h3-ref2va`): pictures, videos and audio as references the
 *   words point at (`<Picture N>`, `<Video N>`, `<Audio N>`); guides too, but no exact first or last frame.
 */
export type H3Task = 'frames' | 'references'

/** A picture pinned at a time (seconds; 0 is the first frame, the clip's length its last). */
export type H3Guide = { key: string; at: number }

/** A reference picture: a subject the words name (`<Subject N>`), with what it is and what to keep of it. */
export type H3ReferencePicture = {
  key: string
  /** The subject's name, as the words use it ("June", "the bike", "the clock shop"). */
  name: string
  /** What it is and how it looks or sounds, said once in `subject_definitions`. */
  notes: string
  /** How much of it the clip keeps: `retention_analysis`. */
  retention: H3Retention
}

/** How much of a visible reference the clip keeps (MiniMax's retention markers). */
export type H3Retention = 'fully_preserved' | 'partially_preserved' | 'attribute_transfer' | 'weak_reference'

/** How much of a reference sound the clip keeps (MiniMax's audio markers). */
export type H3AudioRetention = 'fully_copy' | 'partially_copy' | 'reference' | 'weak_reference'

/**
 * A reference video (2–15 s): the clip edits it (`edit`: "The target video is an edited version of <Video 1>."), continues it
 * (`continue`), follows its motion and structure (`structure`) or takes something from it (`reference`). With `audio`, its own
 * soundtrack goes in beside it (`ref_video_audio_N`, its `<Audio N>` label right before its `<Video N>`). `last` sends only its
 * last frames (a 17k+5 count, `h3TailFrames`; the runner cuts them with their sound): the model keeps a reference's first
 * frames and drops the rest, so a long take given whole would lose the end a continuation starts from.
 */
export type H3ReferenceVideo = {
  key: string; use: 'edit' | 'continue' | 'structure' | 'reference'; audio: boolean; notes: string; retention: H3Retention; last?: number | null
  /** How much of its own soundtrack (with `audio`) the clip keeps: an edit copies part of it by default, any other use only references it. */
  audioRetention?: H3AudioRetention
}

/**
 * A reference audio (2–15 s): a voice to speak with (`voice`, tied to a speaker id like `S1`), music to follow (`music`) or a
 * sound to copy (`copy`).
 */
export type H3ReferenceAudio = {
  key: string; use: 'voice' | 'music' | 'copy'; speaker: string | null; notes: string; retention: H3AudioRetention
  /** A voice reference longer than 4 s is sent as its first 4 s (longer ones cause lead-in mumble); `keep` sends it whole. */
  keep?: boolean
}

/** The kinds of control video H3's Fun ControlNet Union takes (v1: pose, depth, canny, HED, MLSD; 2.0 adds scribble, layout, gray). */
export type H3ControlType = 'pose' | 'depth' | 'canny' | 'hed' | 'mlsd' | 'scribble' | 'layout' | 'gray'

/**
 * OpenPose JSON (COCO-18 body in `pose_keypoints_2d`, flat x, y, score triplets in canvas pixels; hands and face optional), the
 * shape `src/lib/image-inference/control.ts` `PoseJson` and the ComfyUI node `AIStudioPoseFromJSON` take.
 */
export type H3PoseJson = {
  canvas_width: number
  canvas_height: number
  people: { pose_keypoints_2d: number[]; hand_left_keypoints_2d?: number[]; hand_right_keypoints_2d?: number[]; face_keypoints_2d?: number[] }[]
}

/** A pose rig: skeleton poses keyed at times (seconds), interpolated per frame into the control video. */
export type H3PoseRig = { width: number; height: number; keys: { at: number; pose: H3PoseJson }[] }

/**
 * Fun ControlNet: the clip follows a control video (`type`) made from a video (`preprocess`: run the type's preprocessor per
 * frame, e.g. DWPose; off: the video already is the control map) or from a pose rig; `inpaint` regenerates the white of `mask`
 * (a picture or a video) over `source` (a video), keeping the rest. `strength` 0–2 (1 is the model card's), `start`/`end` the
 * share of steps it acts on (ending near 0.6 keeps textures the control cannot describe).
 */
export type H3Control =
  | { type: H3ControlType; source: { kind: 'video'; key: string; preprocess: boolean } | { kind: 'rig'; rig: H3PoseRig }; strength: number; start: number; end: number }
  | { type: 'inpaint'; source: { kind: 'video'; key: string }; mask: string; strength: number; start: number; end: number }

/**
 * Everything one clip is made from, by task. Keys are the caller's media keys (a Scratch media id, a Scripts picture id); the
 * runner gets their bytes in `H3RunInput.media`. Counts are capped by `H3_LIMITS` (`h3.ts`); `h3Problems` says what is wrong.
 */
export type H3Clip = {
  task: H3Task
  /** The clip's length in seconds (4–15); its frame count is `h3Frames(seconds)` (the 17k+5 grid at 24 fps). */
  seconds: number
  /** The canvas: multiples of 32, the area at most 768×1344 (`h3Canvas`). */
  width: number
  height: number
  /** `frames`: the exact first frame (stretched to the canvas). */
  first: string | null
  /** `frames`: the exact last frame (cover-cropped). */
  last: string | null
  /** Pictures guiding frames between (either task; cover-cropped). */
  guides: H3Guide[]
  /**
   * `frames`: continue a clip: its last 22 frames (and, with `audio`, their sound) open this clip, so the motion, the voices and
   * the room carry on. The key is a video.
   */
  continueFrom: { key: string; audio: boolean } | null
  /** An audio clip placed at a time: its sound plays there (a set line for lip-sync, a soundtrack); cropped to the clip. */
  audioAt: { key: string; at: number } | null
  /** `references`: up to 9 pictures. */
  pictures: H3ReferencePicture[]
  /** `references`: up to 3 videos. */
  videos: H3ReferenceVideo[]
  /** `references`: up to 3 audio clips. */
  audios: H3ReferenceAudio[]
  control: H3Control | null
}

/**
 * A speaker: a voice with a stable id (`S1`), described on first mention (who, age, pitch, timbre, pace, accent); `name` is what
 * the shots call them ("June", "the stranger"), written before the id each time they speak.
 */
export type H3Speaker = {
  id: string; voice: string; name?: string
  /** The age the user or the story states for the person (Scratch's adult rule reads it); absent or null: not stated. */
  age?: number | null
}

/**
 * A spoken line: verbatim words in their language, in a shot; `voiceover` keeps the lips closed. `action` is what the speaker
 * does as they say it ("looks up from the till"), written before "says", so speech and action stay in playback order. `after`
 * places it inside its shot, in playback order: after that many of the shot's sentences (0: before the first); absent, the line
 * comes after the whole shot's text.
 */
export type H3Line = {
  id: string; speaker: string; language: string; words: string; shot: number; voiceover: boolean; action?: string; after?: number
  /** Other speaker ids that say the line with the speaker (a joint line, written `(S1,S2)`). */
  with?: string[]
  /** The line runs across a cut inside the clip: `<scenetrans>` is written at both sides of it. */
  crossesCut?: boolean
  /** The line runs to the end of the clip: `<|cutoff|>` closes it instead of a warning about the budget. */
  cutoff?: boolean
}

/**
 * A shot inside the clip: shot 1 starts at 0; a later shot cuts in at `at` seconds (`[Shot N] At MM:SS.mmm, the camera cuts
 * to …`). `text` is what happens and how the camera moves, in plain English.
 */
export type H3Shot = { id: string; at: number; text: string }

/**
 * Where everything is when a shot opens and which way it moves, all in camera terms (what the picture shows, never what is
 * ahead of a character). written as sentences by `stagingSentences` (`h3-prompt.ts`).
 */
export type H3Staging = {
  camera: { place: 'behind' | 'in front' | 'left side' | 'right side' | 'above' | 'below' | 'inside'; height: 'low' | 'eye' | 'high'; of: string | null }
  placements: { name: string; spot: 'left' | 'centre' | 'right' | 'foreground' | 'background' | 'far end' | 'off screen'; facing: 'camera' | 'away from camera' | 'frame left' | 'frame right'; worn?: string | null; in?: string | null }[]
  move: { who: string; direction: 'toward camera' | 'away from camera' | 'left to right' | 'right to left' | 'up' | 'down' | 'none'; toward: string | null }
}

// ---- Blocking: the geometry of a shot as data ---------------------------------------------------------

/** A box on the frame in thousandths of its width and height (0–1000, origin top-left): `x`,`y` the top-left corner, `w`,`h` the size. */
export type H3BlockingBox = { x: number; y: number; w: number; h: number }
/** Which way a person or thing faces, relative to the camera. */
export type H3BlockingFacing = 'front' | 'back' | 'left' | 'right'
/**
 * One person, prop or set piece in a shot's blocking track: where its box is when the shot opens (`start`), where it ends
 * (`end`, null: it stays put), optional midpoints (`mid`, `at` a share of the shot 0–1), which way it faces (`facing`, and
 * `facingEnd` when it turns), what it is inside and seen in (`inside`: a vessel's name) and, for an outfit, who wears it
 * (`worn`: it then has no box of its own and is never a reference subject). `name` is the entity's name as the words use it.
 */
export type H3BlockingEntity = {
  name: string
  kind: 'character' | 'prop' | 'set'
  start: H3BlockingBox
  end: H3BlockingBox | null
  mid?: { at: number; box: H3BlockingBox }[]
  facing: H3BlockingFacing
  facingEnd?: H3BlockingFacing | null
  inside: string | null
  worn: string | null
}
/**
 * The camera of a blocking track: `angle` is the camera's side of the action (`plate`: the set plate's own angle, so a depth
 * control of the plate pins it), `height` its height, and `move` the one official camera move of the shot (`H3CameraMove`,
 * `h3.ts`), with its amplitude and speed when they matter; null: a static shot.
 */
export type H3BlockingCamera = {
  angle: 'plate' | 'front' | 'back' | 'left' | 'right' | 'above' | 'below'
  height: 'low' | 'eye' | 'high'
  move: string | null
  amplitude?: 'small' | 'large' | null
  speed?: 'slow' | 'fast' | null
}
/**
 * A shot's blocking track: the camera and every entity's boxes over the shot. Code turns it into the layout control video, the
 * depth plate, the first and last frames, the reference views by facing, the retention lines and the screen-coordinate
 * sentences (`H3BlockingWords`) the prompt carries.
 */
export type H3Blocking = { camera: H3BlockingCamera; entities: H3BlockingEntity[] }
/** The sentences code wrote from a blocking track for the prompt (where everyone starts and ends on screen, facing which way, the one camera move), written before shot 1's own words. */
export type H3BlockingWords = { sentences: string[] }

/**
 * The reference pictures the compiler wired as the exact first and last frames too, by their `<Picture N>` number (1-based among the
 * clip's reference pictures): `renderH3Prompt` names them in the references task's retention lines. Null or absent: none.
 */
export type H3PinnedPictures = { first?: number | null; last?: number | null }

/** The clip's words, rendered into MiniMax's prompt format by `renderH3Prompt` (`h3-prompt.ts`). */
export type H3Words = {
  /** How it looks: style first ("Cinematic, live-action, 35 mm film grain, dusk blue-grey light"). */
  style: string
  /** At least one shot. */
  shots: H3Shot[]
  /** Where everything is when the shot opens, in camera terms; written before shot 1's own words. Null or absent adds nothing. (Scratch) */
  staging?: H3Staging | null
  /** The sentences code wrote from the shot's blocking track (`H3BlockingWords`), written where `staging` would be; null or absent adds nothing. */
  blocking?: H3BlockingWords | null
  speakers: H3Speaker[]
  lines: H3Line[]
  /**
   * The people in the clip, by name: a person in frame with no line in the whole clip "stays silent" only when named here. Absent,
   * every name the blocking and staging put in frame counts, props and sets too.
   */
  people?: string[]
  /** `overall_soundscape`: ambience, foley, non-verbal sounds (1–4 sentences). Empty renders as N/A. */
  soundscape: string
  /** `non_diegetic_music`: score over the clip (1–3 sentences). Empty renders as N/A. */
  music: string
  /** `references` only: the summary after its task prefix (the prefix is written for you from the references' uses). */
  summary: string
  /** Style embeddings shipped with H3 (`minimaxh3_bullet_time`, …), added as `embedding:<name>`. */
  embeddings: string[]
  /** The exact prompt to send instead of rendering the fields (the user's "Edit raw"); null renders. */
  raw: string | null
}

/** Block-sparse attention: VSA (only for weights trained with it: FastH3), training-free Sol-Attn or SLA, and the share of steps it skips at the start and stops at. */
export type H3Sparse = { method: 'vsa' | 'sol-attn' | 'sla'; value: number; start: number; end: number }

/**
 * How a clip runs: the engine mode (catalog `engines[minimax-h3].modes`: `quality`, `fast`, `turbo`, …) and overrides of the
 * mode's own values (null keeps the mode's). LoRAs come after the mode's own.
 */
export type H3Tuning = {
  mode: string
  quality: 'draft' | 'final'
  steps: number | null
  sampler: string | null
  scheduler: string | null
  shift: { video: number; audio: number } | null
  attention: 'kitchen' | 'pytorch' | null
  /** false: dense attention even if the mode is sparse; null: the mode's. */
  sparse: H3Sparse | false | null
  /** How big reference pictures enter the model: scaled to the canvas (`match`, faster) or up to a 2048 px short edge (`max`, best identity). */
  refDetail: 'match' | 'max'
  /** A strength of null follows the LoRA's page recommendation (else 1); `runH3Clip` resolves it before the run is planned. */
  loras: { name: string; strength: number | null }[]
  seed: number
  /**
   * The checkpoint the run's task loads in place of the mode's (an H3 model installed from Civitai or the Hub, by its loader name
   * in `diffusion_models`), or null for the mode's own. A bf16, fp16 or fp8 file runs as its INT8 ConvRot copy (made once).
   */
  checkpoint: string | null
  /**
   * The sound pass: after the render, the picture is frozen and only the audio is re-denoised on the base model without any LoRA
   * (turbo and concept LoRAs make the hum). `auto`: on when the take used a LoRA beyond the mode's own. Absent: auto, 8 steps, 0.7.
   */
  sound?: { pass: 'auto' | 'on' | 'off'; steps: number; denoise: number }
}

/** What a run made it with: stored on the take beside its prompt (`model`: the checkpoint it loaded, as chosen). */
export type H3Recipe = { mode: string; task: H3Task; workflow: string; model: string; steps: number; sampler: string; scheduler: string; shift: { video: number; audio: number } | null; loras: { name: string; strength: number }[]; /** the sound pass ran */ sound?: boolean }

/** Aspect presets for the canvas (`h3Canvas`); `auto` follows the first picture (or 16:9 without one). */
export type H3Aspect = 'auto' | '16:9' | '9:16' | '1:1' | '4:3' | '3:4' | '21:9' | '2:3' | '3:2'
