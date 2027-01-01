import type { AgentSessionOverrides } from '~/lib/agents/overrides'
import type { LoraStep } from '~/lib/image-inference/loras'
import type { PictureSetup } from '~/lib/picture-setup/types'
import type { ImageJob } from '~/lib/image-runs/types'
import type { JsonObject } from '~/lib/json'
import type { RefineChoice } from '~/lib/image-inference/refine'
import type { FaceChoice } from '~/lib/image-inference/face'

/**
 * Video › Scripts: one session is one script. The World (characters, objects, places, each with appearances and
 * drawings) and each shot's events are the only truth; a shot's start and end states, its inputs, blocking, prompt and H3 spec
 * are derived from them (domain/state.ts, domain/derive.ts). Nothing is judged by a model and nothing waits for approval: a
 * drawing feeds the shots as soon as it is drawn, and the user changes what they do not like by asking Bit or editing it. Every
 * id is a uuidv7 string made by the server; every name is the user's or Bit's words.
 */

// ---- the World ---------------------------------------------------------------------------------------------------

/**
 * A character is drawn bare (its body, face and hair: the references H3 keeps a person from); what they wear is an outfit, drawn on
 * its own and worn in a shot (`EntityState.wearing`), so the same person can change clothes and stay the same person.
 */
export type EntityKind = 'character' | 'outfit' | 'object' | 'place'

/** The views a drawing is made from: a character's turnaround and face; an object's front, side and detail; a place's plates. */
export type DrawingView = 'front' | 'three-quarter' | 'side' | 'back' | 'face' | 'detail' | 'wide' | 'close'
/** The views each kind is drawn in, in the order the World view shows them. */
export const KIND_VIEWS: Record<EntityKind, readonly DrawingView[]> = {
  character: ['front', 'three-quarter', 'side', 'back', 'face'],
  outfit: ['front', 'back'],
  object: ['front', 'side', 'detail'],
  place: ['wide', 'close'],
}

/** One drawing slot of an appearance: the picture in it (an item of the pool). It feeds the shots as soon as it is drawn. */
export type Drawing = {
  id: string
  view: DrawingView
  /** a place's plate: which side of the place the camera stands on, or which zone a close plate shows (null: the main one) */
  side: string | null
  item: string | null
}

/**
 * How an entity looks for some scenes: a character's outfit or condition ("work clothes", "soaked"), an object's state ("full",
 * "lid open"), a place's light or dressing ("night, lamps on"). `scenes` empty: every scene that does not name another.
 */
export type Appearance = {
  id: string
  label: string
  /** what differs from the card, in detail (clothes, hair, damage, contents, light) */
  description: string
  /** Danbooru-style tags for what this look adds (clothes, hair changes, damage); absent or '': none */
  tags?: string
  scenes: string[]
  drawings: Drawing[]
}

/** A part of a place where people and things can be: "the booth by the window", "the counter", "the doorway". */
export type Zone = {
  id: string
  name: string
  description: string
  /** where the zone sits in the frame from the place's main camera side, thousandths (blocking's default boxes) */
  x: number
  y: number
}

export type Entity = {
  id: string
  kind: EntityKind
  /** the name the script calls it by; unique in the session (case-insensitive) */
  name: string
  /** the detailed card: a character's age, build, face, skin, hair, marks; an object's size, material, colour, parts; a place's layout, landmarks and light */
  card: string
  /** Danbooru-style tags for the entity itself (a character: count tag first, hair, eyes, skin, build); absent or '': none */
  tags?: string
  /** a character who speaks: age, gender, pitch, timbre, pace, accent ("" for none) */
  voice: string
  /** a voice sample (an item: audio) the shots speak with, or null */
  voiceItem: string | null
  appearances: Appearance[]
  /** places only */
  zones: Zone[]
  /**
   * characters: their age in years as the story has it (null or absent: not stated). It changes nothing about how they are drawn
   * (domain/derive.ts `bodyOf`); it is story detail only.
   */
  age?: number | null
  /**
   * characters: their own adult picture LoRAs (a body or anatomy LoRA made for them, a woman's or a man's), used with the script's
   * `adultLoras.picture` on every picture showing them bare, only while the workspace allows adult content (absent: none)
   */
  adultLoras?: LoraChoice[]
  /** its own picture setups by job over the script's (absent: the script's for every job) */
  pictures?: JobSetups
  /** written by older scripts in place of `pictures`; read only while `pictures` is absent */
  engines?: EntityEngines
  createdAt: number
  updatedAt: number
}

// ---- states and events -----------------------------------------------------------------------------------------

export type Posture = 'standing' | 'sitting' | 'lying' | 'kneeling' | 'crouching' | 'walking' | 'running'
export type HandSide = 'left' | 'right'
/** What one hand does: free, holding an entity, touching or resting on one (an entity id, or a few words for a body part: "her hair") */
export type HandState = { action: 'free' | 'holding' | 'touching' | 'resting'; target: string | null }
/** Which way someone faces, from the camera's side of the place, or towards another entity (its id) */
/** up and down: lying face up or face down, or looking straight up or down */
export type Facing = 'camera' | 'away' | 'left' | 'right' | 'up' | 'down' | { toward: string }

/**
 * One entity at one moment. People use every field; objects use `where`, `heldBy` and `appearance`; places only `appearance`.
 * `where.zone` is a zone id of the scene's place; `where.on` an entity id (sitting on the bench, inside the car, on the table).
 */
export type EntityState = {
  entity: string
  present: boolean
  where: { zone: string | null; on: string | null }
  posture: Posture
  facing: Facing
  hands: Record<HandSide, HandState>
  /** an entity id or a few words ("the door", "down"); null: not stated */
  gaze: string | null
  expression: string
  /** the appearance in force (an appearance id of the entity), null: its first */
  appearance: string | null
  /** objects: who holds it and in which hand */
  heldBy: { entity: string; hand: HandSide } | null
  /** characters: the outfits they wear (outfit entity ids), outermost last; empty: bare. Older states may lack it. */
  wearing?: string[]
  /** how wet the person, outfit or object is; dry unless the story says otherwise */
  wetness?: Wetness
  /** objects: what they physically are doing (open, full, hot, spilled) */
  prop?: PropCondition
  /**
   * characters: in the scene but not seen (behind a door, on the phone, a voice over the shot): heard, never drawn, so they need no
   * drawings and their lines are voices without a mouth on screen
   */
  offscreen?: boolean
}

/** How wet someone or something is: dry, damp, or soaked through. */
export type Wetness = 'dry' | 'damp' | 'soaked'

/** What an object is physically doing: an umbrella open, a cup full and hot, a bottle spilled. */
export type PropCondition = {
  /** an umbrella, a door, a lid: open or closed */
  open?: boolean
  /** a cup, a bottle, a plate: how much is in it */
  contents?: 'full' | 'half' | 'empty'
  /** a drink or food: still hot */
  hot?: boolean
  /** spilled, broken or emptied on something */
  spill?: boolean
}

/** Where a scene is: inside, outside, under a roof but open to the air, or in a vehicle. */
export type Space = 'indoor' | 'outdoor' | 'sheltered' | 'vehicle'
/** What protects someone from the weather in a scene. */
export type Cover = 'none' | 'shelter' | 'awning' | 'canopy' | 'doorway' | 'umbrella' | 'vehicle'
/** What the ground is like underfoot. */
export type Surface = 'dry' | 'wet' | 'icy' | 'muddy'

/** The scene's weather, what cover it has and what the ground is like. These are facts the script must keep, not adjectives. */
export type SceneConditions = {
  space: Space
  weather: {
    rain: 'none' | 'drizzle' | 'rain' | 'downpour'
    wind: 'none' | 'light' | 'strong'
    temperature: 'freezing' | 'cold' | 'mild' | 'warm' | 'hot'
  }
  /** what protects someone from rain here */
  cover: Cover
  surface: Surface
  /** the light and the air, in a sentence ("pale lamps, rain in the air") */
  note?: string
}

/** Every present entity's state, by entity id. */
export type StateSnapshot = Record<string, EntityState>

/** The verbs the rules engine applies (domain/state.ts `applyEvent`); `other` takes explicit changes. */
export type Verb =
  | 'pick-up' | 'set-down' | 'hand-to' | 'let-go' | 'touch' | 'rest-on'
  | 'sit' | 'stand' | 'lie-down' | 'kneel' | 'crouch' | 'walk-to' | 'run-to' | 'stop'
  | 'turn-to' | 'look-at' | 'put-on' | 'take-off' | 'open' | 'close' | 'enter' | 'leave' | 'express' | 'other'

/**
 * A shot's events in playback order. An action: `subject` does `verb` (with `object`, `to` a zone or entity, the hand used),
 * `text` is the sentence the script reads ("June sets the cup on the table"); `changes` set fields explicitly for `other`.
 * A line: `speaker` says `text`, `how` is the delivery ("quietly, not looking up").
 */
export type ShotEvent =
  | {
    kind: 'action'
    id: string
    subject: string
    verb: Verb
    object: string | null
    to: string | null
    hand: HandSide | 'both' | null
    text: string
    changes: Partial<Omit<EntityState, 'entity'>> | null
  }
  | { kind: 'line'; id: string; speaker: string; text: string; how: string }

export type CameraAngle = 'front' | 'three-quarter' | 'side' | 'back' | 'over-shoulder' | 'top' | 'low'
export type CameraHeight = 'low' | 'eye' | 'high'
export type Framing = 'wide' | 'full' | 'medium' | 'close' | 'extreme-close'
export type CameraMove = 'static' | 'pan-left' | 'pan-right' | 'tilt-up' | 'tilt-down' | 'push-in' | 'pull-out' | 'track-left' | 'track-right' | 'orbit' | 'handheld'
export type Camera = {
  angle: CameraAngle
  height: CameraHeight
  framing: Framing
  move: CameraMove
  /** the side of the place the camera stands on (a drawing side of the place's wide plates), null: the main one */
  side: string | null
  /** whom or what the camera favours (an entity id), null: the action's subject */
  subject: string | null
}

// ---- story, scenes, shots ----------------------------------------------------------------------------------------

/**
 * What a scene says about how each entity opens, by entity id: only the fields it states. The rest carries over from where the scene
 * before left them (or the defaults when time passed or nothing came before).
 */
export type SceneStart = Record<string, Partial<EntityState>>

export type Scene = {
  id: string
  title: string
  /** the place entity id, or null */
  place: string | null
  /** "night", "early morning, rain" */
  time: string
  /** the scene as prose; entities named as @Name (exact World names) */
  prose: string
  /** entity ids present in the scene (the place is implied) */
  present: string[]
  /** the appearance each present entity wears or is in for this scene (entity id → appearance id) */
  appearances: Record<string, string>
  /** the scene's start state for its present entities; missing fields come from the previous scene's end (or the defaults) */
  start: SceneStart
  /** true: time passed since the scene before, so `start` stands on its own instead of continuing that scene's end */
  timePassed: boolean
  /**
   * the scene's soundscape, what every shot of it sounds like (one close, clear sound first, then the room: "sheets rustling and
   * close breathing, the hum of the city beyond the window"); absent or empty: written from the place and time, since a take told
   * N/A comes out as hiss
   */
  sound?: string
  /** where it is, the weather, the cover and the ground: the physical facts every shot of it keeps (absent in older scenes: dry, mild, outdoors) */
  conditions?: SceneConditions
  createdAt: number
  updatedAt: number
}

/** auto: Frames when the shot has a first frame (a scene drawing, a pin or the take before), else References */
export type ShotModel = 'auto' | 'references' | 'frames'

/**
 * A LoRA a shot uses: its loader name, strength, and the trigger words its page gives (kept with the choice, so the words that wake it
 * are put at the start of the picture's caption or the take's words without asking the library again). `adult`: the library marks it
 * adult content, so it is used only while the workspace allows adult content (its NSFW setting).
 */
export type LoraChoice = { name: string; strength: number; triggers?: string[]; adult?: boolean }

/**
 * An engine with its model and LoRAs for one job: drawing (the first picture of a look), editing (its other views, edits asked for,
 * scene drawings) or bare references (the first drawing of a character in a workspace that allows adult content). A field absent or
 * null falls back to the script's own choice for that job (domain/defaults.ts `drawOn`, `editOn`, `bareOn`).
 */
export type EngineChoice = {
  engine: string; model: string | null; loras: LoraChoice[]; textEncoder?: string | null
  /** run settings from the resolved picture setup */
  steps?: number | null; vae?: string | null; refine?: RefineChoice | null; face?: FaceChoice | null; sampler?: string | null; scheduler?: string | null; cfg?: number | null; negative?: string | null
}
/**
 * The picture jobs of a script, each with a picture setup of its own (domain/pictures.ts): `draw` the first drawing of each character,
 * outfit, object and place (a front, a wide plate); `edit` the other views, the edits asked for and every scene drawing (frames);
 * `bare` a character's bare front while the workspace allows adult content (it inherits the drawing job).
 */
export type PictureJob = 'draw' | 'edit' | 'bare'
/**
 * One level's own picture setups by job (lib/picture-setup `PictureSetup`: only the fields it changes). The script's level sits
 * over the workspace's picture defaults; an entity's over the script's. A job absent or null sets nothing at that level.
 */
export type JobSetups = Partial<Record<PictureJob, PictureSetup | null>>
/** An entity's own engines as scripts before `pictures` stored them (read only when it has no `pictures`). */
export type EntityEngines = { draw?: Partial<EngineChoice> | null; edit?: Partial<EngineChoice> | null; bare?: Partial<EngineChoice> | null }

export type Shot = {
  id: string
  scene: string
  name: string
  /** length in seconds (the H3 grid rounds it) */
  seconds: number
  events: ShotEvent[]
  camera: Camera
  model: ShotModel
  /**
   * starts on the previous shot's chosen take's last frame (that shot's end state carries over exactly). In a continuous script
   * (`settings.flow`) every shot after a scene's first continues whether or not this is set, unless `fresh` is.
   */
  continues: boolean
  /** a continuous script only: this shot starts from its own scene drawing (a cut), not from the take before; absent: false */
  fresh?: boolean
  /**
   * what is heard during this shot beyond the scene's soundscape: the non-verbal sounds of what happens, close and in order ("her
   * breath quickens, the bed frame creaks in rhythm, a low groan from him"); MiniMax H3 makes every sound from the words, so a shot
   * that says nothing about its sound gets only the room
   */
  sound?: string
  /** the user's pins over the derived inputs: an item for the first or last frame, reference items that replace the derived ones */
  pins: { first: string | null; last: string | null; references: string[] | null }
  /** the user's own prompt words; null: the derived prompt */
  promptOverride: string | null
  /** the drawing engine's LoRAs its scene drawings (first and last frame) are drawn with, after the script's own; absent: none */
  pictureLoras?: LoraChoice[]
  /** MiniMax H3 LoRAs its takes render with, after the preset's and the script's own; absent: none */
  videoLoras?: LoraChoice[]
  chosenTake: string | null
  /** bumped whenever anything that shapes its render changes */
  rev: number
  createdAt: number
  updatedAt: number
}

/** How two takes meet in the stitched film: a straight cut, a crossfade, a dip through black. */
export type FilmJoin = 'cut' | 'dissolve' | 'dip'
/** How the film is stitched: the join inside a scene and between scenes, and how long a dissolve or dip lasts (frames at 24 fps). */
export type FilmSettings = { within: FilmJoin; between: FilmJoin; overlapFrames: number }
/** What a stitched film was made from, kept in its recipe: each shot's take at its revision, in story order, and the shots left out. */
export type FilmRecipe = FilmSettings & { kind: 'film'; takes: { shot: string; item: string; rev: number }[]; skipped: string[] }

/**
 * How a script's shots are made: `shots`, each from its own scene drawing (a cut between every shot), or `continuous`, every shot
 * after a scene's first opening on the take before it (its last frame, its last frames as the continuation H3 carries on from, and
 * the shot's references), rendered in story order one after another and stitched with plain cuts, so a scene plays as one video.
 */
export type ScriptFlow = 'shots' | 'continuous'

export type ScriptsSettings = {
  /** how the shots are made (absent in older scripts: `shots`; a new script is `continuous`) */
  flow?: ScriptFlow
  /**
   * whether the drive checks its work (absent in older scripts: off): on, every scene drawing and take is counted by vision, cut onto a
   * contact sheet, looked at and judged by Bit, remade after a bad verdict, and only passed takes go into the film; off, nothing is
   * judged: a take is used as soon as it is made
   */
  checks?: boolean
  /** whether the script is adult (absent: not); Scripts' adult pictures and takes follow it */
  adult?: boolean
  /**
   * the script's own picture setups by job (/config): what the drawing, editing and bare-reference jobs change over the
   * workspace's picture defaults; absent in older scripts, whose `imageModel`, `imageLoras`, `textEncoder`, `editEngine`, `editModel`,
   * `editLoras` and `adultDrawing` are read in its place (domain/pictures.ts `jobSetups`)
   */
  pictures?: JobSetups
  /** the image engine the drawing job starts from when no level picks one (the New script dialog's choice) */
  imageEngine: string
  /** older scripts: the drawing model (null: the engine's default); read only while `pictures` is absent */
  imageModel: string | null
  /** older scripts (read only while `pictures` is absent): the edit engine, its model and LoRAs, the drawing LoRA tree and the text encoder */
  editEngine?: string
  editModel?: string | null
  editLoras?: LoraChoice[]
  imageLoras?: LoraStep[]
  textEncoder?: string | null
  /** the H3 preset takes render at (an id of the engine's presets) */
  preset: string
  /** the video engine's own choices over the preset: a checkpoint per task (null: the preset's) and LoRAs after the preset's; absent in older scripts */
  video?: {
    frames: string | null; references: string | null; loras: { name: string; strength: number | null }[]; /** the sound pass after a take (absent: auto, 8 steps, 0.7) */ sound?: { pass: 'auto' | 'on' | 'off'; steps: number; denoise: number }
    /** the takes' steps, sampler, scheduler and flow shifts over the preset's (absent or null: the preset's, then the speed rules); what is set here stays */
    steps?: number | null; sampler?: string | null; scheduler?: string | null; shift?: { video: number; audio: number } | null
    /** attention (`kitchen`: Comfy Kitchen's fast INT8; `pytorch`: exact), sparse attention (`false`: dense) and reference detail over the preset's; absent or null: the preset's */
    attention?: 'kitchen' | 'pytorch' | null; sparse?: { method: 'sol-attn' | 'vsa' | 'sla'; value: number; start: number; end: number } | false | null; refDetail?: 'match' | 'max' | null
  }
  /** set once the H3 LoRAs above were upgraded to follow their pages (a stored 1, the old default, became null); a 1 typed later stays */
  videoLorasFollowPages?: true
  canvas: { width: number; height: number }
  /** how the film is stitched (absent: cuts inside a scene, a dissolve of 12 frames between scenes) */
  film?: FilmSettings
  /**
   * the LoRAs every picture (`picture`: a character's bare references and the scene drawings) and take (`video`) that shows a stated
   * adult bare runs with, on top of the shot's own; used only while the workspace allows adult content (absent: none)
   */
  adultLoras?: { picture: LoraChoice[]; video: LoraChoice[] }
  /** older scripts (read only while `pictures` is absent): the engine, model and LoRAs a character's bare front was drawn on */
  adultDrawing?: { engine: string; model: string | null; loras?: LoraChoice[] } | null
}

export type DriveScope = 'story' | 'world' | 'drawings' | 'takes'
/**
 * `shots`: only these shots are drawn, framed and rendered (null: every shot of `scenes`); the story and World are always written
 * whole. `shotNumbers`: shots asked for by their number in story order before the script had them ("make shot 1" of a story still to
 * be written), applied once it does.
 */
/**
 * `endless`: a drive over the whole script that keeps going: once every shot has its take and the film is stitched, Bit writes the next
 * scene and the drive makes it, until the user stops it (absent in older drives: not).
 */
/** `noFilm`: the drive stops at the takes when asked for them alone; else a drive over the script or a scene ends with the film stitched. */
/**
 * `more`: how many times this drive asked Bit for more shots because the script is shorter than the user asked (at most
 * `MORE_SHOTS_TRIES`, domain/drive.ts; absent: none yet).
 */
export type Drive = { goal: string; until: DriveScope; scenes: string[] | null; shots?: string[] | null; shotNumbers?: number[] | null; endless?: boolean; noFilm?: boolean; more?: number; startedAt: number; halted: string | null }

/** One step of Bit's plan for the script: what he will do next, and whether it is done. */
export type PlanStep = { id: string; text: string; done: boolean }
/** One fact or decision Bit keeps about the script (who is who, an arrangement, what the user asked for). */
export type MemoryNote = { id: string; text: string }
/** One scene of the whole story the user asked for, in order: its title and what happens in it, in one line. */
export type OutlineScene = { id: string; title: string; what: string }
/**
 * How much the user asked for, read in code from their own words (`askedSize`, src/lib/video/asked.ts): a number of scenes, of shots
 * and a running time in seconds (null: not stated), with the words it was read from.
 */
export type AskedFor = { scenes: number | null; shots: number | null; seconds: number | null; words: string }
/**
 * Bit's own memory of the script: his plan and his notes, shown in his State at every step; `outline`, the whole story's scenes in
 * order (scene N of the outline is written once the script has N scenes), and `asked`, the size the user asked for (absent: none).
 */
export type ScriptMemory = { plan: PlanStep[]; notes: MemoryNote[]; outline?: OutlineScene[]; asked?: AskedFor }

export type ScriptsSession = {
  id: string
  name: string
  revision: number
  /**
   * `medium`: how every picture is rendered, in a few words ("realistic photograph", "anime cel illustration"): the reference pictures
   * use it alone, scene drawings and takes with `style` (light, lens, colour, mood); absent in older scripts, which cannot draw until set
   */
  story: { logline: string; premise: string; style: string; styleTags?: string; medium?: string }
  entities: Entity[]
  /** in story order */
  scenes: Scene[]
  /** grouped by scene, in order within each scene */
  shots: Shot[]
  settings: ScriptsSettings
  drive: Drive | null
  overrides: AgentSessionOverrides | null
  /** Bit's own plan and notes for the script, shown in his State every step; absent in older scripts. */
  memory?: ScriptMemory
  createdAt: number
  updatedAt: number
}

// ---- the pool --------------------------------------------------------------------------------------------------

/**
 * What a take was made from, kept on it when it is queued so the page can say what changed since (domain/derive.ts `takeChanges`):
 * the shot's words and camera, the states it starts and ends in, and every picture and sound it read at the revision it had.
 */
export type TakeBasis = {
  events: ShotEvent[]
  camera: Camera
  seconds: number
  model: 'references' | 'frames'
  continues: boolean
  prompt: string
  preset: string
  canvas: { width: number; height: number }
  inputs: { role: 'reference' | 'first' | 'last' | 'voice'; item: string; rev: number; label: string }[]
  start: StateSnapshot
  end: StateSnapshot
  /** the shot's own MiniMax H3 LoRAs (absent on takes made before they were kept) */
  videoLoras?: LoraChoice[]
  /** a continued take: the take it carries on from and how many of its last frames it opened with (absent: none) */
  continued?: { take: string; rev: number; frames: number } | null
}

/** The finishing runs of a take: 48 or 60 fps by RIFE, a 2× FlashVSR upscale, its sound redone, its faces redone. */
export type FinishOp = 'fps48' | 'fps60' | 'upscale' | 'sound' | 'faces'
/** A take made from another take by a finishing run: the take it came from and how. */
export type TakeFinish = { from: string; op: FinishOp }

export type MediaFacts = {
  type: 'image' | 'video' | 'audio'
  ext: string
  contentType: string
  bytes: number
  width?: number
  height?: number
  frames?: number
  fps?: number
  seconds?: number
  hasAudio?: boolean
}

/** drawing: a World drawing; frame: a shot's first, last or a take's last frame; take: an H3 render; film: the takes stitched; upload: a file the user dropped in */
export type ItemKind = 'drawing' | 'frame' | 'take' | 'film' | 'upload'
export type ItemState = 'queued' | 'running' | 'ready' | 'failed' | 'cancelled'

/**
 * A verdict on a take or a scene drawing: the rules' (vision counted the people in its frames against the shot: `by` 'rules'), the
 * model's (Bit looked at it against the World and the shot's words: `by` 'model') or the user's. `problems` are plain sentences;
 * `ok` false with none is a bare refusal.
 */
export type ItemCheck = {
  by: 'rules' | 'model' | 'user'
  ok: boolean
  problems: string[]
  at: number
  /** a take: how it ends as Bit saw it (who is where, lying or sitting, facing which way, holding what): the words the next shot opens on */
  ends?: string
  /** what the rules measured (frames sampled and their people counts), kept on a model verdict too */
  signals?: { frames: number; counted: number; people: number[]; expected: { min: number; max: number; partial: boolean }; darkAt?: number }
  /** the rules' own verdict, kept when a model or user verdict replaces `by`/`ok`/`problems` */
  rules?: { ok: boolean; problems: string[] }
}

export type ScriptsItem = {
  id: string
  kind: ItemKind
  state: ItemState
  label: string
  rev: number
  error: string | null
  media: MediaFacts | null
  /** what it is for */
  for: { entity: string | null; appearance: string | null; drawing: string | null; view: DrawingView | null; shot: string | null; role: 'first' | 'last' | 'take-end' | null }
  /** how it was made: engine, workflow, model, prompt, seed, timings (shown in Shot focus and the drawing's menu) */
  recipe: JsonObject | null
  /** the items it was made from, at their revisions */
  inputs: { item: string; rev: number; as: string }[]
  /** a take or frame: the derivation key of its shot when it was made (domain/derive.ts `shotKey`); differs from now: stale */
  key: string | null
  /** a take: what it was made from (absent on takes made before it was kept) */
  basis?: TakeBasis | null
  /** a take made from another take by a finishing run */
  finish?: TakeFinish | null
  /** a take or frame: the newest verdict on it (the rules' when it was made, the model's once Bit looked); absent: not checked */
  check?: ItemCheck | null
  createdAt: number
  updatedAt: number
}

// ---- changes (domain/changes.ts `applyChange`) ------------------------------------------------------------------

export type ScriptsChange =
  | { type: 'rename'; name: string }
  | { type: 'story'; patch: Partial<ScriptsSession['story']> }
  | { type: 'settings'; patch: Partial<ScriptsSettings> }
  | { type: 'entity.add'; entity: Pick<Entity, 'kind' | 'name'> & Partial<Pick<Entity, 'id' | 'card' | 'tags' | 'voice' | 'age'>> }
  | { type: 'entity.update'; id: string; patch: Partial<Pick<Entity, 'name' | 'card' | 'tags' | 'voice' | 'voiceItem' | 'age' | 'adultLoras' | 'engines' | 'pictures'>> }
  | { type: 'entity.remove'; id: string }
  | { type: 'appearance.add'; entity: string; appearance: Pick<Appearance, 'label'> & Partial<Pick<Appearance, 'id' | 'description' | 'tags' | 'scenes'>> }
  | { type: 'appearance.update'; entity: string; id: string; patch: Partial<Pick<Appearance, 'label' | 'description' | 'tags' | 'scenes'>> }
  | { type: 'appearance.remove'; entity: string; id: string }
  | { type: 'drawing.set'; entity: string; appearance: string; view: DrawingView; side: string | null; item: string | null }
  | { type: 'zone.add'; place: string; zone: Pick<Zone, 'name'> & Partial<Omit<Zone, 'name'>> }
  | { type: 'zone.update'; place: string; id: string; patch: Partial<Omit<Zone, 'id'>> }
  | { type: 'zone.remove'; place: string; id: string }
  | { type: 'scene.add'; scene: Pick<Scene, 'title'> & Partial<Omit<Scene, 'title' | 'createdAt' | 'updatedAt'>>; index?: number }
  | { type: 'scene.update'; id: string; patch: Partial<Omit<Scene, 'id' | 'createdAt' | 'updatedAt'>> }
  | { type: 'scene.move'; id: string; index: number }
  | { type: 'scene.remove'; id: string }
  | { type: 'shot.add'; shot: Pick<Shot, 'scene'> & Partial<Omit<Shot, 'scene' | 'rev' | 'createdAt' | 'updatedAt'>>; index?: number }
  | { type: 'shot.update'; id: string; patch: Partial<Omit<Shot, 'id' | 'rev' | 'createdAt' | 'updatedAt'>> }
  | { type: 'shot.move'; id: string; scene: string; index: number }
  | { type: 'shot.remove'; id: string }
  | { type: 'shot.choose'; id: string; take: string | null }
  | { type: 'drive.start'; drive: Omit<Drive, 'startedAt' | 'halted'> }
  | { type: 'drive.halt'; reason: string }
  | { type: 'drive.clear' }
  /** A halted drive goes on from where it stands: the same goal and scope, its failures counted from now. */
  | { type: 'drive.resume' }
  /** The drive asked Bit for more shots once more (counted on the drive). */
  | { type: 'drive.more' }
  | { type: 'overrides'; overrides: AgentSessionOverrides | null }
  /** Replaces Bit's whole memory. */
  | { type: 'memory'; memory: ScriptMemory }

// ---- what the page reads -------------------------------------------------------------------------------------------

export type ScriptsSummary = { id: string; name: string; scenes: number; shots: number; poster: { item: string; rev: number } | null; updatedAt: number }

/** `getScriptsView`: the session, its pool and its running work; the client derives states and inputs from these (domain/). */
export type ScriptsView = {
  session: ScriptsSession
  items: ScriptsItem[]
  jobs: ImageJob[]
  /** the H3 presets takes can render at, with the steps a take runs (absent when the catalog does not say) */
  presets: { id: string; label: string; steps?: number }[]
  /** whether the open workspace allows adult content: characters' base references are then drawn bare (else in underwear) */
  adultContent?: boolean
}

/** Who asked for a change or a piece of work: the user (from an area of the page) or the agent (its turn). */
export type Actor = { by: 'user'; area: string | null } | { by: 'agent'; turn: string | null }
