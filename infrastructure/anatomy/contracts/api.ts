/**
 * The anatomy worker's HTTP contract (infrastructure/anatomy, 3d-implementation.md §7, §8). Dependency-free: the service's own
 * tests, Conductor's `anatomy` lane, the Blender service's character contract and the desktop app (type-only) import it. Private
 * behind the gateway at `<gateway>/anatomy`; no auth (like the media service). CPU only, one job at a time.
 *
 * Scratch files belong to one job id and live until deleted:
 *   PUT    /files/:job/:name     body = the file (streamed) → { name, size }
 *   GET    /files/:job/:name     the file (streamed)
 *   GET    /files/:job/:folder/:name   a file an op wrote in a sub-folder of the job's scratch (streamed; `live/<seq>.part`, LivePart)
 *   DELETE /files/:job           every scratch file of the job → { deleted: number }
 * Jobs:
 *   POST   /jobs                 AnatomyJobRequest → AnatomyJobStatus (idempotent by id)
 *   GET    /jobs/:id             AnatomyJobStatus
 *   GET    /jobs/:id/events      SSE `status` events (AnatomyJobStatus JSON) on every change until it ends
 *   POST   /jobs/:id/cancel      AnatomyJobStatus
 *   GET    /health               AnatomyHealth
 *
 * A job runs one op (`anatomy/ops/<op>.py`) over the job's scratch files and writes its outputs beside them; the result names them.
 */

export type Vec3 = [number, number, number]

/** A scratch file of the job, by name (no folders, no `..`). */
export type AnatomyFileName = string

/**
 * The canonical character frame, shared by every renderer (§8): +Y up, +Z from the subject toward the front camera, +X to the
 * image's right in the front view; origin between the heels; metres. A camera looks down its own -Z (OpenGL), image origin at the
 * top-left corner, v down, pixel (i, j) covering [i, i+1) × [j, j+1). The sensor spans the image's larger side (Blender's AUTO fit):
 * focal length in pixels = lensMm / sensorMm × max(width, height).
 */
export type CharacterPass = 'beauty' | 'clay' | 'normal' | 'depth' | 'mask' | 'position' | 'triangle'

export type CharacterShot = {
  id: string
  width: number
  height: number
  eye: Vec3
  target: Vec3
  up: Vec3
  lensMm: number
  sensorMm: number
  nearM: number
  farM: number
  pass: CharacterPass
}

/** The camera a pass was made with: 4×4 matrices row-major, world → camera (`view`), camera → clip (`projection`, OpenGL). */
export type CharacterCamera = {
  view: number[]
  projection: number[]
  viewProjection: number[]
  eye: Vec3
  target: Vec3
  nearM: number
  farM: number
  width: number
  height: number
  focalPx: number
}

export type CharacterShotResult = {
  id: string
  pass: CharacterPass
  /** The pass's image (PNG): clay and beauty shaded, normal as (n + 1) / 2 in camera space, mask white on black. */
  png: AnatomyFileName
  camera: CharacterCamera
  /** Planar depth (along the camera's -Z) in millimetres, 16-bit PNG; background 65535. */
  depth?: { file: AnatomyFileName; encoding: 'png16-mm'; background: 65535 }
  /** The triangle hit per pixel, raw little-endian u32 row-major (width × height); background 4294967295. */
  triangle?: { file: AnatomyFileName; encoding: 'u32-le'; background: 4294967295 }
  /** World position per pixel, raw little-endian f32 xyz row-major; background NaN. */
  position?: { file: AnatomyFileName; encoding: 'f32x3-le' }
  stats: { vertices: number; triangles: number }
}

/** A character render request: the mesh (a GLB scratch file in the canonical frame, metres) and the shots. */
export type CharacterRenderSpec = {
  meshGlb: AnatomyFileName
  shots: CharacterShot[]
  world: { frame: 'canonical'; heightM: number }
  samples: number
}

export type CharacterRenderResult = { shots: CharacterShotResult[] }

/** One op over the job's scratch files. `params` is the op's own JSON (each op's types live beside its stage in the app). */
export type AnatomyJobRequest = {
  id: string
  op: string
  params: Record<string, unknown>
  /** The scratch files the op reads (uploaded before the job is posted). */
  inputs: AnatomyFileName[]
}

export type AnatomyJobState = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled'

export type AnatomyOutput = { name: AnatomyFileName; mime: string; size: number }

export type AnatomyJobStatus = {
  id: string
  op: string
  state: AnatomyJobState
  progress: { stage: string; value: number; max: number }
  /** What the op works out now (`job.watch`), its latest state only: an op that shows nothing has none. */
  watch?: Record<string, unknown>
  /** The op's JSON answer, once it succeeded. */
  result?: Record<string, unknown>
  /** The files the op wrote, once it succeeded. */
  outputs?: AnatomyOutput[]
  error?: { message: string } | null
  startedAt?: number
  endedAt?: number
}

/**
 * A body build's live feed (anatomy/live.py): every mesh part the op makes, as it makes it, written to `live/<seq:05d>.part`
 * (GET /files/:job/live/:name) and announced in the job's `watch` (`AnatomyLiveWatch`, published at once for each part, a step or
 * log line alone at most every 0.2 s).
 *
 * A part file, all little-endian: uint32 header length H; H bytes of UTF-8 JSON `LivePartHeader`, padded with spaces so 4 + H
 * is a multiple of 4; `vertices` × 3 float32 positions (layers.glb's frame: metres, +Y up); `faces` × 3 uint32 vertex indices.
 * Chunks of an extraction still running are named `<layer>:chunk:<k>`; parts are decimated to the op's face cap.
 */
export type LiveLayer = 'bone' | 'ligament' | 'muscle' | 'fascia' | 'volume' | 'fat' | 'skin' | 'canonical' | 'shell' | 'detail' | 'loops' | 'topology' | 'face' | 'flesh'

export type LivePartHeader = {
  /** The part's place in the run, from 0; its file is `live/<seq:05d>.part`. */
  seq: number
  layer: LiveLayer
  name: string
  vertices: number
  faces: number
  /** A name prefix: the viewer drops every earlier part whose name starts with it (chunks replaced by their finished layer). */
  replaces: string | null
}

/** One step of the build: `startedAt` stays while the step's name does (epoch ms). */
export type LiveStep = { name: string; label: string; done: number; total: number; startedAt: number }

/** A body build's `watch` state: how many parts are written (seq 0 … parts − 1) for which run, the step running and the last 400 log lines. */
export type AnatomyLiveWatch = {
  live: { parts: number; run: string }
  step: LiveStep | null
  log: Array<{ at: number; text: string }>
}

export type AnatomyHealth = { ok: true; ops: string[]; versions: Record<string, string> }

/** The ray-cast detection passes (op `raycast`): every shot's pass through Embree (Open3D `RaycastingScene`). */
export type RaycastParams = CharacterRenderSpec
export type RaycastResult = CharacterRenderResult

/**
 * The human body plan's ops (anatomy/ops/plan_*.py). Every op takes the plan id and the dials (the plan's dial ids → values, with the
 * human's `sex` as F/M and its `nsfw`); the app sends `params` as these types and reads `result` as the result types.
 */
export type PlanDialValues = Record<string, string | number | boolean>
export type PlanQuality = 'preview' | 'full' | 'max'

/**
 * `plan_build`: grows the body in layers, one stage per job. The worker keeps what it grew (a cache keyed by the dial groups each
 * step reads), so a later stage resumes it. `skeleton`: bones and ligaments; `muscles`: + muscles; `skin`: + organs/volumes, the fat
 * envelope, skin and the skinned body on the species mesh (`body: true`). Every stage writes layers.glb, measurements.json,
 * preview.png and report.json; skeleton and skin also skeleton.json and fit.json; skin also body.glb, canonical.npz, regions.npz,
 * keypoints.json, muscles.json and skin.glb (the high skin the texture stage bakes).
 * The build's live parts stream as in `LivePartHeader`.
 */
export type PlanBuildStage = 'skeleton' | 'muscles' | 'skin'
export type PlanBuildParams = {
  plan: string
  dials: PlanDialValues
  stage: PlanBuildStage
  seed: number
  pose: string
  quality: PlanQuality
  body?: boolean
  /** What layers.glb holds at the skin stage besides the conformed skin (default bones only): the rig reads the eyes, teeth and tongue from volumes. */
  layers?: ('bones' | 'muscles' | 'volumes' | 'fat' | 'skin')[]
}
export type PlanBuildResult = {
  stage: PlanBuildStage
  statureMm?: number
  bones?: number
  ligaments?: number
  muscles?: number
  muscleKg?: number
  massKg?: number
  volumeL?: number
  vertices?: number
  faces?: number
  seconds: number
}

/** `plan_texture`: inputs body.glb, canonical.npz, regions.npz; outputs `<map>_<tile>.png` per UDIM tile, preview.png, report.json. */
export type PlanTextureParams = { plan: string; dials: PlanDialValues; size: number; seed: number }
export type PlanTextureResult = { tiles: number[]; size: number; seconds: number }

/**
 * `plan_motion`: procedural clips of a body (docs/design.md §8: coupled oscillators per joint DOF within the body's derived ranges,
 * the pelvis placed so the zero-moment point stays inside the support polygon of the planted feet). Inputs: skeleton.json;
 * `measurements.json` with the flexibility card when given (the ranges; else derived once). Per clip `clip.<motion>.json`
 * (`aistudio.body-clip/1`: fps; `tracks`, each DOF's degrees per frame; per frame each deform joint's local rotation (degrees, XYZ),
 * the root's translation (mm, anatomy frame) and yaw, the support with the planted ankles' pins, the centre of mass, the zero-moment
 * point and its margin) and report.json.
 */
export type PlanMotionClip = {
  motion: 'walk' | 'run' | 'idle' | 'turn'
  /** Cycles a second (walk, run, turn: one cycle is two steps; idle: the weight shift); 0.2–3. */
  frequency: number
  /** Walk, run, turn: the step as a share of leg length, 0.1–2; idle: the sway in degrees, 0–10. */
  amplitude: number
  seconds: number
  fps: number
  /** Fatigue 0–1 (the gains of `gait.fatigue_gains`), or the gains themselves (`fatigueProfile`, as plan_kinetics returns them); not both. */
  fatigue?: number
  fatigueProfile?: FatigueProfile
  /** An impulse at a frame (N·s, 0–500; direction in degrees, 0 forward, 90 to the left): the capture point decides whether the swing foot steps. */
  push?: { frame: number; impulse: number; direction?: number }
}
/** The gains of a tired body: lumbar flexion added (degrees), shares or multiples of the rested values otherwise. */
export type FatigueProfile = {
  lumbarFlexionDeg: number
  hipAdductionScale: number
  swingKneeScale: number
  strideTimeScale: number
  toeClearanceScale: number
}
/** What a push did: the capture point (world mm x, z), its margin in the support polygon (negative outside), the step it called for. */
export type PlanMotionPush = {
  frame: number
  impulseNs: number
  directionDeg: number
  captureMm: [number, number]
  marginMm?: number
  stepRequired: boolean
  recovered: boolean
  reason?: string
  targetMm?: [number, number]
  reachClamped?: boolean
  stepScale?: number
  slow?: number
  landingFrame?: number
  landingErrorMm?: number
  recoveryS?: number
}
/** A clip that cross-fades from the clip of motion `from` to the one of `to` over `seconds` in phase space; written as `clip.<from>_to_<to>.json`. */
export type PlanMotionBlend = { from: PlanMotionClip['motion']; to: PlanMotionClip['motion']; seconds: number }
/** One job, a clip per motion (each motion once, 1–8 clips) and up to 8 blends between them; `massKg` (20–250) sets the mass a push acts on. */
export type PlanMotionParams = { plan: string; dials: PlanDialValues; seed: number; clips: PlanMotionClip[]; blends?: PlanMotionBlend[]; massKg?: number }
export type PlanMotionResult = {
  clips: {
    motion: PlanMotionClip['motion']
    frames: number
    fps: number
    balanced: boolean
    minMarginMm: number
    limited: string[]
    seconds: number
    strideTimeS?: number
    toeClearanceMm?: number
    push?: PlanMotionPush
  }[]
  blends: { from: PlanMotionClip['motion']; to: PlanMotionClip['motion']; frames: number; fps: number; balanced: boolean; minMarginMm: number; limited: string[]; seconds: number }[]
}

/**
 * `plan_kinetics`: what a clip asks of a body (docs/design.md §10): inverse dynamics over de Leva segment parameters, ground reaction
 * and pressure points, passive torques, muscle activations by static optimisation, fatigue. Inputs: `clip.json` (a `aistudio.body-clip/1`),
 * `skeleton.json`; optional `muscles.json` (activations per strand; none without) and `measurements.json` (limits for the passive torques).
 * Output `kinetics.json` (`aistudio.body-kinetics/1`: per frame torques, passive, powers (N·m, W; sagittal DOF, flexion positive), grf per
 * foot and total (N), cop (mm), contacts, activations per `muscles` id, fatigue per joint).
 */
export type PlanKineticsParams = { sex: 'male' | 'female'; massKg: number }
export type PlanKineticsResult = {
  frames: number
  fps: number
  joints: string[]
  muscles: number
  peakTorqueNm: Record<string, number>
  grfBodyWeight: { peak: number; mean: number }
  peakActivation: number | null
  /** The fatigued share of each joint's maximum at the clip's end. */
  fatigueEnd: Record<string, number>
  fatigueProfile: FatigueProfile
}

/** `plan_bake`: inputs body.glb, regions.npz; outputs bake.npz, baked.glb, softness.bin, report.json, preview.png. */
export type PlanBakeParams = { plan: string; dials: PlanDialValues; states: string[]; fps: number; seconds: number; quality: 'preview' | 'full' }
export type PlanBakeResult = { states: { id: string; frames: number; seconds: number }[] }

/**
 * A camera of a look's own (Blender `look_body`): azimuth 0 faces the person's front, 90 their left side; distance and target in mm.
 * `orthoScaleMm` makes it orthographic: the image's larger side spans that many millimetres (the mold rig's cameras).
 */
export type PlanLookCamera = { id: string; azimuthDeg: number; elevationDeg: number; distanceMm?: number; target?: Vec3; fovDeg?: number; orthoScaleMm?: number }

/**
 * A camera of the mold rig (docs/design.md §7.1): orthographic and level. A world point p (mm, the character frame: +Y up, +Z the
 * subject's front, +X the subject's left) lands at pixel u = width/2 + (p − center)·right / mmPerPx, v = height/2 − (p − center)·up /
 * mmPerPx (u right, v down from the top-left corner). `forward` is the direction the camera looks (−(sin a, 0, cos a) at azimuth a).
 */
export type MoldCamera = { id: string; azimuthDeg: number; center: Vec3; right: Vec3; up: Vec3; forward: Vec3; mmPerPx: number; width: number; height: number }
/** A picture's whole-body keypoints in pixels with their scores (COCO-WholeBody order, 133 points: the vision service's DWPose); null when nobody was found. */
export type MoldKeypoints = [number, number, number][] | null
/**
 * One view of a round as the solve reads it: the drawing's silhouette (an 8-bit PNG input, 255 the body), the drawing itself (a PNG
 * input, the overlay's background), the drawing's keypoints and those of our clay render from the same camera (the detector's bias
 * on our body). Pixel coordinates are continuous, (0, 0) the top-left corner of the image; pixel (i, j) has its centre at (i + ½, j + ½).
 */
export type MoldViewInput = { id: string; mask: string; picture: string; drawn: MoldKeypoints; ours: MoldKeypoints }

/**
 * `plan_mold` (docs/design.md §7.1–7.2). Phase `body`: grows the body of the dials as they stand (the skin stage at `quality`, live,
 * cached like `plan_build`'s) and answers the mold rig's cameras for it (fixed by the stature, so every round shares them); outputs
 * skin.glb (the skin alone, the character frame), layers.glb and preview.png. Phase `solve`: reads every view's silhouette and keypoints
 * against our body from the same cameras (rasterized by the op itself), solves the DNA (proportions from the triangulated keypoints,
 * the form, breast, bulk and head dials from the silhouette supports; once those settle, the depot multipliers by the inverse fit to
 * every support) and answers each view's measures and every dial it moved; a dial named in `pinned` stays as it is (`kept`). Outputs
 * mold.json (this result and every term) and overlay.<view>.png (our contour and the drawing's over the silhouette).
 */
export type PlanMoldBodyParams = { phase: 'body'; plan: string; dials: PlanDialValues; seed: number; pose: string; quality: PlanQuality }
export type PlanMoldSolveParams = {
  phase: 'solve'; plan: string; dials: PlanDialValues; seed: number; pose: string; quality: PlanQuality
  round: number; cameras: MoldCamera[]; views: MoldViewInput[]; pinned: string[]; shell?: AnatomyFileName
}
export type PlanMoldParams = PlanMoldBodyParams | PlanMoldSolveParams
export type PlanMoldBodyResult = { phase: 'body'; cameras: MoldCamera[]; statureMm: number; seconds: number }
export type PlanMoldViewResult = { id: string; iou: number; contourPx: number; keypointsPct: number | null; pass: boolean }
export type PlanMoldChange = { dial: string; from: string | number | boolean | null; to: string | number | boolean; evidence: string; kept: boolean }
export type PlanMoldSolveResult = {
  phase: 'solve'; round: number; views: PlanMoldViewResult[]; changes: PlanMoldChange[]
  /** Every dial as the solve leaves it (the DNA): the dials sent with the changes applied. */
  dials: PlanDialValues
  /** Which part of the solve ran: `coarse` (proportions, form, breasts, bulk, head) or `fine` (the depot multipliers by the inverse fit). */
  part: 'coarse' | 'fine'
  pass: boolean
  seconds: number
}
export type PlanMoldResult = PlanMoldBodyResult | PlanMoldSolveResult

// ---- the template-free engine (3d-plan.md) --------------------------------------------------------------------------------------

/**
 * The engine's ops. Every op streams its step, log and meshes (`AnatomyLiveWatch`; mesh layers `shell`, `detail`, `loops`, `topology`,
 * `face`, `flesh`) and writes each picture it makes as a scratch file the moment it is made, listed in `watch.pictures` (GET
 * /files/:job/:name), with the numbers measured so far in `watch.numbers`, so the app shows everything live. Ops marked GPU run on the
 * worker's CUDA device (anatomy/gpu/device.py) and are submitted with Conductor's `gpu: true`; the rest are CPU and never wait for a card.
 */
export type EngineLiveWatch = AnatomyLiveWatch & {
  pictures?: { name: AnatomyFileName; kind: string; camera: string | null; at: number }[]
  numbers?: { id: string; on: string | null; value: number }[]
}

/**
 * A camera in the character frame (metres, +Y up, +Z the subject's front, +X the subject's left): `toWorld` is camera to world, 4×4
 * row-major; the camera looks down its own −Z (OpenGL); `fovX` is the horizontal field of view in radians; image origin top-left, pixel
 * (i, j) centred at (i + ½, j + ½). The app's EngineCamera without its role.
 */
export type CameraSpec = { id: string; toWorld: number[]; fovX: number; width: number; height: number }

/** A picture of the person from a known camera, as the fitting ops read it: the drawing, its silhouette (8-bit, 255 the body) and optionally a normal map in camera space ((n + 1) / 2) and a weight. */
export type FitView = { camera: CameraSpec; picture: AnatomyFileName; mask: AnatomyFileName; normal?: AnatomyFileName; weight?: number }

/** `render_views` (GPU): a mesh (GLB, character frame, metres) seen from each camera; each pass is a PNG streamed as it lands. `control_depth` is normalised inverse depth, near white (a ControlNet's encoding). */
/** `color`: the mesh painted from `paint`'s pictures (each pixel from the picture that sees its surface point most squarely). */
export type RenderPass = 'clay' | 'depth' | 'control_depth' | 'normal' | 'mask' | 'lines' | 'color'
/**
 * Named surface points each shot answers for (the orientation gates: the face, the breasts, the genitals, the buttocks): `points` in
 * the world (snapped to the nearest surface point), `lift` as a pixel of a camera (a listed one by id, or one of its own) taken onto the surface along its ray
 * (`near`, the default: the first surface; `far`: the last, the back of the body behind that pixel).
 */
export type SurfaceLift = { camera: string | CameraSpec; u: number; v: number; side?: 'near' | 'far' }
export type RenderViewsParams = {
  mesh: AnatomyFileName; cameras: CameraSpec[]; passes: RenderPass[]; points?: Record<string, [number, number, number]>; lift?: Record<string, SurfaceLift>
  /** The pictures the `color` pass paints from (uploaded PNGs, each with the camera it was seen from) and how many each pixel may choose among (1..16, default 4). */
  paint?: { images: { name: AnatomyFileName; camera: CameraSpec }[]; top?: number }
}
/** A named point as a camera sees it: its pixel, how squarely it faces the camera (cosine of its outward normal with the way to the camera) and whether it is seen (it faces the camera and nothing lies between). */
export type SeenPoint = { u: number; v: number; facing: number; visible: boolean }
export type RenderViewsResult = {
  shots: { camera: string; files: Partial<Record<RenderPass, AnatomyFileName>>; points?: Record<string, SeenPoint> }[]
  /** Every named point on the surface with its outward normal; null for a lifted pixel whose ray misses the mesh. */
  points?: Record<string, { at: [number, number, number]; normal: [number, number, number] } | null>
  seconds: number
}

/**
 * `orbit_cameras` (CPU): the camera of every frame of a 360° orbit around the person, as the hero camera (`camera`, at any size) turned
 * about the body's vertical axis: each frame matted from its plain backdrop and matched against the shell's silhouette every `step`
 * degrees (default 2), the whole turn solved at once (each frame within `window` degrees, default 40, of an even orbit's angle, the first
 * at the hero's, each step costing `smooth`, default 0.08, times its squared difference from the even step), both ways round; the better way is the
 * orbit's (`direction` 1: the camera goes toward the person's left first; `margin`: how much better, in mean IoU). `azimuthDeg` in the
 * engine's convention (90 sees the person's left), monotonic along the orbit. `sheet` is the contact sheet with both outlines.
 */
export type OrbitCamerasParams = { mesh: AnatomyFileName; camera: CameraSpec; frames: AnatomyFileName[]; step?: number; window?: number; smooth?: number }
export type OrbitFrame = { index: number; name: AnatomyFileName; azimuthDeg: number; iou: number }
export type OrbitCamerasResult = { frames: OrbitFrame[]; direction: 1 | -1; meanIou: number; margin: number; sheet: AnatomyFileName; /** The vertical axis the camera turned about (x, 0, z). */ pivot: [number, number, number]; seconds: number }

/** The measures a made body is fitted and checked by (`body_proxy`): BMI, waist over height, waist over hip, chest over waist, shoulder width over hip width. */
export type BodyMeasure = 'bmi' | 'waistToHeight' | 'waistToHip' | 'chestToWaist' | 'shoulderToHip'
/**
 * `body_proxy` (CPU): the person as a smooth parametric body (NAVER's Anny on MakeHuman's CC0 assets) in the engine's A-pose and
 * character frame: metres, +Y up from the soles at y = 0, +Z the front, +X the subject's left, centred over the origin; arms straight
 * `armDeg` out from the sides with the palms facing forward (thumbs outward) and the fingers fanned, legs straight with the ankle
 * centres `ankleGapM` apart, toes forward. Its height phenotype is fitted until the body stands `statureM` tall (within 2 mm); with
 * `fit`, the `free` phenotype values (in that order) are moved until every measure lands in its band, and `inBand` says whether they
 * all did. Phenotype names are the engine's: gender, age, muscle, weight, height, proportions, cupsize, firmness (each in [0, 1]); a
 * name left out keeps Anny's middle value. Writes proxy.glb (one closed outward-wound surface), landmarks.json (`aistudio.landmarks/1`:
 * the COCO-WholeBody names the engine uses, plus nipple_L, nipple_R, navel, pubic_symphysis, anus, buttock_L, buttock_R and the sex's
 * genital points: clitoris, introitus for a female; penis_base, glans_tip, scrotum for a male) and body.json (this result).
 */
export type BodyProxyParams = {
  sex: 'female' | 'male'
  phenotype: Record<string, number>
  statureM: number
  armDeg: number
  ankleGapM: number
  fit?: { bands: Partial<Record<BodyMeasure, [number, number]>>; free: string[] } | null
}
export type BodyProxyMeasures = {
  statureM: number
  massKg: number
  bmi: number
  /** Circumferences (metres) at the chest (over the nipples), the natural waist (narrowest between ribs and hips) and the hips (widest over the buttocks). */
  chestM: number
  waistM: number
  hipM: number
  /** Widths (metres) across the shoulders (acromion to acromion) and the hips (widest, front view). */
  shoulderWidthM: number
  hipWidthM: number
  waistToHeight: number
  waistToHip: number
  chestToWaist: number
  shoulderToHip: number
}
export type BodyProxyResult = {
  phenotype: Record<string, number>
  measured: BodyProxyMeasures
  inBand: boolean
  /** Bodies made while fitting (1 when nothing was fitted). */
  iterations: number
  vertices: number
  faces: number
  seconds: number
}

/**
 * `shell_prepare`: a reconstruction (Pixal3D, Hi3D or TRELLIS.2: any scale, any frame) brought into the character frame by Procrustes
 * on the triangulated keypoints and scaled to the stature, repaired (small pieces dropped, holes closed), measured (genus, pieces,
 * watertight) and decimated to a proxy; the keypoints projected onto it become its landmarks. Outputs shell.glb, shell.proxy.glb, landmarks.json.
 */
export type ShellPrepareParams = {
  mesh: AnatomyFileName
  source: 'trellis2' | 'pixal3d' | 'hi3d'
  statureMm: number
  /** Body keypoints triangulated from the views (COCO-WholeBody names), metres in the character frame. */
  keypoints: { id: string; point: Vec3 }[]
  proxyFaces: number
  /** Keep the engine's surface exactly as it made it (every piece and face, only moved and scaled) instead of repairing it to one closed surface. */
  keepSurface?: boolean
}
export type ShellPrepareResult = {
  statureMm: number; genus: number; pieces: number; watertight: boolean; faces: number; vertices: number
  /** Where the body reaches farthest to each side, metres in the character frame: its hands when the arms are out (+X is the subject's left). */
  hands: { left: Vec3; right: Vec3 }
  seconds: number
}

/**
 * `surface_fit` (GPU): the shell refined against every view by differentiable rendering (nvdiffrast): a per-vertex displacement (Large
 * Steps), the delit albedo, each view's spherical-harmonic light and a small camera nudge per view, under robust photometric, silhouette
 * and normal losses weighted by each view's confidence. The mesh streams every `liveEvery` steps, each view's render beside its drawing
 * as a picture. Outputs detail.glb, albedo.png (the fit's own atlas), lights.json.
 */
export type SurfaceFitParams = { mesh: AnatomyFileName; views: FitView[]; iterations: number; liveEvery: number; albedoSize: number }
export type SurfaceFitResult = {
  iterations: number
  views: { camera: string; photometric: number; normalDeg: number | null; iou: number }[]
  faces: number
  seconds: number
}

/**
 * `anatomy_fit`: the body plan's anatomy fitted inside a shell. Part `skeleton`: the length and breadth dials from the landmarks (the
 * style's proportion prior: `population` clamps to ANSUR II, `free` follows the landmarks), the skeleton grown and every bone kept inside
 * the skin with cover (the barrier). Part `tissue`: the muscles grown on that skeleton and their bulk fitted so the fascia sits at the
 * skin less the fat prior; the fat is the gap. Outputs layers.glb, skeleton.json, muscles.json, landmarks.json, measurements.json.
 */
export type AnatomyFitParams = {
  plan: string
  dials: PlanDialValues
  seed: number
  quality: PlanQuality
  part: 'skeleton' | 'tissue'
  shell: AnatomyFileName
  landmarks: AnatomyFileName
  proportions: 'population' | 'free'
}
export type AnatomyFitResult = {
  part: 'skeleton' | 'tissue'
  /** Every dial as the fit leaves it. */
  dials: PlanDialValues
  statureMm: number
  bones?: number
  muscles?: number
  muscleKg?: number
  fatKg?: number
  /** The thinnest cover over a bone (mm) and the worst left-right joint mismatch (mm). */
  coverMm: number
  jointSymmetryMm?: number
  residualMm: number
  seconds: number
}

/**
 * `topology`: the animation mesh of a detailed surface with designed loops (eye, mouth, nostril, ear, nipple and areola, navel, genital
 * opening and anus rings; joint bands; digits) placed from the anatomy's landmarks, density raised at the face, hands, feet and genitals,
 * quad remeshed by the `remesh` op's ladder with the loops as its feature lines, unwrapped along anatomical seams into UDIM tiles, with
 * LODs. The loops and each remesh rung stream. Outputs body.glb (UVs), loops.json, uv.png, lod<n>.glb.
 */
export type TopologyParams = { mesh: AnatomyFileName; landmarks: AnatomyFileName; skeleton: AnatomyFileName; targetFaces: number; lods: number[] }
export type TopologyResult = {
  vertices: number
  faces: number
  quadShare: number
  loops: { id: string; region: string; closed: boolean; lengthMm: number }[]
  tiles: number[]
  lods: number[]
  seconds: number
}

/**
 * `texture_bake` (GPU): the skin maps of the topology mesh per UDIM tile at `size`: albedo from the fit's delit colour and the views
 * (visibility-weighted, robust), normal and displacement from the detailed surface, micro detail from the close-ups' normal maps (one view
 * per texel, by confidence) or procedural pores where none sees it, roughness and subsurface by region. Each tile streams as it bakes.
 * Outputs `<map>_<tile>.png`, preview.png.
 */
export type TextureBakeParams = {
  body: AnatomyFileName
  detail: AnatomyFileName
  albedo: AnatomyFileName
  lights: AnatomyFileName
  views: FitView[]
  size: 2048 | 4096 | 8192
  micro: boolean
}
export type TextureBakeResult = { tiles: number[]; coverage: number; seconds: number }

/**
 * `face_rig` (GPU): expression shapes made by the face's own muscles: the facial soft tissue between the skull and the skin as a tet mesh,
 * each muscle an actuation, solved quasi-statically with the jaw's rotation and lip and eyelid contact; an action-unit table turns ARKit
 * and FACS shapes into activations. Teeth, gums, tongue and eyes are made from the skull and the plan. Each shape streams as it solves.
 * Outputs face.npz (name → per-vertex deltas on body.glb), mouth.glb, eyes.glb, preview.png.
 */
export type FaceRigParams = { body: AnatomyFileName; skeleton: AnatomyFileName; layers: AnatomyFileName; shapes: ('arkit' | 'facs')[] }
export type FaceRigResult = { shapes: string[]; eyelidGapMm: number; lipGapMm: number; penetrationMm: number; seconds: number }

/**
 * `flesh_correctives` (GPU): the skin simulated over sampled range-of-motion poses (sliding over muscle and bone, volume kept), the
 * deltas against plain skinning fitted as sparse per-joint corrective shapes, the states baked, and the ML Deformer training data
 * written. Each simulated pose streams. Outputs baked.glb (correctives as morph targets named `<joint>.<dof>@<degrees>`),
 * correctives.npz, ml_deformer.npz.
 */
export type FleshCorrectivesParams = {
  body: AnatomyFileName
  skeleton: AnatomyFileName
  muscles: AnatomyFileName
  layers: AnatomyFileName
  poses: number
  engine: 'xpbd' | 'uipc'
  mlDeformer: boolean
  states: string[]
  seed: number
}
export type FleshCorrectivesResult = { poses: number; correctives: number; errorMm: number; states: string[]; seconds: number }

/**
 * `genital_fit`: the openings found on the shell, the erectile bodies and pelvic floor fitted beneath the surface, and each state
 * (arousal, erection) simulated as a shape on body.glb, gated by measured priors. Each part and state streams. Outputs genitals.npz, layers.glb.
 */
export type GenitalFitParams = { body: AnatomyFileName; shell: AnatomyFileName; layers: AnatomyFileName; skeleton: AnatomyFileName; sex: 'F' | 'M'; states: string[] }
export type GenitalFitResult = { openings: string[]; states: string[]; seconds: number }

/** `weights`: bounded biharmonic skin weights on the topology mesh for the deform skeleton and its twist and volume helpers, capped per vertex; a weight one finger's bone gives another finger is a leak. Outputs body.glb (skinned), weights.json. */
export type WeightsParams = { body: AnatomyFileName; skeleton: AnatomyFileName; maxInfluences: { body: number; face: number } }
export type WeightsResult = { bones: number; leaks: { bone: string; share: number }[]; seconds: number }


/**
 * `human_build`: the 3D Humans peak engine's stage graph (`anatomy/human/`), run up to a stage. The worker keeps one body per
 * `humanId` between jobs; a stage runs only when a dial it reads, the seed or a dep's output changed (outputs hashed at 10 micrometres),
 * and a failed gate stops the build after its stage. Streams the stage running, the log and every mesh a stage shows (the live feed).
 * Outputs report.json (the result).
 */
export type HumanBuildParams = { humanId: string; dials: Record<string, number | string | boolean>; seed: number; upTo?: string }
/** A blocking check: a failure carries the structured error (cause, region, fix, example). */
/** A JSON value a check reports. */
export type HumanJson = number | string | boolean | null | HumanJson[] | { [key: string]: HumanJson }

export type HumanGate = {
  id: string
  label: string
  value: HumanJson
  bound: HumanJson
  passed: boolean
  region: string | null
  cause: string
  fix: string
  example: HumanJson
}
/** A reported number that blocks nothing. */
export type HumanDiagnostic = { id: string; label: string; value: HumanJson; band: HumanJson; region: string | null }
export type HumanStageRecord = {
  stage: string
  label: string
  state: 'done' | 'blocked'
  seconds: number
  cached: boolean
  key: string
  hash: string
  numbers: Record<string, number>
  gates: HumanGate[]
  diagnostics: HumanDiagnostic[]
}
export type HumanBuildResult = {
  revision: number
  humanId: string
  stages: HumanStageRecord[]
  blocked: (HumanGate & { stage: string })[]
  numbers: Record<string, number>
}

/** `human_maps`: the last build's joined skin and appearance maps, as the files Blender's `render_human` reads. */
export type HumanMapsParams = { humanId: string }
export type HumanMapsResult = { files: AnatomyFileName[]; tiles: number; faces: number; eye: [number, number, number] | null }

/** `human_look`: a labelled sheet of one layer of the last build, always from the same camera and exposure for the same params. Outputs look.png. */
export type HumanLookParams = {
  humanId: string
  layer: string
  rig?: string
  azimuths?: number[]
  center: [number, number, number]
  spanMm: number
  size?: number
}
export type HumanLookResult = {
  file: AnatomyFileName
  cameraFacts: { distanceM: number; fovDeg: number; spanMm: number; center: number[]; azimuths: number[]; rig: string; size: number }
  seconds: number
}

/** `human_measure`: every stage's numbers, gates and diagnostics of the last build of `humanId`. */
export type HumanMeasureParams = { humanId: string }
export type HumanMeasureResult = {
  revision: number
  humanId: string
  stages: Pick<HumanStageRecord, 'stage' | 'label' | 'numbers' | 'gates' | 'diagnostics'>[]
  blocked: (HumanGate & { stage: string })[]
  numbers: Record<string, number>
}
