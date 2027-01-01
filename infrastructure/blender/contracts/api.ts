/**
 * The Blender set-render contract shared by the app and Conductor. The app stages a shot in metres, Conductor sends the same
 * spec on the `blender` lane, and the service returns named files: a depth plate of the set, a clay pass for inspection, an
 * outline pass and the camera facts. No model here: geometry in, pixels and metres out.
 */

import type { CharacterRenderResult, CharacterRenderSpec, PlanLookCamera } from '../../anatomy/contracts/api.ts'

export type BlenderVec3 = [number, number, number]

/** One axis-aligned solid or prop of the set, in the app's world (y up, z into the shot). */
export type BlenderSetBox = { id: string; center: BlenderVec3; size: BlenderVec3; kind: 'solid' | 'prop' }

export type BlenderSetSpec = {
  /** The picture the plate is made at. */
  width: number
  height: number
  /** The metre range the depth plate maps from near (white) to far (black). */
  nearM: number
  farM: number
  camera: { position: BlenderVec3; target: BlenderVec3; lensMm: number; sensorMm: number }
  /** The floor extends this far, so a ray outside the bay still meets a surface. */
  floor: { widthM: number; depthM: number }
  boxes: BlenderSetBox[]
  render: { depth: boolean; clay: boolean; lineart: boolean; samples: number }
}

export type BlenderSetFile = { name: string; mime: string; size: number }
export type BlenderSetResult = { files: BlenderSetFile[]; nearM: number; farM: number; width: number; height: number }

// ---- a whole shot (`render_shot`): the set, the people and the camera over every frame ------------------------------------------

/** A set piece the previz builds from a few numbers (the app's `PieceKind`); `size` is w (across its front), h, d; `yawDeg` turns it about y. */
export type BlenderShotPiece = {
  id: string
  kind: 'box' | 'cylinder' | 'humanoid' | 'platform' | 'stairs' | 'ladder' | 'rail' | 'wall' | 'door' | 'lockers' | 'bench' | 'console' | 'cable' | 'vehicle' | 'seat'
  /** The centre of its footprint at its base: y is the height of the floor it stands on. */
  center: BlenderVec3
  size: BlenderVec3
  yawDeg: number
  solid: boolean
}

/**
 * One person as a mannequin: COCO-18 joints (nose, neck, R shoulder, R elbow, R wrist, L shoulder, L elbow, L wrist, R hip, R knee,
 * R ankle, L hip, L knee, L ankle, R eye, L eye, R ear, L ear) in the app's world, per frame. `joints[i]` is the frame `i * stride`
 * (54 numbers: x, y, z per joint); frames between rows are interpolated. Blender builds limbs as capsules between the joints.
 */
export type BlenderMannequin = { id: string; heightM: number; stride: number; joints: number[][] }

export type BlenderShotSpec = {
  width: number
  height: number
  fps: number
  /** How many frames to render (the take's own count on H3's grid). */
  frames: number
  nearM: number
  farM: number
  /** The camera's keys (linear between them): position, target and lens per key frame. */
  camera: { sensorMm: number; keys: { frame: number; position: BlenderVec3; target: BlenderVec3; lensMm: number }[] }
  floor: { widthM: number; depthM: number }
  pieces: BlenderShotPiece[]
  people: BlenderMannequin[]
  render: {
    /** The depth video of every frame (near white, far black), the control a take follows. */
    depthVideo: boolean
    /** A clay video of every frame, for the page. */
    clayVideo: boolean
    /** Stills of the first and last frames: depth and clay always, the outline pass when `lineartStills`. */
    stills: ('first' | 'last')[]
    lineartStills: boolean
    samples: number
    /** H.264 CRF of the videos. */
    crf: number
    /** Videos render at width × videoScale by height × videoScale (1 is full size). */
    videoScale: number
  }
}

/** The files `render_shot` returns: `depth.mp4`, `clay.mp4`, `first-depth.png`, `first-clay.png`, `first-lineart.png`, `last-…`, `camera.json`. */
export type BlenderShotResult = { files: BlenderSetFile[]; nearM: number; farM: number; width: number; height: number; frames: number }

// ---- a character (`render_character`): an uploaded GLB from CharacterShots (3d-implementation.md §8) -------------------------------

/**
 * Inputs reach the service before the job: `PUT /files/<uploads>/<name>` (raw bytes, at most 512 MB) into the job's upload folder,
 * `DELETE /files/<uploads>` once the job has ended. `spec.meshGlb` names the GLB in that folder. The camera types are the anatomy
 * contract's: one camera, two renderers.
 */
export type BlenderCharacterArguments = { spec: CharacterRenderSpec; uploads: string }

/** Every shot's pass as `<shot id>.png` (depth: 16-bit millimetres, planar, background 65535), listed in `files`. */
export type BlenderCharacterResult = CharacterRenderResult & { files: BlenderSetFile[] }

/**
 * A Conductor job on the blender lane: the service URL as the stack reaches it, the tool and the spec to render (`render_set` when no
 * tool is named), or any other tool with its own arguments (`render_character`): Conductor adds the tool's JSON answer as `result.json`.
 */
export type BlenderJobPayload =
  | { kind: 'blender'; blenderUrl: string; tool?: 'render_set'; spec: BlenderSetSpec }
  | { kind: 'blender'; blenderUrl: string; tool: 'render_shot'; spec: BlenderShotSpec }
  | { kind: 'blender'; blenderUrl: string; tool: string; arguments: Record<string, unknown> }

// ---- bodies (3D Humans): an anatomy build in Blender (infrastructure/anatomy/docs/design.md §11) -------------------------------------
//
// Every body tool takes `{ spec, uploads }` (`BodyToolArguments`): its inputs are files in the job's upload folder `uploads`, named by
// the spec (as `render_character`). It resets to an empty factory scene,
// writes its files under the job and answers with its result (Conductor returns it as result.json). Shared helpers:
// `pipeline/body_common.py`. Lengths in the anatomy worker's files are millimetres (JSON) or metres (GLB, Y-up); Blender works in metres,
// Z-up, as its glTF importer gives them.

export type BodyToolArguments<S> = { spec: S; uploads: string }

/** The named views of a body (the anatomy look's names); a close-up is framed on the skeleton (`skeleton.json`) when it is uploaded. */
export const BODY_VIEWS = [
  'front', 'back', 'left', 'right', 'front_left', 'front_right', 'back_left', 'back_right',
  'face', 'face_left', 'face_right', 'torso', 'breasts', 'hips', 'buttocks', 'pelvis', 'hands', 'feet',
] as const
export type BodyView = typeof BODY_VIEWS[number]
export type BodyCamera = PlanLookCamera

/** The tissues of `layers.glb` (`extras.layer` of each node). */
export const BODY_TISSUES = ['bone', 'ligament', 'muscle', 'volume', 'fat', 'skin'] as const
export type BodyTissue = typeof BODY_TISSUES[number]

/** UDIM maps as uploaded: `<map>_<tile>.png`, map one of albedo, normal, roughness, subsurface, displacement, ao, curvature, cavity, thickness. */
export type BodyMaps = { files: string[]; displacementScaleMm?: number }

/**
 * `look_body`: Cycles looks of a build. `skin`: body.glb with its maps (random-walk subsurface skin; eyes, teeth from layers.glb when it
 * is given); `clay`: body.glb (or the skin of layers.glb) in one matte grey; `layers`: the tissues of layers.glb in their colours.
 * Outputs `<shot id>.png` per view and camera (the view name or the camera id), `<shot id>.<pass>.png` per extra pass (normal: 8-bit
 * world normal; depth: 16-bit millimetres from the camera, background 65535; curvature: 8-bit, 128 flat; mask: 8-bit index of the
 * tissue, see `masks`; control_depth: 8-bit ControlNet depth, near white, far dark over the body's own range with headroom, background 0;
 * lines: 8-bit white lines on black, the clay's occluding contour plus creases, about 2 px), `sheet.png` (every beauty shot side by side) and `look.json` (this result).
 */
export type BodyLookSpec = {
  body?: string
  layers?: string
  skeleton?: string
  maps?: BodyMaps
  shading: 'skin' | 'clay' | 'layers'
  tissues?: BodyTissue[]
  views: BodyView[]
  cameras: BodyCamera[]
  width: number
  height: number
  samples: number
  passes: ('normal' | 'depth' | 'curvature' | 'mask' | 'control_depth' | 'lines')[]
  /** Cycles (default; OptiX or CUDA when the worker has a card) or Eevee for a fast look. */
  engine?: 'cycles' | 'eevee'
}
/**
 * The exact projection of an orthographic shot (a camera with `orthoScaleMm`), read back from Blender's camera, in the character frame
 * (mm, +Y up): a point p lands at pixel u = width / 2 + (p - center) . right / mmPerPx, v = height / 2 - (p - center) . up / mmPerPx.
 */
export type BodyOrtho = { center: [number, number, number]; right: [number, number, number]; up: [number, number, number]; forward: [number, number, number]; mmPerPx: number; width: number; height: number }
/** `camera.fovDeg` is 0 for an orthographic shot, which also carries `ortho`. */
export type BodyLookShot = { id: string; png: string; passes: Record<string, string>; camera: { position: [number, number, number]; target: [number, number, number]; fovDeg: number }; ortho?: BodyOrtho }
/** `engine` is the one it rendered with; `skippedPasses` the passes Eevee cannot draw (no file for them in any shot). */
export type BodyLookResult = {
  shots: BodyLookShot[]; sheet: string; masks: Record<string, number>; engine: 'cycles' | 'eevee'; skippedPasses: BodyLookSpec['passes']; files: BlenderSetFile[]; seconds: number
}

/**
 * `bake_body_maps`: the high-resolution skin (`high`: a GLB whose node named `skin`, else its largest mesh, is the level set at fine
 * voxels) baked onto the canonical body (`body`: body.glb with its UDIM UVs). Outputs `<map>_<tile>.png` per UDIM tile: normal (8-bit
 * tangent space, +Y up, as the texture stage's), displacement (16-bit, 32768 the surface, `displacementScaleMm` per 32767), ao, curvature
 * (128 flat), cavity, thickness (8-bit); report.json (this result).
 */
export type BodyBakeSpec = {
  body: string
  high: string
  size: 1024 | 2048 | 4096
  /** How far the rays search from the canonical surface for the high one, mm (both ways). */
  cageMm: number
  maps: ('normal' | 'displacement' | 'ao' | 'curvature' | 'cavity' | 'thickness')[]
  /**
   * The texture stage's procedural maps to merge the bake into, written under the same names: normal by reoriented normal mapping
   * (the procedural detail on the baked surface), displacement summed (the result's scale is the larger of the two), the rest as given.
   */
  base?: BodyMaps
}
export type BodyBakeResult = { tiles: number[]; files: BlenderSetFile[]; displacementScaleMm: number; missedTexels: number; seconds: number }

/**
 * `rig_body`: the production rig as `human.blend`. Inputs: `body` (body.glb: the skinned canonical mesh, its joints, weights and the
 * joint limits in its scene extras), `skeleton` (skeleton.json), optional `layers` (layers.glb: eyes, teeth, tongue taken from its volume
 * nodes), `muscles` (muscles.json: the routed centerlines), `baked` (baked.glb: the flesh stage's morph targets and animations), `maps`.
 * `clips` names motion files (`aistudio.body-clip/1`, made by the anatomy worker's `plan_motion`; at most 16, 4000 frames each): each
 * becomes an action named by its motion (`walk`, `walk.2`) on the rig, the planted feet locked by the foot IK, kept in human.blend.
 * Outputs human.blend, rig.json (this result) and rig.png (the rig posed in its check pose, front, clay).
 */
export type BodyRigSpec = {
  body: string
  skeleton: string
  layers?: string
  muscles?: string
  baked?: string
  clips?: string[]
  maps?: BodyMaps
  limits: boolean
  ik: boolean
  muscleRig: boolean
  correctives: boolean
  face: { eyes: boolean; jaw: boolean }
  /** The rig layers; each defaults to true except `membrane` (false: a Cloth skin does not export). `itasc`: IK on the iTaSC solver (needs `ik`). `splineIk`: spine and neck on NURBS curves. `ligaments`: Limit Distance tethers from skeleton.json's `ligaments`. `fascia`: `fascia` / `fascia_proxy`, the body pushed in `fasciaMm` (0 to 60, default 8). `cage`: `cage` decimated to `cageRatio` (0.01 to 1, default 0.1) and `skin_sim` bound to it by Surface Deform; `membrane` adds Cloth to `skin_sim`. `dualQuaternion`: the Armature modifiers preserve volume. */
  itasc?: boolean
  splineIk?: boolean
  ligaments?: boolean
  fascia?: boolean
  fasciaMm?: number
  cage?: boolean
  cageRatio?: number
  membrane?: boolean
  dualQuaternion?: boolean
  /** The face stage's face.npz: one shape key per named expression (ARKit and FACS names), deltas on the body's vertices. */
  faceShapes?: string
  /** Joints added to the armature (jiggle and genital joints), JSON: `{ id, parent, head, tail, roll?, spring?: { stiffness, damping, gravity } }[]` in the character frame (mm); the spring settings ride on the bone as custom properties for engines' spring bones. */
  extraJoints?: string
}
export type BodyRigResult = {
  bones: number
  limits: number
  ikChains: string[]
  muscles: number
  correctives: number
  shapeKeys: number
  /** `spine` and/or `neck`: the groups on a Spline IK curve (`<group>_curve`). */
  splineIk: string[]
  /** Ligament tethers made from skeleton.json's `ligaments`. */
  ligaments: number
  /** The armature's IK solver, `ITASC` or `STANDARD`. */
  solver: string
  /** Joints whose `type` set their IK stiffness. */
  jointTypes: number
  fascia: boolean
  /** The `cage` object's vertices and whether `skin_sim` bound to it; null without the cage. */
  cage: { vertices: number; bound: boolean } | null
  membrane: boolean
  dualQuaternion: boolean
  /** One row per clip: the action's name, frames and fps, the bones keyed, the tracks that had no bone or axis, and the largest distance (mm) a planted ankle strays from its pin. */
  clips: { name: string; motion: string; frames: number; fps: number; keyed: number; missing: string[]; footSlideMm: number }[]
  checks: { name: string; ok: boolean; value: number; limit: number }[]
  warnings: string[]
  files: BlenderSetFile[]
  seconds: number
}

/**
 * The hair a body grows (`hair` dials). Lengths in mm; densities in strands per cm²; melanin 0–1. `pubic` (the `pubic` region of
 * regions.npz, parented to the pelvis bone; `curl` 0–1 is the mean, each strand varies around it) and `vellus` (the `face` region:
 * short fine hair up over the forehead, down over cheeks, lip and chin) are grown only when given.
 */
export type BodyHairParams = {
  style: 'bald' | 'buzz' | 'short' | 'bob' | 'shoulder' | 'long'
  lengthMm: number
  density: number
  curl: number
  parting: 'none' | 'left' | 'right' | 'centre'
  eumelanin: number
  pheomelanin: number
  grey: number
  brows: { density: number; lengthMm: number }
  lashes: { density: number; lengthMm: number }
  pubic?: { density: number; curl: number; lengthMm: number }
  vellus?: { density: number; lengthMm: number }
}
/**
 * `hair_body`: hair curves added to the rig's `human.blend` (`blend`): the scalp from the `scalp` region (`regions`: regions.npz of
 * body.glb's vertices; `body`: that body.glb, to match its vertices by position), brows and lashes from the face keypoints
 * (`keypoints`: keypoints.json), each parented to the head bone, with the Principled Hair BSDF (Chiang, cuticle Offset 2.5°). The scalp
 * combs round a whorl at the crown vertex (`whorlMm`, anatomy frame; null when bald). Each group carries Geometry Nodes modifiers
 * from Blender's bundled hair assets (`modifiers`: group -> the asset names in order: Clump, Curl, Frizz, Hair Curves Noise).
 * Outputs human.blend, hair.json (this result) and hair.png (a face and a back look, skin shading).
 */
export type BodyHairSpec = { blend: string; body: string; regions: string; keypoints: string; hair: BodyHairParams; seed: number }
export type BodyHairResult = {
  strands: { scalp: number; brows: number; lashes: number; pubic: number; vellus: number }
  whorlMm: [number, number, number] | null
  modifiers: Record<string, string[]>
  files: BlenderSetFile[]
  seconds: number
}

/**
 * `export_body`: the finished human from `human.blend` (`blend`) as the formats asked (human.glb with its maps, shape keys and
 * animations; human.fbx; human.usdc), `abc` (one human.<clip>.abc per action over its frames, else human.abc; every visible mesh with a
 * per-point `velocity` attribute in m/s from frame differences, a float colour attribute: Alembic has no velocity option), `blend`
 * (human.sdf.blend: every mesh carries Mesh to SDF Grid / Store Named Grid Geometry Nodes, the grid `sdf`) and, when asked, a Cycles
 * turntable (turntable.mp4, H.264) and turntable.png (its first frame); export.json (this result).
 */
export type BodyExportSpec = {
  blend: string
  formats: ('glb' | 'fbx' | 'usdc' | 'abc' | 'blend')[]
  turntable: { frames: number; width: number; height: number; samples: number } | null
  /**
   * Unreal's ML Deformer training data: the flesh stage's poses (`poses`, JSON: per frame each deform joint's local rotation) keyed as one
   * animation on the rig and written as `ml_deformer.fbx`, and the simulated skin of the same frames (`cache`, the flesh stage's
   * ml_deformer.npz) written as `ml_deformer.abc`; null or absent: none.
   */
  mlDeformer?: { poses: string; cache: string } | null
}
/** `animations`: the animation names read back from the written human.glb (empty without a GLB or without actions). */
export type BodyExportResult = {
  files: BlenderSetFile[]
  sizes: Record<string, number>
  animations: string[]
  alembic: { file: string; clip: string | null; start: number; end: number }[]
  sdf: string[]
  /** The ML Deformer pair when asked: the posed animation, the simulated cache and their frame count. */
  mlDeformer?: { fbx: string; abc: string; frames: number } | null
  seconds: number
}

/**
 * `render_body_passes`: a built human at given cameras as a conditioning package for video and image models. `blend` is human.blend
 * (rig stage; maps uploaded beside it), optionally posed by `pose` (deform bone → local rotation in degrees, XYZ Euler, applied over the
 * rest pose) or played over `frames` of its animation (`clip`: an action name in the blend). Outputs per camera and frame
 * `<camera id>[.<frame>].exr` (multilayer, 32-bit float, linear: the passes asked), `<camera id>[.<frame>].png` (the beauty, AgX,
 * 8-bit), and passes.json (this result: every camera's intrinsics and extrinsics in the anatomy frame, mm, Y-up).
 * Cryptomatte keys the blend's objects. `tissues` renders only the tissue objects of those kinds (an object is a tissue by its `tissue`
 * custom property, else by a word in its name; the body mesh is the skin), so bones and each muscle can show where the skin is left
 * out; it needs the cryptomatte pass. `subdivision` (0–2) adds a simple subdivision modifier to the body and turns the skin material's
 * bump into true displacement. The result's `cryptomatte` (with the cryptomatte pass) has the first EXR's manifest (object name → id
 * hash) and the rendered objects per tissue (null without `tissues`).
 */
export type BodyPassesSpec = {
  blend: string
  pose?: Record<string, [number, number, number]>
  clip?: { action: string; start: number; end: number; step: number }
  cameras: BodyCamera[]
  width: number
  height: number
  samples: number
  passes: ('beauty' | 'normal' | 'depth' | 'ao' | 'cryptomatte' | 'motion' | 'albedo')[]
  tissues?: ('skin' | 'muscle' | 'bone')[]
  subdivision?: number
}
export type BodyPassesShot = {
  id: string
  frame: number | null
  exr: string
  png: string
  camera: { position: [number, number, number]; target: [number, number, number]; fovDeg: number; sensorMm: number; lensMm: number; width: number; height: number }
}
export type BodyPassesResult = {
  shots: BodyPassesShot[]
  layers: string[]
  cryptomatte?: { objects: Record<string, string>; tissues: Record<'skin' | 'muscle' | 'bone', string[]> | null }
  files: BlenderSetFile[]
  seconds: number
}

