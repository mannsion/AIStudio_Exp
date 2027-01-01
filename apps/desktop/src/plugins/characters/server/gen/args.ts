import type { EditJob, PictureInput } from '~/server/picture-jobs'

/**
 * The engines' arguments, word for word as their tools read them (infrastructure/engines: `comfy` hero-frame, portrait-frame and view-matte,
 * `espalier` shape, `blender` guides, `hi3d` refine, `hair` hair) and as the People flow ran them (backup/people-pipeline-2026-11-11,
 * server/steps.ts `guidedViews`, contracts/steps.ts `qwen-views`, `pixal3d`, `hi3d`). Pure, so every argument name is tested.
 */

/** The weights each engine job reads (stages of infrastructure/configuration/models/comfyui.json), fetched before it runs. */
export const STAGES = {
  frame: ['people-cut'],
  guess: ['people-pixal3d', 'people-pixal3d-single'],
  views: ['people-anyangle'],
  shape: ['people-pixal3d'],
  hi3d: ['people-hi3d'],
  delight: ['people-delight'],
  normals: ['people-normals'],
  hair: ['people-hair'],
  kimodo: ['people-kimodo'],
  gemx: ['people-gemx'],
  flowhmr: ['people-flowhmr'],
  proto: ['people-proto'],
} as const

/** The grey the guess is rendered on, as AnyAngle's own workflow renders its 3D guess. */
export const GUIDE_BACKGROUND = '#848484'
/** How far (pixels at 2K) a drawn view may reach outside its guide before what is beyond is cut off. */
export const GUIDE_MARGIN = 96

/** `comfy hero-frame`: the hero cut out and framed as the rig's front camera sees it (2K, longest side 1/1.1). Its defaults are the rig's. */
export const heroFrameArgs = () => ({})

/** `espalier shape` on the framed hero alone: Pixal3D's single-view flow, painted, the 3D guess every view is drawn over. */
export const guessArgs = (seed: number) => ({ model: 'pixal3d', single: true, seed, texture: 2048, pipeline: '1024_cascade', faces: 400000 })

/** `blender guides`: the guess rendered from the ten cameras, in depth and in its own colours, held to the hero's outline. */
export const guidesArgs = (sideElevation: number) => ({ sideElevation, color: true, background: GUIDE_BACKGROUND, aligned: true })

/** `comfy view-matte`: every view cut out, set onto its guide and brought to 1024, with the overlap and stray measured. */
export const matteArgs = () => ({ diagonals: true, guideMargin: GUIDE_MARGIN })

/**
 * How far (pixels at 2K) a head view may reach outside its guide before what is beyond is cut off, and how far below the neck the
 * portrait's shoulders may: half the body's, on a figure drawn four to five times larger, so a tighter hold on the same surface.
 */
export const HEAD_GUIDE_MARGIN = 48
/** How much a head view may be scaled to lie on its guide: it was drawn over that guide's render, so only a little. */
export const HEAD_SCALE_RANGE = [0.85, 1.18] as const

/**
 * `comfy portrait-frame`: the portrait cut out and laid on the bust's front guide by its outline above the neck (scale and shift),
 * its shoulders kept inside the guide grown by the margin, the bust's own colour render filling the guide where the portrait runs out.
 */
export const portraitFrameArgs = () => ({ guideMargin: HEAD_GUIDE_MARGIN })

/** `comfy view-matte` for the head ring: each view set onto its guide by its head (no feet), measured above the neck. */
export const bustMatteArgs = (sideElevation: number) => ({ bust: true, guideMargin: HEAD_GUIDE_MARGIN, sideElevation, scaleRange: [...HEAD_SCALE_RANGE] })

/** `espalier shape` on the ten views: Pixal3D multi-view at 1536, texture off, remeshed to one million faces (the mold is decimated further), the raw triangles kept beside them. */
export const shapeArgs = (seed: number, sideElevation: number) => ({ model: 'pixal3d', seed, maxTokens: 100000, faces: 1000000, sideElevation })

/** The parts Hi3D refines: the hands and feet (the head roughens stylized hair and lips; the whole figure flattens the face). */
export const HI3D_PARTS = ['left hand', 'right hand', 'left foot', 'right foot'] as const

/**
 * `hi3d refine` per part on the sculpt, carried back onto it in place (only the named parts move; a shape this dense is not
 * subdivided again), at 1024 in 25 steps, once, with sequential offload only when the card runs out of memory.
 */
export const hi3dArgs = (seed: number) => ({ only: [...HI3D_PARTS], subdivide: false, seed, resolution: 1024, steps: 25, tries: 1, retryOffload: true })

/** The name the hair model's picture is given, as `hair` reads it (its `reference`). */
export const HAIR_REFERENCE = 'reference.png'

/** `hair` (HairDeck, infrastructure/engines/hair/run.py): the picture, the seed, the sampling steps and the guidance (cfg). */
export const hairArgs = (seed: number, steps: number, cfg: number) => ({ reference: HAIR_REFERENCE, seed, steps, cfg })

/** AnyAngle's own sentence, word for word as its LoRA was trained: image 1 is the hero, image 2 the render whose camera the view takes. */
export const ANYANGLE_WORDS = 'Change the camera angle from <image2> to <image1>.'
export const ANYANGLE_LORA = 'qwen-2.1/QI2.1_AnyAngle.safetensors'
/** The size each view is drawn at: the largest AnyAngle runs at, the hero and the render read at the same size. */
export const VIEW_DRAW_SIZE = 1536

/**
 * One view: Qwen-Image 2.1 Edit with the AnyAngle LoRA redraws the framed hero from the guide camera's render. No words describe the
 * person and no other LoRA or model is loaded, so nothing pulls a view away from the design. 25 steps at cfg 3 (euler, simple).
 */
export function viewEdit(input: { hero: PictureInput; render: PictureInput; seed: number; size?: number }): EditJob {
  const size = input.size ?? VIEW_DRAW_SIZE
  return {
    op: 'edit', engine: 'qwen-image', instruction: ANYANGLE_WORDS, seed: input.seed,
    image: input.hero, references: [input.render],
    size: `${size}x${size}`, steps: 25, cfg: 3, sampler: 'euler', scheduler: 'simple',
    addLoras: [{ name: ANYANGLE_LORA, strength: 1 }], stages: [...STAGES.views], extras: { resolution: size },
  }
}

/** A seed from a param: empty or absent draws a new one, else a whole number from 0 to 2³²−1. */
export function seedOf(value: unknown, random = Math.random): number {
  if (value === undefined || value === null || (typeof value === 'string' && !value.trim())) return Math.floor(random() * 2 ** 32)
  const number = typeof value === 'number' ? value : Number(String(value).trim())
  if (!Number.isInteger(number) || number < 0 || number >= 2 ** 32) throw new Error('A seed is a whole number from 0 to 4294967295, or empty for a new one.')
  return number
}

/** The names the motion engines read their inputs by: the rig `grow_motion_rig` made (both), the video (FlowHMR). */
export const ENGINE_RIG = 'rig.glb'
export const MOTION_VIDEO = 'video.mp4'

/**
 * `kimodo motion` (infrastructure/engines/kimodo/run.py): the prompt in Kimodo's own phrasing, how long (it makes 10 seconds at a
 * time and chains longer ones), the seed, and for a cycle `loop` with `inPlace` (a cycle cut out of the motion after its feet were
 * planted, in place unless `inPlace` is false; a motion that is not a cycle keeps the travel the model gave it whatever `inPlace` says). `levelGaze` is
 * always on: a model learned from people in a capture room who watch the floor, and walking its head hangs 15 to 50 degrees down, which read on the
 * character as a body falling forward (Kimodo's own default turns it on only for a cycle). The rest of its arguments stay at its own defaults
 * (foot lock, idle trimmed).
 */
export const kimodoArgs = (input: { prompt: string; seconds: number; seed: number; loop: boolean; inPlace: boolean }) =>
  ({ rig: ENGINE_RIG, prompt: input.prompt, seconds: input.seconds, seed: input.seed, levelGaze: true, ...input.loop ? { loop: true, inPlace: input.inPlace } : {} })

/** `flowhmr mocap` (infrastructure/engines/flowhmr/run.py): the video, the seed, and `staticCamera` for a film whose camera never moves (the video model's: its words say so); otherwise its camera is read from the video unless the camera model is missing. */
export const flowhmrArgs = (seed: number, staticCamera = false) => ({ rig: ENGINE_RIG, video: MOTION_VIDEO, seed, ...staticCamera ? { staticCamera: true } : {} })

/** `gemx mocap` (infrastructure/engines/gemx/run.py): NVIDIA GEM-X native77 whole-body + expressive fingers motion capture with SOMA-X contact/IK. */
export const gemxArgs = (seed: number, staticCamera = false) => ({ rig: ENGINE_RIG, video: MOTION_VIDEO, seed, ...staticCamera ? { staticCamera: true } : {} })

/** `proto polish` (infrastructure/engines/proto/run.py): NVIDIA ProtoMotions 3 Newton/MuJoCo Warp SOMA physics tracker on Kimodo's `soma.npz`. */
export const protoArgs = (seed: number, cycle?: { loop: boolean; seconds: number; inPlace: boolean }) => ({
  rig: ENGINE_RIG, soma: 'soma.npz', seed, steps: 25_000_000,
  ...cycle?.loop ? { loop: true, seconds: cycle.seconds, inPlace: cycle.inPlace } : {},
})

/** `delight delight` (infrastructure/engines/delight/run.py): StableDelight view/portrait delighting before UV albedo baking. */
export const delightArgs = (files: readonly string[], strength = 0.65, resolution = 1024) => ({ files: [...files], strength, resolution })

/** `delight normal` (infrastructure/engines/delight/run.py): Marigold Normals v1.1 portrait normal extraction for facial micro-relief. */
export const normalsArgs = (files: readonly string[], resolution = 1024, steps = 4, ensemble = 2) => ({ files: [...files], resolution, steps, ensemble })
