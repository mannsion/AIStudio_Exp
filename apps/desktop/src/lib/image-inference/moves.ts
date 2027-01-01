/**
 * The Qwen-Image 2.1 edit "moves": edits with more than an instruction (a camera-angle, outfit or next-scene LoRA, a pose
 * or layout from another picture, a new shape). One recipe for every feature that offers them (Video › Scripts'
 * picture-moves, Image › Edit › Detail): a move goes in, the edit to run comes out. Pure: no I/O, no plugin types.
 *
 * Pictures a move takes besides the one it changes are named by `from` (whatever handle the caller uses: a reference's
 * name, an anchor); the plan lists them in `references` in the order the instruction numbers them (`<image2>` first).
 */
import { CONTROL_DEFAULTS } from './control'

export type CameraElevation = 'eye-level' | 'elevated' | 'high-angle' | 'top-down'
export type RestageGuide = 'depth' | 'canny' | 'lineart' | 'scribble' | 'pose'

export type QwenMove =
  /** turn the camera around the subject: `view` one of the twelve trained views (`CAMERA_VIEWS`) or an azimuth in degrees (0 front, 90 right side…); `elevation` one of `CAMERA_ELEVATIONS`, matched loosely */
  | { move: 'camera'; view: string | number; elevation?: CameraElevation | (string & {}); closeUp?: boolean; strength?: number }
  /** the person takes the pose of `from` (a ControlNet pose edit), keeping face, clothes, framing and background */
  | { move: 'pose'; from: string; strength?: number }
  /** a new picture laid out like `from` (its depth, edges, line art, scribble or pose) with `prompt` */
  | { move: 'restage'; from: string; guide: RestageGuide; prompt: string; strength?: number }
  /** dress the person in `what` shown in `from` (the outfit-swap LoRA) */
  | { move: 'outfit'; from: string; what: string }
  /** the same scene in other light: `light` says how */
  | { move: 'relight'; light: string }
  /** a new shape (`aspect` "16:9" or `size` "2048x1152"); `fill` says what fills the new space */
  | { move: 'extend'; aspect?: string; size?: string; fill?: string }
  /** the next moment or camera of the scene (the Next-Scene LoRA): `words` lead with the camera */
  | { move: 'next-scene'; words: string }

/** What a move runs: an instruction edit on the picture with these extras. */
export type MovePlan = {
  instruction: string
  /** LoRAs added after the caller's own for this run only */
  loras: { name: string; strength: number }[]
  /** `models/comfyui.json` stages the run needs fetched first */
  stages: string[]
  /** the other pictures, by the caller's handle, as image 2, 3… */
  references: string[]
  /** a ControlNet guide drawn from a reference (pose, restage) */
  control: { type: RestageGuide; from: string; strength: number } | null
  /** a new shape: an aspect ("16:9") or a size ("2048x1152"), with how the picture takes it */
  size: { value: string; fit: 'extend' } | null
  /** a short label for the result ("Camera: back-left view, high-angle") */
  label: string
}

/**
 * Qwen-Image 2.1's Multiple-Angles LoRA (v2, step 1500, Hugging Face akhaliq): fetched on first use, strength 0.8 by default. At 1.0
 * some seeds copy the picture instead of turning the camera, which the model card answers with 0.8 (measured 2026-10-18 on one
 * portrait: "back view" with seed 989295967 stayed a front view at 1.0 and turned to the back at 0.8; seed 4242 turned at both).
 */
const ANGLES = { lora: 'qwen-2.1/multiple_angles_v2_step1500.safetensors', stage: 'qwen-image-angles', strength: 0.8, max: 1.5 }
/** The Next-Scene LoRA (step 2500): the prompt starts "Next Scene:" and leads with the camera; strength 0.7. */
const NEXT = { lora: 'qwen-2.1/next_scene_step2500.safetensors', stage: 'qwen-image-next-scene', strength: 0.7 }
/** The installed outfit-swap LoRA (no trigger word, strength 1.0). */
const OUTFIT = { lora: 'qwen-2.1/qwen-image-2.1-outfit-swap.safetensors', strength: 1 }
/** The most a ControlNet guide's strength reaches (pose, restage). */
const CONTROL_MAX = 2

/** The twelve views (30° steps from the front, clockwise as the subject sees it) the Multiple-Angles LoRA was trained on. */
export const CAMERA_VIEWS: readonly string[] = ['front view', 'front-right view', 'front-right quarter view', 'right side view', 'back-right quarter view', 'back-right view', 'back view', 'back-left view', 'back-left quarter view', 'left side view', 'front-left quarter view', 'front-left view']
export const CAMERA_ELEVATIONS: readonly CameraElevation[] = ['eye-level', 'elevated', 'high-angle', 'top-down']

const flat = (text: string) => text.toLowerCase().replace(/\bshot\b/g, '').replace(/[^a-z]+/g, '')

/** The view a name ("back view", "Back-Left", "right side") or an azimuth in degrees (nearest 30°; "90", "90°") says. */
function viewOf(view: string | number): string {
  const degrees = typeof view === 'number' ? view : /^\s*-?\d+(?:\.\d+)?\s*°?\s*$/.test(view) ? Number(view.replace('°', '')) : null
  if (degrees !== null) {
    if (!Number.isFinite(degrees)) throw new Error(`"${view}" is not an angle in degrees.`)
    return CAMERA_VIEWS[Math.round((((degrees % 360) + 360) % 360) / 30) % CAMERA_VIEWS.length]
  }
  const name = String(view)
  const found = CAMERA_VIEWS.find((item) => flat(item) === flat(name)) ?? CAMERA_VIEWS.find((item) => flat(item) === `${flat(name)}view`)
  if (!found) throw new Error(`"${name}" is not a view. The views are: ${CAMERA_VIEWS.join(', ')}.`)
  return found
}

function strengthOf(value: number | undefined, fallback: number, max: number): number {
  const strength = value ?? fallback
  if (!Number.isFinite(strength) || strength < 0 || strength > max) throw new Error(`The strength has to be between 0 and ${max}.`)
  return strength
}

function pictureOf(handle: string, say: string): string {
  if (!handle || !handle.trim()) throw new Error(`${say} names a picture: an anchor's name or a shot and frame.`)
  return handle
}

function filled(text: string, say: string): string {
  const words = text.trim()
  if (!words) throw new Error(`Say ${say}.`)
  return words
}

/** The edit a move runs; throws an Error whose message is a sentence to show when the move is not one it can run. */
export function planMove(move: QwenMove): MovePlan {
  const base: Omit<MovePlan, 'instruction' | 'label'> = { loras: [], stages: [], references: [], control: null, size: null }
  switch (move.move) {
    case 'camera': {
      const view = viewOf(move.view)
      const asked = move.elevation ?? 'eye-level'
      const elevation = CAMERA_ELEVATIONS.find((item) => flat(item) === flat(asked))
      if (!elevation) throw new Error(`"${asked}" is not an elevation. The elevations are: ${CAMERA_ELEVATIONS.join(', ')}.`)
      return {
        ...base, instruction: `<mva> ${view}, ${elevation} shot${move.closeUp ? ' close-up' : ''}`,
        stages: [ANGLES.stage], loras: [{ name: ANGLES.lora, strength: strengthOf(move.strength, ANGLES.strength, ANGLES.max) }],
        label: `Camera: ${view}, ${elevation}`,
      }
    }
    case 'pose':
      return {
        ...base, instruction: 'Redraw this picture with the person in the pose of the control picture. Keep their face, hair, clothes, framing and the background exactly the same.',
        control: { type: 'pose', from: pictureOf(move.from, 'from'), strength: strengthOf(move.strength, CONTROL_DEFAULTS.strength, CONTROL_MAX) },
        label: 'Pose',
      }
    case 'restage':
      return {
        ...base, instruction: `${filled(move.prompt, 'what the new picture shows')} Use <image1> only as the layout guide: draw a new picture of what these words say, not a copy of <image1>.`,
        control: { type: move.guide, from: pictureOf(move.from, 'from'), strength: strengthOf(move.strength, CONTROL_DEFAULTS.strength, CONTROL_MAX) },
        label: `Restage: ${move.guide}`,
      }
    case 'outfit':
      return {
        ...base, instruction: `Dress the person in <image1> in ${filled(move.what, 'what they wear')} shown in <image2>. Keep their face, hair, hands, pose and the background exactly the same.`,
        references: [pictureOf(move.from, 'from')], loras: [{ name: OUTFIT.lora, strength: OUTFIT.strength }],
        label: 'Outfit',
      }
    case 'relight':
      return {
        ...base, instruction: `Relight the scene: ${filled(move.light, 'how the light is').replace(/[.\s]+$/, '')}. Keep every person, object, pose, framing and position exactly the same.`,
        label: 'Relight',
      }
    case 'extend': {
      const fix = 'Say the new shape'
      let value: string
      if (move.size) {
        if (!/^\s*\d{2,5}\s*[x×*]\s*\d{2,5}\s*$/i.test(move.size)) throw new Error(`size "${move.size}" is not WIDTHxHEIGHT.`)
        value = move.size.trim()
      } else {
        const match = /^\s*(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)\s*$/.exec(move.aspect ?? '')
        if (!match || !Number(match[1]) || !Number(match[2])) throw new Error(`${fix}: aspect ("16:9", "21:9", "1:1", "9:16") or size ("2048x864"); "${move.aspect ?? ''}" is none.`)
        const ratio = Number(match[1]) / Number(match[2])
        if (ratio < 0.2 || ratio > 5) throw new Error(`An aspect of ${move.aspect} is too narrow; it has to be between 1:5 and 5:1.`)
        value = `${match[1]}:${match[2]}`
      }
      return {
        ...base, instruction: move.fill?.trim() || 'Continue the scene naturally into the new space around the picture: the same place, light and style.',
        size: { value, fit: 'extend' }, label: `Extend: ${value}`,
      }
    }
    case 'next-scene': {
      const words = filled(move.words, 'what the next scene shows')
      return {
        ...base, instruction: /^\s*next scene\s*:/i.test(words) ? words : `Next Scene: ${words}`,
        stages: [NEXT.stage], loras: [{ name: NEXT.lora, strength: NEXT.strength }], label: 'Next scene',
      }
    }
  }
}
