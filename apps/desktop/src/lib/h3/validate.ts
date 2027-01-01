import { H3_SPEC_LIMITS as LIMITS, splitPins, wiredFrames } from './capability'
import { H3_FPS, onGrid, secondsOfFrames, tailOnGrid } from './grid'
import type { H3MediaFacts, H3MediaLookup, H3Spec } from './types'

/**
 * What keeps a spec from running, as plain sentences each with its fix. Hard limits only: more
 * inputs than a node or workflow has, a pin outside the shot, a canvas or length H3 cannot take, a reference clip under 5 frames,
 * a control with nothing to follow, media that is gone, a continuation's sound beside reference audio (ComfyUI #16289), audio with
 * no picture or video beside it, an audio pin that runs past the shot, Veda without its predictor, a layout out of range, and the
 * LoRA and VSA rules of `presetProblems`. Everything H3 accepts is allowed: an exact first frame beside references is not a problem
 * (it compiles to a guide and a reference picture), nor is an untrained length or canvas (`specWarnings`), nor a combination with
 * known behaviour (`specNotes`). The shared `h3Problems` refuses references beside exact frames, which is Scratch's rule.
 */

type Kind = H3MediaFacts['kind']

const count = (n: number, noun: string) => `${n} ${noun}${n === 1 ? '' : 's'}`
const KIND_NAME: Record<Kind, string> = { image: 'a picture', video: 'a video', audio: 'an audio clip' }
/** The control types a video is read into per frame (the workflows' `control_pre`). */
const READ_FROM_VIDEO: readonly string[] = ['pose', 'depth', 'canny']
/** `BlockSparseAttention`'s dense blocks: block numbers and ranges ("0, 1, 47-49"). */
const DENSE_BLOCKS = /^\s*\d+(\s*-\s*\d+)?(\s*,\s*\d+(\s*-\s*\d+)?)*\s*$/

/** A canvas side brought to a multiple of 32 within what the workflows take. */
const snapSide = (side: number) => Math.min(LIMITS.side.max, Math.max(LIMITS.side.min, Math.round((Number.isFinite(side) ? side : 768) / LIMITS.multiple) * LIMITS.multiple))
const sideOk = (side: number) => Number.isInteger(side) && side >= LIMITS.side.min && side <= LIMITS.side.max && side % LIMITS.multiple === 0
/** A share of the steps (0–1), and a control or layout strength (0–2: 1 is the model card's). */
const share = (value: number) => value >= 0 && value <= 1
const strength = (value: number) => value >= 0 && value <= 2

/** The hard limits of a spec, one sentence each (empty: it can run). `media` gives the facts of every key the spec names. */
export function specProblems(spec: H3Spec, media: H3MediaLookup): string[] {
  const problems: string[] = []
  const add = (text: string) => void problems.push(text)
  const references = spec.task === 'references'
  const lastFrame = spec.frames - 1
  const seconds = Math.round(secondsOfFrames(spec.frames) * 100) / 100

  /** A media key's facts when it is there and of a kind the input takes; else the problem is added. `sound`: a video must have sound. */
  const facts = (what: string, key: string, accepts: readonly Kind[], sound = false): H3MediaFacts | null => {
    if (!key) {
      add(`${what} has nothing in it: pick one from the pool, or remove it.`)
      return null
    }
    const found = media(key)
    if (!found) {
      add(`${what} points at media that is not in the pool (it was deleted, or is still being made): pick another, or remove it.`)
      return null
    }
    if (!accepts.includes(found.kind)) {
      add(`${what} is ${KIND_NAME[found.kind]}, but it takes ${accepts.map((kind) => KIND_NAME[kind]).join(' or ')}: pick one that fits.`)
      return null
    }
    if (sound && found.kind === 'video' && found.hasAudio === false) {
      add(`${what} is a video without sound: pick an audio clip, or a video that has sound.`)
      return null
    }
    return found
  }

  // ---- length and canvas
  if (!Number.isInteger(spec.frames)) add('The length must be a whole number of frames.')
  else if (spec.frames < LIMITS.node.min || spec.frames > LIMITS.node.max) add(`The node takes ${LIMITS.node.min} to ${LIMITS.node.max} frames: ${spec.frames} is outside that.`)
  else if ((spec.frames - 5) % 17 !== 0) add(`H3 renders frame counts on a 17k+5 grid (107, 124, 141, 158 …): ${spec.frames} is not on it. Use ${tailOnGrid(spec.frames)} or ${onGrid(spec.frames)} frames.`)
  if (!sideOk(spec.width) || !sideOk(spec.height)) {
    add(`The canvas sides must be multiples of ${LIMITS.multiple} from ${LIMITS.side.min} to ${LIMITS.side.max}: ${spec.width}×${spec.height} is not. Try ${snapSide(spec.width)}×${snapSide(spec.height)}.`)
  }

  // ---- how many inputs the nodes and workflows take
  let over = false
  if (spec.pictures.length > LIMITS.pictures) {
    over = true
    add(`H3 takes at most ${count(LIMITS.pictures, 'reference picture')}: this shot has ${spec.pictures.length}. Remove ${spec.pictures.length - LIMITS.pictures}.`)
  }
  if (spec.videos.length > LIMITS.videos) {
    over = true
    add(`H3 takes at most ${count(LIMITS.videos, 'reference video')}: this shot has ${spec.videos.length}. Remove ${spec.videos.length - LIMITS.videos}.`)
  }
  if (spec.audios.length > LIMITS.audios) {
    over = true
    add(`H3 takes at most ${count(LIMITS.audios, 'reference audio clip')}: this shot has ${spec.audios.length}. Remove ${spec.audios.length - LIMITS.audios}.`)
  }
  // on References the exact first and last frames go in as reference pictures too, after the subjects (`wiredFrames`)
  const exact = references ? (spec.first ? 1 : 0) + (spec.last ? 1 : 0) : 0
  const files = spec.pictures.length + spec.videos.length + spec.audios.length + exact
  if (!over && files > LIMITS.files) add(`H3 takes at most ${LIMITS.files} reference files in all (pictures, videos, audio clips and the exact frames on References): this shot has ${files}. Remove ${files - LIMITS.files}.`)
  const wired = wiredFrames(spec)
  if (references && exact && spec.pictures.length <= LIMITS.pictures && ((spec.first && wired.first === null) || (spec.last && wired.last === null))) {
    add(`H3 takes at most ${count(LIMITS.pictures, 'reference picture')}, and on the reference model the exact first and last frame take slots of their own: this shot has ${spec.pictures.length} pictures and ${exact} exact ${exact === 1 ? 'frame' : 'frames'}. Remove ${spec.pictures.length + exact - LIMITS.pictures}.`)
  }

  const pins = splitPins(spec.pins, media)
  const guides = pins.pictures.length + exact
  if (guides > LIMITS.picturePins) {
    add(`The workflows have ${LIMITS.picturePins} picture guide slots${references ? ' (the first and last frame take two of them on the reference model)' : ''}: this shot uses ${guides}. Remove ${guides - LIMITS.picturePins}.`)
  }
  if (pins.clips.length > LIMITS.clipPins) add(`The workflows have ${LIMITS.clipPins} pinned clip slots: this shot has ${pins.clips.length}. Remove ${pins.clips.length - LIMITS.clipPins}.`)
  if (spec.audioPins.length > LIMITS.audioPins) add(`The workflows have ${LIMITS.audioPins} audio pin slots: this shot has ${spec.audioPins.length}. Remove ${spec.audioPins.length - LIMITS.audioPins}.`)

  // the first/last-frame node has no input for the reference model's pictures, videos and audio
  if (!references) {
    const inputs: string[] = []
    if (spec.pictures.length) inputs.push(count(spec.pictures.length, 'reference picture'))
    if (spec.videos.length) inputs.push(count(spec.videos.length, 'reference video'))
    if (spec.audios.length) inputs.push(count(spec.audios.length, 'reference audio clip'))
    if (inputs.length) add(`The reference model takes these (${inputs.join(', ')}): switch the shot to References, or remove them. The first/last-frame model has no input for them.`)
  }

  // ---- exact frames and pins: their media, and where they sit in the shot
  if (spec.first !== null) facts('The first frame', spec.first, ['image'])
  if (spec.last !== null) facts('The last frame', spec.last, ['image'])
  for (const [index, pin] of spec.pins.entries()) {
    const found = facts(`Pin ${index + 1} (frame ${pin.frame})`, pin.key, ['image', 'video'])
    if (found?.kind === 'video') {
      const label = `Clip pin ${index + 1} (frame ${pin.frame})`
      if (!Number.isInteger(pin.frame) || pin.frame < 0) add(`${label} must start at a frame from 0 on: move it inside the shot.`)
      if (found.frames !== undefined && found.frames < LIMITS.refClipMinFrames) {
        add(`${label} is a clip of only ${found.frames} frames: a pinned clip needs at least ${LIMITS.refClipMinFrames}.`)
      } else if (found.frames !== undefined && pin.frame >= 0 && pin.frame + tailOnGrid(found.frames) > spec.frames) {
        add(`${label} runs ${tailOnGrid(found.frames)} frames (its ${found.frames}, cut to H3's grid) but only ${spec.frames - pin.frame} are left in the shot: pin it earlier, use a shorter clip, or make the shot longer.`)
      }
    } else if (!Number.isInteger(pin.frame) || (pin.frame !== -1 && (pin.frame < 0 || pin.frame > lastFrame))) {
      add(`Pin ${index + 1} sits at frame ${pin.frame}, outside the shot (0 to ${lastFrame}, or -1 for the last frame): move it inside.`)
    }
  }
  for (const [index, pin] of spec.audioPins.entries()) {
    const found = facts(`Audio pin ${index + 1} (frame ${pin.frame})`, pin.key, ['audio', 'video'], true)
    if (!Number.isInteger(pin.frame) || pin.frame < 0 || pin.frame > lastFrame) add(`Audio pin ${index + 1} starts at frame ${pin.frame}, outside the shot (0 to ${lastFrame}): move it inside.`)
    // a clip placed at a frame plays its whole length from there: past the shot's last frame it is cut, and that is refused
    if (found && found.seconds !== undefined && pin.frame >= 0) {
      const past = (pin.frame + found.seconds * H3_FPS - spec.frames) / H3_FPS
      if (past * H3_FPS > 1) add(`Audio pin ${index + 1} runs ${Math.max(0.1, past).toFixed(1)} s past the end: trim it (use_range) or pin it earlier.`)
    }
  }
  if (spec.continueFrom) {
    const source = facts('The continuation', spec.continueFrom.key, ['video'])
    const frames = spec.continueFrom.frames
    if (!Number.isInteger(frames) || frames < 1 || frames > spec.frames) add(`The continuation pins ${frames} frames, but the shot has ${spec.frames}: use 1 to ${spec.frames} frames.`)
    if (source?.frames !== undefined && source.frames < LIMITS.refClipMinFrames) add(`The take to continue has only ${source.frames} frames: a continuation needs at least ${LIMITS.refClipMinFrames}.`)
  }

  // ---- the reference model's inputs (on Frames they are already named above)
  if (references) {
    for (const [index, picture] of spec.pictures.entries()) facts(`Reference picture ${index + 1}${picture.name.trim() ? ` (${picture.name.trim()})` : ''}`, picture.key, ['image'])
    let videoSeconds = 0
    let audioSeconds = 0
    for (const [index, video] of spec.videos.entries()) {
      const what = `Reference video ${index + 1}`
      const found = facts(what, video.key, ['video'])
      // a tail replaces the clip: only its frames are sent
      if (video.tail && Number.isFinite(video.tail.frames)) videoSeconds += video.tail.frames / H3_FPS
      else videoSeconds += found?.seconds ?? (found?.frames !== undefined ? found.frames / H3_FPS : 0)
      if (found?.frames !== undefined && found.frames < LIMITS.refClipMinFrames) add(`${what} has only ${found.frames} frames: a reference clip needs at least ${LIMITS.refClipMinFrames}.`)
      if (video.tail && (!Number.isInteger(video.tail.frames) || video.tail.frames < LIMITS.refClipMinFrames)) add(`${what}'s tail is ${video.tail.frames} frames: a reference clip needs at least ${LIMITS.refClipMinFrames}.`)
      if (video.tail && !(video.tail.scale > 0)) add(`${what}'s tail scale must be above 0: ${video.tail.scale}.`)
      if (video.audio && found?.hasAudio === false) add(`${what} has no sound to send: turn its sound off.`)
    }
    for (const [index, audio] of spec.audios.entries()) {
      const found = facts(`Reference audio ${index + 1}`, audio.key, ['audio', 'video'], true)
      audioSeconds += found?.seconds ?? (found?.frames !== undefined ? found.frames / H3_FPS : 0)
    }
    const rounded = (value: number) => Math.round(value * 10) / 10
    if (videoSeconds > LIMITS.referenceSeconds + 1e-6) add(`The reference videos run ${rounded(videoSeconds)} s together; H3 takes at most ${LIMITS.referenceSeconds} s of them: cut a tail or drop one.`)
    if (audioSeconds > LIMITS.referenceSeconds + 1e-6) add(`The reference audio runs ${rounded(audioSeconds)} s together; H3 takes at most ${LIMITS.referenceSeconds} s of it: cut it or drop one.`)

    // a continuation that carries its sound beside a standalone reference audio: the two audio latents disagree in shape (#16289)
    if (spec.continueFrom && spec.audios.length && spec.continueFrom.sound && media(spec.continueFrom.key)?.hasAudio !== false) {
      add('The continuation carries its sound and a standalone reference audio clip is sent as well: ComfyUI #16289 (the two audio latents disagree in shape, so the run fails). Turn the continuation\'s sound off, or take the reference audio out.')
    }
    // audio is never the only input: the reference model makes its picture from a picture or a video (the vendor's rule)
    const visual = spec.pictures.length + spec.videos.length + pins.pictures.length + pins.clips.length + exact + (spec.continueFrom ? 1 : 0) + (spec.control && (spec.control.type === 'inpaint' || spec.control.source.kind === 'video') ? 1 : 0)
    if (visual === 0 && spec.audios.length + spec.audioPins.length > 0) {
      add('This shot has only audio: the reference model needs a picture or a video beside it, since it cannot make a picture from sound alone. Add a reference picture of the speaker or the place, a first frame, or a take to continue.')
    }
  }

  // ---- the control: what it follows, and its settings
  const control = spec.control
  if (control) {
    if (!(control.strength >= 0 && control.strength <= 10)) add(`The control strength must be 0 to 10: ${control.strength}.`)
    if (!(control.start >= 0 && control.start <= 1) || !(control.end >= 0 && control.end <= 1)) add(`The control's start and end are shares of the steps, 0 to 1: ${control.start} and ${control.end}.`)
    if (control.type === 'inpaint') {
      if (!control.mask) add('Inpaint needs a mask: the white of the mask is what is regenerated.')
      else facts('The inpaint mask', control.mask, ['image', 'video'])
      if (!control.source.key) add('Inpaint needs the video it works on.')
      else facts('The inpaint source video', control.source.key, ['video'])
    } else if (control.source.kind === 'video') {
      if (!control.source.key) add('The control needs a video to follow: pick one, or use a pose rig.')
      else facts('The control video', control.source.key, ['video'])
      if (control.source.preprocess && !READ_FROM_VIDEO.includes(control.type)) add(`Only pose, depth and canny can be read from a video: a ${control.type} control video must already be the map. Turn Preprocess off.`)
    } else {
      const rig = control.source.rig
      if (!rig.keys.length) add('The pose rig has no poses yet: add at least one.')
      for (const [index, key] of rig.keys.entries()) {
        if (!(key.at >= 0 && key.at <= seconds)) add(`Pose key ${index + 1} sits at ${key.at} s, outside the shot (0 to ${seconds} s): move it inside.`)
      }
    }
  }

  // ---- the blocking track's layout, and its depth over the set plate: the same ranges as a control's
  const layout = spec.layout
  if (layout) {
    if (!strength(layout.strength)) add(`The layout's strength must be 0 to 2 (1 is the model card's): ${layout.strength}.`)
    if (!share(layout.start) || !share(layout.end)) add(`The layout's start and end are shares of the steps, 0 to 1: ${layout.start} and ${layout.end}.`)
    if (layout.depth) {
      if (!strength(layout.depth.strength)) add(`The depth control's strength must be 0 to 2 (1 is the model card's): ${layout.depth.strength}.`)
      if (!share(layout.depth.start) || !share(layout.depth.end)) add(`The depth control's start and end are shares of the steps, 0 to 1: ${layout.depth.start} and ${layout.depth.end}.`)
    }
  }

  // ---- sampling: what the workflows' parameters and the attention node take
  const sampling = spec.sampling
  if (!Number.isInteger(sampling.steps) || sampling.steps < LIMITS.steps.min || sampling.steps > LIMITS.steps.max) add(`Steps must be a whole number from ${LIMITS.steps.min} to ${LIMITS.steps.max}: ${sampling.steps}.`)
  if (sampling.shift) {
    for (const [name, value] of [['video', sampling.shift.video], ['audio', sampling.shift.audio]] as const) {
      if (!(value >= 0.01 && value <= 100)) add(`The ${name} flow shift must be 0.01 to 100: ${value}.`)
    }
  }
  if (sampling.crf !== null && (!Number.isInteger(sampling.crf) || sampling.crf < 0 || sampling.crf > 51)) add(`The crf must be a whole number from 0 to 51: ${sampling.crf}.`)
  if (!Number.isSafeInteger(spec.seed) || spec.seed < 0) add('The seed must be a whole number from 0 up.')
  for (const lora of sampling.loras) {
    if (!lora.name || !Number.isFinite(lora.strength)) add(`A LoRA in the stack ${lora.name ? `("${lora.name}") ` : ''}needs a name and a strength: fix or remove it.`)
  }
  const sparse = sampling.sparse
  if (sparse) {
    if (sparse.method === 'veda') {
      // Veda's node takes the generated sparsity as a percent, its predictor file and the sparsity of the reference tokens
      if (!(sparse.value >= 0 && sparse.value <= 100)) add(`Veda's sparsity must be 0 to 100 percent: ${sparse.value} (90 is the trained one).`)
      if (!sparse.predictor?.trim()) add('Veda attention needs its predictor file (a stage in models/veda): pick one, or use Sol-Attn, SLA or dense attention.')
      if (sparse.referenceSparsity !== undefined && sparse.referenceSparsity !== null && !(sparse.referenceSparsity >= 0 && sparse.referenceSparsity <= 100)) add(`Veda's reference sparsity must be 0 to 100 percent: ${sparse.referenceSparsity} (0 keeps the references dense).`)
    } else if (sparse.method === 'sol-attn') {
      if (!(sparse.value >= 0 && sparse.value <= 4)) add(`Sol-Attn's tau must be 0 to 4: ${sparse.value}.`)
    } else if (!(sparse.value >= 0.5 && sparse.value <= 95)) {
      add(`${sparse.method === 'vsa' ? 'VSA' : 'SLA'}'s keep percent must be 0.5 to 95: ${sparse.value}.`)
    }
    if (!(sparse.start >= 0 && sparse.start <= 1) || !(sparse.end >= 0 && sparse.end <= 1)) add(`Sparse attention's start and end are shares of the steps, 0 to 1: ${sparse.start} and ${sparse.end}.`)
    // the block-sparse node's own settings: Veda's node takes none of them
    if (sparse.method !== 'veda') {
      if (!Number.isInteger(sparse.extraTokens) || sparse.extraTokens < 0 || sparse.extraTokens > 256) add(`Sparse attention's extra tokens must be a whole number from 0 to 256: ${sparse.extraTokens}.`)
      if (!Number.isInteger(sparse.minTokens) || sparse.minTokens < 0) add(`Sparse attention's minimum sequence must be a whole number of tokens from 0 up: ${sparse.minTokens}.`)
    }
    if (sparse.denseBlocks.trim() && !DENSE_BLOCKS.test(sparse.denseBlocks)) add(`Dense blocks are block numbers and ranges like "0, 1, 47-49": "${sparse.denseBlocks}" is not.`)
  }

  return problems
}
