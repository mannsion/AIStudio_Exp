import { H3_SECONDS, H3_WORDS_PER_SECOND, h3SpokenWords, h3Tags, h3Warnings } from '~/lib/video/h3'
import { H3_SPEC_LIMITS as LIMITS, shortName, splitPins, taskOfName } from './capability'
import { H3_FPS, secondsOfFrames, tailOnGrid } from './grid'
import { pictureTokens, specTokens, thousands, videoTokens } from './tokens'
import type { H3MediaLookup, H3Spec } from './types'

/**
 * What is known about a combination, said once and never blocking: behaviour notes (grey: what was
 * measured, what a model's cards say, what a setting costs) and warnings (the words' checks and the untrained). AIStudio
 * builds what the user asks for, the way they ask for it; these only inform. The LoRA and VSA rules that are refused outright
 * are problems (`presetProblems`, presets.ts), not notes.
 */

const FASTH3 = /fasth3/i
const FOUR_STEP = /4[-_ ]?step/i
const round1 = (value: number) => Math.round(value * 10) / 10
/** A voice reference is read from its first seconds: longer ones cause lead-in mumble (the runner trims them). */
const VOICE_REFERENCE_SECONDS = 4
/** The canvases the Veda predictor was trained at (the card's list), as `width×height`. */
const VEDA_CANVASES: ReadonlySet<string> = new Set(['1344x768', '768x1344', '768x768', '1024x768'])

/** What a LoRA's page says about how to run it (the H3 model catalog's LoRA option: strength range, recipe steps, profile warnings). */
export type H3LoraFact = {
  name: string
  title: string
  strength?: { recommended: number; min: number; max: number; basis?: string } | null
  /** The steps its recipe asks for. */
  steps?: number | null
  warnings?: readonly string[]
}

/** The strength a newly added LoRA starts at: its page's recommended one clamped to its range, else `fallback`. */
export function startStrength(fact: Pick<H3LoraFact, 'strength'> | null | undefined, fallback: number, limits: { min: number; max: number } = { min: -2, max: 2 }): number {
  const wanted = fact?.strength?.recommended
  if (typeof wanted !== 'number' || !Number.isFinite(wanted)) return fallback
  const low = Math.max(limits.min, fact?.strength?.min ?? limits.min)
  const high = Math.min(limits.max, fact?.strength?.max ?? limits.max)
  return Math.min(Math.max(wanted, low), Math.max(low, high))
}

/**
 * What the session's LoRAs' pages say against how they run: a strength outside the page's range (MiniMax H3 draws picture and
 * sound with the same blocks, so too much of a LoRA also wrecks the audio), a recipe of more steps than a few-step mode runs, and
 * the profile's warnings about turbo, verbatim. `run.steps` is the steps the take runs; `run.fewStep` says a turbo mode or LoRA is
 * in the stack (`run.mode` names it).
 */
export function loraWarnings(loras: readonly { name: string; strength: number | null }[], facts: readonly H3LoraFact[], run: { steps: number | null; fewStep: boolean; mode?: string }): string[] {
  const out: string[] = []
  for (const lora of loras) {
    const fact = facts.find((item) => item.name === lora.name)
    if (!fact) continue
    const title = fact.title || shortName(lora.name)
    const range = fact.strength
    const strength = lora.strength
    // null follows the page, so it is inside the page's range
    if (range && strength !== null && (strength > range.max || strength < range.min)) {
      out.push(`${title} runs at ${round1(strength)}; its page says ${round1(range.min)}–${round1(range.max)}: ${strength > range.max ? 'above that it also wrecks the sound' : 'below that it may do little'}.`)
    }
    if (run.fewStep && fact.steps && run.steps !== null && fact.steps > run.steps) {
      out.push(`${title} asks for ${fact.steps} steps; ${run.mode ?? 'this mode'} runs ${run.steps}: use Quality or lower the LoRA.`)
    }
    for (const text of fact.warnings ?? []) if (/turbo/i.test(text) && !out.includes(text)) out.push(text)
  }
  return out
}

/** The notes for a spec, in plain sentences (empty: nothing to say). `media` gives the facts of every key the spec names; `loraFacts` the pages of its LoRAs. */
export function specNotes(spec: H3Spec, media: H3MediaLookup, loraFacts: readonly H3LoraFact[] = []): string[] {
  const notes: string[] = []
  const references = spec.task === 'references'
  const sampling = spec.sampling
  const pins = splitPins(spec.pins, media)
  const fast = FASTH3.test(sampling.model)

  // ---- the reference model and exact frames
  if (references && (spec.first || spec.last)) {
    notes.push('On the reference model the first and last frames go in as guides at frame 0 and at the last frame, and as reference pictures too, so the words can name them: it has no first or last input.')
  }
  if (references && (spec.first || pins.pictures.some((pin) => pin.frame === 0))) {
    notes.push('Measured 2026-10-13: the reference model holds a frame-0 guide for that one frame, then takes its own framing. A shot that must open on a picture runs best on Frames; to carry on from a take, continue it (its last frames pinned at 0, beside the same take as a reference video: no jump, measured 2026-10-14).')
  }

  // ---- checkpoints and LoRAs
  if (fast) {
    const inputs: string[] = []
    if (spec.first) inputs.push('a first frame')
    if (spec.last) inputs.push('a last frame')
    if (spec.pins.length) inputs.push('pins')
    if (spec.audioPins.length) inputs.push('audio pins')
    if (spec.continueFrom) inputs.push('a continuation')
    if (references) inputs.push('reference inputs')
    if (inputs.length) notes.push(`FastH3 checkpoints are text-to-audio-video only according to their cards: ${inputs.join(', ')} may be ignored or weak (untested here).`)
  }
  const modelTask = taskOfName(sampling.model)
  if (modelTask && modelTask !== spec.task) notes.push(`The checkpoint "${shortName(sampling.model)}" is named for the ${modelTask === 'frames' ? 'first/last-frame' : 'reference'} model, but this shot runs on ${references ? 'References' : 'Frames'}.`)
  const fourStep = sampling.loras.filter((lora) => FOUR_STEP.test(lora.name))
  for (const lora of fourStep) notes.push(`"${shortName(lora.name)}" is a 4-step LoRA: 4 steps weaken speech and can blow out the audio, and a reference can end up barely applied (Comfy's docs find speech usable from 12 steps).`)
  notes.push(...loraWarnings(sampling.loras, loraFacts, { steps: sampling.steps, fewStep: fourStep.length > 0 || sampling.steps <= 8, mode: 'this shot' }))
  const talks = h3SpokenWords(spec.words) > 0 || spec.audios.some((audio) => audio.use === 'voice')
  if (!fourStep.length && talks && sampling.steps < 12) notes.push(`Speech and voice are the weakest part of a short run: Comfy's docs find them usable from 12 steps (this shot runs ${sampling.steps}).`)

  // ---- sparse attention
  const sparse = sampling.sparse
  if (sparse) {
    if (sparse.method === 'sla' && !/sla/i.test(sampling.model) && !sampling.loras.some((lora) => /sla/i.test(lora.name))) notes.push('SLA sparse attention is meant for SLA-trained weights (the Turbo-SLA LoRA); on other weights it is untested.')
    if (sparse.method === 'veda') {
      notes.push('Veda\'s sparse attention is measured by its vendor on RTX 4090s (1.8–2.8× end to end), but its node lists the 4090 path as ready, not verified: a take counts as sparse only when its run says the kernel ran.')
      if (!VEDA_CANVASES.has(`${spec.width}x${spec.height}`)) notes.push(`Veda's predictor was trained at 1344×768, 768×1344, 768×768 and 1024×768: ${spec.width}×${spec.height} uses the nearest tile plan, so compare it with dense attention.`)
    } else {
      const total = specTokens(spec, media).total
      if (total < sparse.minTokens) notes.push(`Sparse attention only acts on sequences over ${thousands(sparse.minTokens)} tokens; this shot's is about ${thousands(total)}, so it runs dense.`)
    }
  }

  // ---- what the inputs cost
  if (references) {
    for (const [index, video] of spec.videos.entries()) {
      if (video.tail) continue
      const facts = media(video.key)
      const whole = videoTokens(spec, video, facts)
      if (whole.tokens < 10_000) continue
      const tail = videoTokens(spec, { ...video, tail: { frames: 56, scale: 0.5 } }, facts)
      notes.push(`Reference video ${index + 1} goes in whole: its ${whole.frames} frames cost ${thousands(whole.tokens)} tokens at every step. A tail of 56 frames at half size would cost about ${thousands(tail.tokens)}.`)
    }
    if (sampling.refDetail === 'max') {
      for (const [index, picture] of spec.pictures.entries()) {
        const kept = pictureTokens(spec, 'max', media(picture.key))
        const scaled = pictureTokens(spec, 'match', media(picture.key))
        if (kept >= 2 * scaled) notes.push(`Reference picture ${index + 1} is kept at its own size ("max"): ${thousands(kept)} tokens, against ${thousands(scaled)} scaled to the canvas ("match").`)
      }
    }
    for (const [index, video] of spec.videos.entries()) {
      if (video.tail && tailOnGrid(video.tail.frames) !== video.tail.frames) notes.push(`Reference video ${index + 1}'s tail of ${video.tail.frames} frames is cut to H3's grid: ${tailOnGrid(video.tail.frames)} go in.`)
    }
    // a timbre reference is read from its first seconds, whatever its length
    for (const [index, audio] of spec.audios.entries()) {
      const seconds = media(audio.key)?.seconds
      if (audio.use === 'voice' && seconds !== undefined && seconds > VOICE_REFERENCE_SECONDS) notes.push(`Voice reference ${index + 1} is ${round1(seconds)} s: the runner trims a timbre reference to its first ${VOICE_REFERENCE_SECONDS} s, because longer ones cause lead-in mumble.`)
    }
  }

  // ---- sound that is not there, and frames cut to the grid
  for (const [index, pin] of spec.pins.entries()) {
    const facts = media(pin.key)
    if (pin.sound && facts?.kind === 'video' && facts.hasAudio === false) notes.push(`Clip pin ${index + 1} has no sound: it goes in without.`)
  }
  if (spec.continueFrom) {
    if (spec.continueFrom.sound && media(spec.continueFrom.key)?.hasAudio === false) notes.push('The take to continue has no sound: it goes in without.')
    if (tailOnGrid(spec.continueFrom.frames) !== spec.continueFrom.frames) notes.push(`The continuation's ${spec.continueFrom.frames} frames are cut to H3's grid: ${tailOnGrid(spec.continueFrom.frames)} go in.`)
  }

  // ---- control at a big canvas
  if ((spec.control || spec.layout) && spec.width * spec.height >= 1344 * 768) notes.push('A full-quality take with a control video or a blocking layout at 1344×768 has run out of GPU memory on a 24 GB card: lower the canvas or the steps if it does.')

  return notes
}

/**
 * The warnings for a spec: a length or canvas H3 was not trained on (allowed, but it may degrade or run out of memory), the
 * references a shot sends beyond what H3 holds, and the words' checks (speech over the budget, quoted speech, negatives, an empty
 * soundscape, retelling) from the shared `h3Warnings`.
 */
export function specWarnings(spec: H3Spec): string[] {
  const warnings: string[] = []
  const references = spec.task === 'references'
  const seconds = secondsOfFrames(spec.frames)
  const canvas = spec.width * spec.height

  if (spec.frames < LIMITS.trained.min || spec.frames > LIMITS.trained.max) {
    warnings.push(`Untrained length: ${spec.frames} frames (${round1(seconds)} s) is outside the ${LIMITS.trained.min} to ${LIMITS.trained.max} frames (4 to 15 s) H3 was trained on. It may degrade${spec.frames > LIMITS.trained.max ? ' or run out of memory' : ''}.`)
  }
  if (canvas > LIMITS.nativeArea) {
    warnings.push(`Untrained canvas: ${spec.width}×${spec.height} is ${thousands(canvas)} pixels, above the ${thousands(LIMITS.nativeArea)} (768×1344) H3 was trained on. It may degrade or run out of memory.`)
  }
  // the reference pictures a shot sends: its subjects and its exact first and last frames, which go in as reference pictures too
  if (references) {
    const sent = spec.pictures.length + (spec.first ? 1 : 0) + (spec.last ? 1 : 0)
    if (sent > 6) warnings.push(`This shot sends ${sent} reference pictures: H3 holds about six references per shot, and 8 pictures with long clips can come out as silent noise (#15738). Keep the ones the shot shows.`)
  }

  const raw = spec.words.raw !== null && spec.words.raw.trim() !== ''
  const continueFrom = spec.continueFrom ? { key: spec.continueFrom.key, audio: spec.continueFrom.sound } : null
  // `h3Warnings` counts speech against a clip of 4–15 s; a shot outside that gets its own budget
  const outside = seconds < H3_SECONDS.min || seconds > LIMITS.trained.max / H3_FPS
  const shared = h3Warnings({ seconds, continueFrom }, spec.words)
  warnings.push(...(outside ? shared.filter((text) => !text.startsWith('The lines say ')) : shared))
  if (outside && !raw) {
    const spoken = h3SpokenWords(spec.words)
    const budget = Math.max(0, Math.floor((seconds - (continueFrom ? 2 : 1) - 1) * H3_WORDS_PER_SECOND))
    if (spoken > budget) warnings.push(`The lines say ${spoken} words: a ${round1(seconds)} s shot holds about ${budget} (${H3_WORDS_PER_SECOND} a second, a quiet ${continueFrom ? 'two seconds at the start, where the take before replays,' : 'second at the start'} and one at the end). Cut words, or give a line to another shot.`)
  }

  if (!raw) {
    for (const [index, shot] of spec.words.shots.entries()) {
      if (index > 0 && shot.at >= seconds) warnings.push(`Shot ${index + 1} cuts in at ${shot.at} s, after the ${round1(seconds)} s shot ends: H3 gets a cut it cannot show.`)
    }
    if (!spec.words.shots.some((shot) => shot.text.trim())) warnings.push('The shot has no words: H3 makes up what happens.')
    // a tag names a reference picture; with the pool's names not known here, a blank picture name could be any
    if (references && spec.pictures.every((picture) => picture.name.trim())) {
      const names = new Set(spec.pictures.map((picture) => picture.name.trim().toLowerCase()))
      const texts = [spec.words.style, spec.words.soundscape, spec.words.music, spec.words.summary, ...spec.words.shots.map((shot) => shot.text)]
      const unknown = new Set(texts.flatMap(h3Tags).filter((tag) => !names.has(tag.toLowerCase())))
      for (const tag of unknown) warnings.push(`"{{${tag}}}" names no reference picture of this shot: it is written as plain text. Use the exact name of one of its pictures.`)
    }
  }
  return warnings
}
