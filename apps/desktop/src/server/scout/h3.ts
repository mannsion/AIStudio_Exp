import type { ModelSampling } from '../../../../../infrastructure/weightroom/packages/core/src/sampling'
import type { H3Task } from '~/lib/video/types'

/**
 * What MiniMax H3's files say of themselves in their names and pages: the task a checkpoint was made for, how its weights are stored,
 * what a LoRA's page recommends (strength, steps, flow shift), and the short notes a page's words earn. Shared by the model scout (its
 * results and warnings) and Video › Scripts' engine options, so the pickers and the agent read a file the same way. Pure.
 */

/** A letter or digit cannot sit next to the keyword: file names join words with "_" and "-". */
const word = (pattern: string) => new RegExp(`(?<![a-z0-9])(?:${pattern})(?![a-z0-9])`, 'i')

const FRAMES = word('fl2va|fl2v|flf2v|i2v|fasth3|fast[\\s_-]*h3|first[\\s_-]*(?:and[\\s_-]*)?last[\\s_-]*frames?')
const REFERENCES = word('ref2va|ref2v|reference[\\s_-]*to[\\s_-]*video')

/** The task a checkpoint's name or page says it was made for: frames (FL2VA, FastH3), references (Ref2VA), else null (it says none, or both). */
export function checkpointTask(text: string): H3Task | null {
  const frames = FRAMES.test(text)
  const references = REFERENCES.test(text)
  return frames === references ? null : frames ? 'frames' : 'references'
}

const FORMATS: readonly (readonly [string, RegExp])[] = [
  ['int8_convrot', word('int8[\\s_-]*convrot')],
  ['nvfp4', word('nvfp4')],
  ['w4a8', word('w4a8')],
  ['w6a8', word('w6a8')],
  ['w8a8', word('w8a8')],
  ['fp8_scaled', word('fp8[\\s_-]*scaled')],
  ['int8', word('int8')],
  ['fp8', word('fp8|f8')],
  ['gguf', /\.gguf$|(?<![a-z0-9])gguf(?![a-z0-9])|(?<![a-z0-9])q[2-8]_(?:0|1|k(?:_[sml])?)(?![a-z0-9])/i],
  ['bf16', word('bf16')],
  ['fp16', word('fp16|f16')],
  ['fp32', word('fp32|f32')],
]

/** How a file's weights are stored, from its name (`int8_convrot`, `fp8_scaled`, `w6a8`, `gguf`, `bf16`…); null when the name says nothing. */
export function weightFormat(name: string): string | null {
  return FORMATS.find(([, pattern]) => pattern.test(name))?.[0] ?? null
}

// ---- what a LoRA's page recommends ---------------------------------------------------------------

/** A LoRA's recommended strength, steps and video flow shift, each null when nothing says (or its pages disagree). */
export type LoraRecipe = { strength: number | null; steps: number | null; shift: number | null }

const NUMBER = '(\\d+(?:\\.\\d+)?)'
const STRENGTH = [new RegExp(`(?:strength|weight)(?:\\s*(?:of|at|to|around|=|:))?\\s*${NUMBER}`, 'gi')]
const STEPS = [
  new RegExp('(?<![a-z0-9.])(\\d{1,3})[\\s_-]*(?:steps?|nfe)(?![a-z])', 'gi'),
  new RegExp('(?<![a-z0-9])(?:steps?|nfe)\\s*[:=]\\s*(\\d{1,3})(?![0-9a-z])', 'gi'),
]
const SHIFT = [
  new RegExp(`shift(?:[\\s_-]*video)?\\s*(?:of|at|to|around|=|:)?\\s*${NUMBER}`, 'gi'),
  new RegExp(`${NUMBER}\\s*/\\s*\\d+(?:\\.\\d+)?\\s*shift`, 'gi'),
]

/** The one number the text gives for something; none when it gives none or several (a page about many files must not pick one for them all). */
function only(text: string, patterns: readonly RegExp[], accept: (value: number) => boolean): number | null {
  const values = new Set<number>()
  for (const pattern of patterns) {
    for (const match of text.matchAll(pattern)) {
      const value = Number(match[1])
      if (Number.isFinite(value) && accept(value)) values.add(value)
    }
  }
  return values.size === 1 ? [...values][0] : null
}

/** "audio shift 3" names the audio flow's shift, not the video's. */
const withoutAudioShift = (text: string) => text
  .replace(/audio[\s_-]*shift[^0-9\n]{0,12}\d+(?:\.\d+)?/gi, ' ')
  .replace(/shift[\s_-]*audio[^0-9\n]{0,12}\d+(?:\.\d+)?/gi, ' ')

const wholeSteps = (value: number) => Number.isInteger(value) && value >= 1 && value <= 100

/**
 * What a LoRA's Weightroom page recommends: the strength (the sampling recipe's fixed LoRA strength, the model assistant's reading,
 * else the one strength the page states), the steps (a step count in its file name, a distilling LoRA's recipe, else the one the page
 * states) and the video flow shift (the one the page states). `text` is the page's words; `name` and `title` are the file and the
 * record, whose names often carry the steps ("8step").
 */
export function loraRecipe(input: {
  name: string
  title: string
  text: string
  /** Weightroom's resolved sampling recipe for the model */
  sampling?: Pick<ModelSampling, 'steps' | 'loraStrength' | 'leads'> | null
  /** the model assistant's recommended strength */
  recommended?: number | null
}): LoraRecipe {
  const hint = `${input.name.split('/').pop() ?? input.name} ${input.title}`
  const leading = Boolean(input.sampling?.leads) || input.sampling?.loraStrength != null
  const strength = input.sampling?.loraStrength ?? input.recommended ?? only(input.text, STRENGTH, (value) => value > 0 && value <= 3)
  const named = only(hint, STEPS, wholeSteps)
  const recipe: number | null = leading ? input.sampling?.steps ?? null : null
  const steps = named ?? recipe ?? only(input.text, STEPS, wholeSteps)
  const shift = only(withoutAudioShift(`${hint}\n${input.text}`), SHIFT, (value) => value >= 0.01 && value <= 100)
  return { strength: strength ?? null, steps, shift }
}

// ---- notes a page's words earn ---------------------------------------------------------------------

const TURBO = word('turbo|distill(?:ed)?|lightx2v|fasth3|[48][\\s_-]*step')
const PRUNED = word('pruned')
const FULL = word('(?:full|unpruned)[\\s_-]*(?:model|weights|checkpoint|precision|bf16)')

/**
 * What a page's (or a file name's) own words say about the checkpoint or task a file was made for, as short notes to weigh, never a
 * refusal: which task a checkpoint serves, whether a LoRA was made for the pruned or the full build, a turbo or few-step file, and a
 * family Weightroom could not confirm. `role` is `model` or `lora`; `engine` is the engine's name for the last note.
 */
export function pageNotes(role: string | null, words: string, familyKnown: boolean, engine: string): string[] {
  const notes: string[] = []
  const frames = FRAMES.test(words)
  const references = REFERENCES.test(words)
  if (role === 'model') {
    if (frames && !references) notes.push('This checkpoint serves the frames task (FL2VA: a shot that starts or ends on a picture); a shot made from references alone (Ref2VA) needs the other checkpoint.')
    else if (references && !frames) notes.push('This checkpoint serves the references task (Ref2VA: a shot made from reference pictures alone); a shot with first or last pictures (FL2VA) needs the other checkpoint.')
    if (TURBO.test(words)) notes.push('It reads as a distilled or few-step checkpoint: run it at its own few steps and without a turbo LoRA on top.')
    return notes
  }
  if (role !== 'lora') return notes
  if (frames && !references) notes.push('The page says it was made for FL2VA: it is meant for shots with first or last pictures and may do little on a references-only (Ref2VA) shot.')
  else if (references && !frames) notes.push('The page says it was made for Ref2VA: it is meant for shots made from references and may do little on a shot with first or last pictures (FL2VA).')
  if (PRUNED.test(words) && !FULL.test(words)) notes.push('The page says it was made for the pruned checkpoint, which is what the INT8, fp8 and bf16 files of Comfy-Org are.')
  else if (FULL.test(words) && !PRUNED.test(words)) notes.push('The page says it was made for the full checkpoint; the usual files are the pruned ones (the full build has AdaLN tensors the pruned build lacks), so check the result before relying on it.')
  if (TURBO.test(words)) notes.push('It reads as a turbo or few-step LoRA: use it with its few steps, and never on top of a turbo checkpoint or another turbo LoRA.')
  if (!familyKnown) notes.push(`Weightroom could not match its base model to ${engine}; it is not confirmed to load.`)
  return notes
}
