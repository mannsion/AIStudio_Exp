import type { ActiveImageInference } from './config'
import type { EngineHelper } from '../engines/types'
import { planEdit, type ImageEditInput, type PlannedRun } from './plan'
import type { LoraEntry } from './loras'

type Size = { width: number; height: number }
type InstructionEdit = Extract<ImageEditInput, { mode: 'instruction' }>

/** The engine's first helper made for one purpose, or null. */
export function helperOf(engine: { helpers?: EngineHelper[] }, purpose: EngineHelper['purpose']): EngineHelper | null {
  return engine.helpers?.find((helper) => helper.purpose === purpose) ?? null
}

/**
 * An edit as an engine's helper does it: planned by `planEdit` with the helper's LoRA after the run's own, the helper's words
 * (then the extra words) as the instruction and its sampling (steps, cfg) where it gives them. `pictures` are names of
 * pictures already in the run's images; the run says which goes where: `image` the edit's own picture (the helper's first),
 * `reference` the second (null for a one-picture helper). A helper whose words still hold `{{…}}` slots (the angle tables) is
 * refused: this plans only the helpers that are written out whole.
 */
export type HelperEditInput = Omit<InstructionEdit, 'mode' | 'instruction'> & {
  seed: number; size?: Size; negative?: string
  helper: EngineHelper
  pictures: { source: string; mannequin?: string }
  extraWords?: string
}
export type HelperRun = PlannedRun & { image: string; reference: string | null }

export function planHelperEdit(inference: ActiveImageInference, input: HelperEditInput): HelperRun {
  const { helper, pictures, extraWords, ...edit } = input
  if (/\{\{[^}]*\}\}/.test(helper.words)) throw new Error(`${helper.label} needs its angle filled in; planHelperEdit takes helpers whose words are written out.`)
  const order = helper.pictures?.length ? helper.pictures : ['source' as const]
  const names = order.map((role) => {
    const name = pictures[role]
    if (!name) throw new Error(`${helper.label} needs the ${role} picture.`)
    return name
  })
  const words = [helper.words.trim(), extraWords?.trim()].filter(Boolean).join(' ')
  const run = planEdit(inference, { ...edit, mode: 'instruction', instruction: words })
  const loras = Array.isArray(run.parameters.loras) ? run.parameters.loras : []
  const own: LoraEntry[] = loras.some((entry) => entry.name === helper.lora.name) ? loras : [...loras, { name: helper.lora.name, strength: helper.lora.strength }]
  return {
    ...run,
    parameters: {
      ...run.parameters, loras: own,
      ...(helper.sampling?.steps != null ? { steps: helper.sampling.steps } : {}),
      ...(helper.sampling?.cfg != null ? { cfg: helper.sampling.cfg } : {}),
    },
    image: names[0], reference: names[1] ?? null,
  }
}
