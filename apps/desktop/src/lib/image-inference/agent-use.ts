import type { ImageAgentUse, ImageInferenceConfig } from './config'

/**
 * How an image agent uses the model and LoRA cards and the LoRAs its picture setup gives it (`ImageAgentUse`). The engine guide,
 * the run planning and every LoRA tool read these, so one answer and one wording serve all of them. Absent fields are the
 * defaults: full cards, LoRAs free (the agent chooses them).
 */

export type CardForm = 'full' | 'short' | 'off'
export type LoraPolicy = 'free' | 'keep' | 'none'

/** How much of a model's or LoRA's page the agent reads: all of it, a short form, or none (its page is not fetched). */
export function cardFormOf(form: CardForm | undefined): CardForm {
  return form ?? 'full'
}

/** The LoRA policy in effect: `free` (the agent chooses), `keep` (the user fixed the LoRAs in /config) or `none` (no LoRAs at all). */
export function loraPolicyOf(agent: ImageAgentUse | null | undefined): LoraPolicy {
  // the user's stack stays unless /config hands the agent the choice
  return agent?.loraPolicy ?? 'keep'
}

/** The user's own words on how to prompt the model from its card, trimmed; '' for none. */
export function cardPromptingOf(agent: ImageAgentUse | null | undefined): string {
  return agent?.cardPrompting?.trim() ?? ''
}

/**
 * Why a change to the LoRAs is refused, or null when the agent may make it. `what` names the tool or argument that would
 * make the change, in plain words ("add_base_lora"). The same sentences everywhere, so an agent hears one wording.
 */
export function loraPolicyProblem(agent: ImageAgentUse | null | undefined, what: string): string | null {
  const policy = loraPolicyOf(agent)
  if (policy === 'keep') return `Nothing changed: the user fixed the LoRAs in /config, so ${what} cannot change them. Improve the image through the prompt instead.`
  if (policy === 'none') return `Nothing changed: the user turned LoRAs off in /config, so ${what} cannot add or change them. Images are made without LoRAs.`
  return null
}

/**
 * The configuration a run is made from: under `none` every LoRA is dropped, the generation's and the edits' stacks alike,
 * whatever the setup holds. Any other policy leaves the configuration as it is.
 */
export function applyLoraPolicy(config: ImageInferenceConfig): ImageInferenceConfig {
  if (loraPolicyOf(config.agent) !== 'none') return config
  return { ...config, loras: [], edit: config.edit.use === 'engine' ? { ...config.edit, loras: [] } : config.edit }
}
