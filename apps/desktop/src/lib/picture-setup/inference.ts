import type { ImageAgentUse, ImageInferenceConfig } from '~/lib/image-inference/config'
import { SETUP_BUILT_IN } from './fields'
import type { PictureSetup, PictureSetupValues, SetupFieldId } from './types'

/** The agent fields of a setup: how the agent reads the model's and the LoRAs' cards, the user's words on prompting, the LoRA policy. */
export const AGENT_SETUP_FIELDS: readonly SetupFieldId[] = ['modelCard', 'loraCards', 'cardPrompting', 'loraPolicy']

/** A resolved setup as the image runs and the agents' guides take it (`ImageInferenceConfig`). */
export function inferenceConfigOf(values: PictureSetupValues): ImageInferenceConfig {
  return {
    engine: values.engine, model: values.model, loras: values.loras, ...values.loraStrengthFollows ? { loraStrengthFollows: true } : {}, vae: values.vae, textEncoder: values.textEncoder, clipSkip: values.clipSkip, steps: values.steps,
    sampler: values.sampler, scheduler: values.scheduler, cfg: values.cfg, negative: values.negative,
    refine: values.refine, face: values.face, edit: values.edit,
    agent: { modelCard: values.modelCard, loraCards: values.loraCards, cardPrompting: values.cardPrompting, loraPolicy: values.loraPolicy },
    ...(Object.keys(values.params).length ? { params: Object.fromEntries(Object.entries(values.params).filter((entry): entry is [string, string | number | boolean] => ['string', 'number', 'boolean'].includes(typeof entry[1]))) } : {}),
  }
}

/** An `ImageInferenceConfig` (a saved profile setup, an older place's own) as a level's setup: every field it holds. */
export function setupOfInferenceConfig(config: ImageInferenceConfig): PictureSetup {
  return {
    engine: config.engine, model: config.model, loras: config.loras, ...config.loraStrengthFollows ? { loraStrengthFollows: true } : {}, vae: config.vae, textEncoder: config.textEncoder ?? '', clipSkip: config.clipSkip, steps: config.steps,
    ...config.sampler !== undefined ? { sampler: config.sampler } : {}, ...config.scheduler !== undefined ? { scheduler: config.scheduler } : {},
    ...config.cfg !== undefined ? { cfg: config.cfg } : {}, ...config.negative !== undefined ? { negative: config.negative } : {},
    ...config.refine !== undefined ? { refine: config.refine } : {}, ...config.face !== undefined ? { face: config.face } : {}, edit: config.edit,
    ...setupOfAgentUse(config.agent),
  }
}

/** The agent fields a level sets, as a place that stores its own setup keeps them (`ImageAgentUse`); undefined when it sets none. */
export function agentUseOf(set: PictureSetup | null | undefined): ImageAgentUse | undefined {
  const agent: ImageAgentUse = {}
  if (set?.modelCard !== undefined) agent.modelCard = set.modelCard
  if (set?.loraCards !== undefined) agent.loraCards = set.loraCards
  if (set?.cardPrompting !== undefined) agent.cardPrompting = set.cardPrompting
  if (set?.loraPolicy !== undefined) agent.loraPolicy = set.loraPolicy
  return Object.keys(agent).length ? agent : undefined
}

/** A stored `ImageAgentUse` as the fields of a level (only those it sets). */
export function setupOfAgentUse(agent: ImageAgentUse | undefined): PictureSetup {
  return {
    ...agent?.modelCard ? { modelCard: agent.modelCard } : {}, ...agent?.loraCards ? { loraCards: agent.loraCards } : {},
    ...agent?.cardPrompting ? { cardPrompting: agent.cardPrompting } : {}, ...agent?.loraPolicy ? { loraPolicy: agent.loraPolicy } : {},
  }
}

/** The built-in setup on an engine. */
export const builtInOn = (engine: string): PictureSetupValues => ({ ...structuredClone(SETUP_BUILT_IN), engine })
