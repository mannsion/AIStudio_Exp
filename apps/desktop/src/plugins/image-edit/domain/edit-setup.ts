import type { ImageInferenceConfig } from '~/lib/image-inference/config'
import { treeLabel } from '~/lib/image-inference/loras'
import {
  AGENT_SETUP_FIELDS, agentUseOf, builtInOn, onlyFields, pinnedLevels, type PictureSetup, resolveSetup, type SetupFieldId, type SetupLevel, type SetupLevelRef,
  setupOfAgentUse,
} from '~/lib/picture-setup'
import type { EditSetup } from '../contracts/types'

/**
 * The picture setup of an Image Edit place (a Bulk board, a Detail session) as one level of the shared setup chain. Its engine is
 * Qwen-Image 2.1, the one engine Image Edit runs; above it are the workspace's picture levels for that engine, of which it takes
 * the model and the agent fields (its LoRA tree is its own). An empty model inherits: the workspace's for the engine, else the
 * engine's own default.
 */
export const EDIT_ENGINE = 'qwen-image'

/** What an edit place takes from the levels above it. */
const INHERITED: readonly SetupFieldId[] = ['model', ...AGENT_SETUP_FIELDS]

/** The fields an edit place's /config shows: its model, its LoRA tree and the agent fields. */
export const EDIT_SETUP_HIDDEN: readonly SetupFieldId[] = ['engine', 'preset', 'vae', 'clipSkip', 'steps', 'size', 'refine', 'face', 'edit', 'params']

/** The place's own level: what it sets. */
export function editOwnSetup(setup: EditSetup): PictureSetup | null {
  const own: PictureSetup = {
    ...setup.model ? { model: setup.model } : {}, ...setup.loras.length ? { loras: structuredClone(setup.loras), ...setup.loraStrengthFollows ? { loraStrengthFollows: true } : {} } : {}, ...setupOfAgentUse(setup.agent),
  }
  return Object.keys(own).length ? own : null
}

/** The place's chain: the workspace's levels for the engine (only what the place inherits), then its own level as `here`. */
export function editSetupLevels(setup: EditSetup, workspace: readonly SetupLevel[], here: SetupLevelRef): SetupLevel[] {
  return [...onlyFields(pinnedLevels(workspace, EDIT_ENGINE), INHERITED), { ref: here, set: editOwnSetup(setup) }]
}

/** What the place stores of its level as the setup editor left it. */
export function editSetupOf(own: PictureSetup | null): EditSetup {
  const agent = agentUseOf(own)
  return { model: own?.model ?? '', loras: own?.loras ?? [], ...own?.loras?.length ? { loraStrengthFollows: true } : {}, ...agent ? { agent } : {} }
}

const HERE: SetupLevelRef = { kind: 'session', id: 'edit-place', label: 'this place' }

/** The place's setup as the engine's configuration: edits run on the generation choice (its model and LoRA tree) with its agent fields. */
export function editInferenceConfig(setup: EditSetup, workspace: readonly SetupLevel[] = []): ImageInferenceConfig {
  const { values } = resolveSetup(editSetupLevels(setup, workspace, HERE), builtInOn(EDIT_ENGINE))
  return {
    engine: EDIT_ENGINE, model: values.model, loras: values.loras, loraStrengthFollows: true, vae: '', clipSkip: null, steps: null, edit: { use: 'generation' },
    agent: { modelCard: values.modelCard, loraCards: values.loraCards, cardPrompting: values.cardPrompting, loraPolicy: values.loraPolicy },
  }
}

/** A setup in words for the agent: the model it runs (said to be the workspace's when it inherits one) and its LoRAs. */
export function editSetupWords(setup: EditSetup, config: ImageInferenceConfig): string {
  const model = config.model ? `model ${config.model.split('/').pop()}${setup.model ? '' : ' (the workspace\'s)'}` : 'the engine\'s default model'
  return `${model}, ${setup.loras.length ? treeLabel(setup.loras) : 'no LoRAs'}`
}
