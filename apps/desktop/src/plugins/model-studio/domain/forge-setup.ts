import type { ImageInferenceConfig } from '~/lib/image-inference/config'
import {
  AGENT_SETUP_FIELDS, agentUseOf, builtInOn, onlyFields, pinnedLevels, type PictureSetup, resolveSetup, type SetupFieldId, type SetupLevel, type SetupLevelRef,
  setupOfAgentUse,
} from '~/lib/picture-setup'
import type { ForgeSetup } from '../contracts/types'
import { FORGE_ENGINE } from './library'

/**
 * The picture setup of a LoRA Forge session as one level of the shared setup chain: Qwen-Image 2.1, the one engine Forge runs,
 * under the workspace's picture levels for it, of which it takes the model and the agent fields (an empty model is the
 * workspace's, else the engine's default). Its steps, size and sampler are its own (a line's defaults are copied into a session
 * when it is made), and the rack holds its LoRAs.
 */

/** What a session takes from the levels above it. */
const INHERITED: readonly SetupFieldId[] = ['model', ...AGENT_SETUP_FIELDS]

/** The fields a session's /config shows: its model, steps and size, the model's card and the prompting words (the rack is not the engine's LoRA chain, so the LoRA fields are not shown). */
export const FORGE_SETUP_HIDDEN: readonly SetupFieldId[] = ['engine', 'preset', 'loras', 'vae', 'clipSkip', 'refine', 'face', 'edit', 'params', 'loraCards', 'loraPolicy']

/** "1024x1024" (also "1024 x 1024", "1024*1024") as a size, else null. */
export function parseSetupSize(text: string | null): { width: number; height: number } | null {
  const found = text ? /^\s*(\d{2,5})\s*[x×*]\s*(\d{2,5})\s*$/i.exec(text) : null
  return found ? { width: Number(found[1]), height: Number(found[2]) } : null
}

/** The session's own level: what it sets. */
export function forgeOwnSetup(setup: ForgeSetup): PictureSetup | null {
  const size = parseSetupSize(setup.size)
  const own: PictureSetup = {
    ...setup.model ? { model: setup.model } : {}, ...setup.steps !== null ? { steps: setup.steps } : {}, ...size ? { size } : {}, ...setupOfAgentUse(setup.agent),
  }
  return Object.keys(own).length ? own : null
}

/** The session's chain: the workspace's levels for the engine (only what a session inherits), then its own level as `here`. */
export function forgeSetupLevels(setup: ForgeSetup, workspace: readonly SetupLevel[], here: SetupLevelRef): SetupLevel[] {
  return [...onlyFields(pinnedLevels(workspace, FORGE_ENGINE), INHERITED), { ref: here, set: forgeOwnSetup(setup) }]
}

/**
 * What the session stores of its level as the setup editor left it: its sampler stays, and a size it holds as other text (an
 * aspect) stays while the editor's size is still none.
 */
export function forgeSetupOf(own: PictureSetup | null, previous: ForgeSetup): ForgeSetup {
  const agent = agentUseOf(own)
  const before = parseSetupSize(previous.size)
  const size = own?.size ?? null
  const same = (before?.width ?? null) === (size?.width ?? null) && (before?.height ?? null) === (size?.height ?? null)
  const { agent: _previousAgent, ...rest } = previous
  return { ...rest, model: own?.model ?? '', steps: own?.steps ?? null, size: same ? previous.size : size ? `${size.width}x${size.height}` : null, ...agent ? { agent } : {} }
}

const HERE: SetupLevelRef = { kind: 'session', id: 'forge-session', label: 'this session' }

/**
 * The session's setup as the engine's configuration: its model (or the one it inherits), its steps and agent fields. The rack's
 * LoRAs are not in it: the forge runtime applies them, so the engine's own LoRA chain stays empty.
 */
export function forgeInferenceConfig(setup: ForgeSetup, workspace: readonly SetupLevel[] = []): ImageInferenceConfig {
  const { values } = resolveSetup(forgeSetupLevels(setup, workspace, HERE), builtInOn(FORGE_ENGINE))
  return {
    engine: FORGE_ENGINE, model: values.model, loras: [], vae: '', clipSkip: null, steps: setup.steps, edit: { use: 'generation' },
    agent: { modelCard: values.modelCard, loraCards: values.loraCards, cardPrompting: values.cardPrompting, loraPolicy: values.loraPolicy },
  }
}
