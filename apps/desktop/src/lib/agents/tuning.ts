/**
 * How an agent's model runs besides which model it is: its think level and its speed.
 *
 * Think levels are pi-ai's (`off` … `max`, least to most); each model takes only some of them, named in its provider's own
 * words (`thinkingLevelMap`: gpt-6-astra runs low to max, Grok 4.3 off to high, `off` is OpenAI's "none"). The levels come from
 * pi-ai's model catalog for the provider (`server/agents/tuning.ts`); a model the catalog does not know takes low, medium and
 * high when its provider's `reasoningModelPattern` says it thinks. Speed is a provider's service tier (`serviceTiers` in
 * app/catalog: OpenAI's flex and priority). Set per agent in Settings › Agents and per session in the agent header's Session
 * model dialog; unset, a turn thinks at `app/policies` `agents.turnReasoning` (the nearest level the model has) at the standard speed.
 */
import { AGENT_EFFORTS, AGENT_SPEEDS, type AgentEffort, type AgentSpeed } from '../../../../../infrastructure/conductor/contracts/agents'

export { AGENT_EFFORTS, AGENT_SPEEDS, type AgentEffort, type AgentSpeed }
export type AgentTuning = { effort?: AgentEffort; speed?: AgentSpeed }

export const EFFORT_LABELS: Record<AgentEffort, string> = { off: 'Off', minimal: 'Minimal', low: 'Low', medium: 'Medium', high: 'High', xhigh: 'Extra high', max: 'Max' }
export const EFFORT_HINTS: Record<AgentEffort, string> = {
  off: 'No thinking: fastest, cheapest',
  minimal: 'A glance before answering',
  low: 'Quick thinking',
  medium: 'Balanced',
  high: 'Thorough: slower, more tokens',
  xhigh: 'Very thorough: much slower',
  max: 'Everything it has: slowest, most tokens',
}
export const SPEED_LABELS: Record<AgentSpeed, string> = { flex: 'Flex', priority: 'Priority' }
export const SPEED_HINTS: Record<AgentSpeed, string> = { flex: 'Slower and cheaper; may queue', priority: 'Faster; costs more' }

/** Levels assumed for a thinking model the catalog does not know. */
export const UNKNOWN_MODEL_LEVELS: readonly AgentEffort[] = ['low', 'medium', 'high']

/** What a provider's model can be told, as `getModelTuning` reports it. */
export type ModelTuningInfo = {
  /** the model thinks and takes a level */
  thinks: boolean
  /** its levels, least to most, and each one's name at the provider (absent: the same word) */
  levels: AgentEffort[]
  names: Partial<Record<AgentEffort, string>>
  /** the catalog knows this model (else the levels are assumed) */
  known: boolean
  /** the level a turn uses when none is set: the policy's, moved to the nearest the model has */
  defaultEffort: AgentEffort | null
  speeds: AgentSpeed[]
  contextWindow: number | null
  maxOutput: number | null
  /** Effective per-model concurrent request limit when reported by `/v1/models` metadata (or live gateway pool size). */
  maxParallel?: number | null
  vision?: boolean | null
  tools?: boolean | null
  aliases?: string[]
  group?: string | null
}

/**
 * The level a model runs for a request: the request itself when the model has it, else the nearest above it, else the
 * nearest below it (pi-ai's `clampThinkingLevel`), null when the model takes none.
 */
export function clampEffort(levels: readonly AgentEffort[], wanted: AgentEffort): AgentEffort | null {
  if (!levels.length) return null
  if (levels.includes(wanted)) return wanted
  const at = AGENT_EFFORTS.indexOf(wanted)
  for (let index = at + 1; index < AGENT_EFFORTS.length; index++) if (levels.includes(AGENT_EFFORTS[index]!)) return AGENT_EFFORTS[index]!
  for (let index = at - 1; index >= 0; index--) if (levels.includes(AGENT_EFFORTS[index]!)) return AGENT_EFFORTS[index]!
  return levels[0]!
}

/** pi-ai's supported levels for a catalog model (`getSupportedThinkingLevels`): every level its map does not mark null, `xhigh` and `max` only when the map names them. */
export function catalogLevels(model: { reasoning: boolean; thinkingLevelMap?: Partial<Record<string, string | null>> }): AgentEffort[] {
  if (!model.reasoning) return []
  return AGENT_EFFORTS.filter((level) => {
    const mapped = model.thinkingLevelMap?.[level]
    if (mapped === null) return false
    return level === 'xhigh' || level === 'max' ? mapped !== undefined : true
  })
}
