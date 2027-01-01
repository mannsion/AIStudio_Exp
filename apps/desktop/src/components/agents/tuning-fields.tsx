import { useQuery } from '@tanstack/react-query'
import { Select } from '~/components/ui/select'
import { modelTuningQuery } from '~/lib/agents/api'
import { EFFORT_HINTS, EFFORT_LABELS, SPEED_HINTS, SPEED_LABELS, type AgentEffort, type AgentSpeed, type ModelTuningInfo } from '~/lib/agents/tuning'
import { formatContextLength } from '~/lib/openai-chat'

/** What the provider's model can be told (levels, speeds, limits); undefined while it loads or with no model chosen. */
export function useModelTuning(provider: string, model: string): ModelTuningInfo | undefined {
  return useQuery(modelTuningQuery(provider, model)).data
}

const levelText = (info: ModelTuningInfo, level: AgentEffort) =>
  `${EFFORT_LABELS[level]}${info.names[level] ? ` (${info.names[level]})` : ''} · ${EFFORT_HINTS[level]}`

/** The model's own think levels, least to most; empty is the default (the policy's level, fitted to the model). */
export function EffortSelect({ id, info, value, onChange, disabled }: { id?: string; info: ModelTuningInfo; value: AgentEffort | undefined; onChange: (value: AgentEffort | undefined) => void; disabled?: boolean }) {
  const kept = value && !info.levels.includes(value) ? value : null
  return <Select id={id} aria-label="Think level" value={value ?? ''} disabled={disabled} onChange={(event) => onChange((event.target.value || undefined) as AgentEffort | undefined)}>
    <option value="">{info.defaultEffort ? `Default · ${EFFORT_LABELS[info.defaultEffort]}` : 'Model default'}</option>
    {info.levels.map((level) => <option key={level} value={level}>{levelText(info, level)}</option>)}
    {kept ? <option value={kept}>{EFFORT_LABELS[kept]} · not on this model, runs as the nearest</option> : null}
  </Select>
}

/** The provider's speeds; empty is its standard tier. */
export function SpeedSelect({ id, info, value, onChange, disabled }: { id?: string; info: ModelTuningInfo; value: AgentSpeed | undefined; onChange: (value: AgentSpeed | undefined) => void; disabled?: boolean }) {
  return <Select id={id} aria-label="Speed" value={value ?? ''} disabled={disabled} onChange={(event) => onChange((event.target.value || undefined) as AgentSpeed | undefined)}>
    <option value="">Standard</option>
    {info.speeds.map((speed) => <option key={speed} value={speed}>{SPEED_LABELS[speed]} · {SPEED_HINTS[speed]}</option>)}
  </Select>
}

/** One line of facts about the model: context/output limits, concurrency, capabilities, think levels, and llama-swap metadata. */
export function ModelFacts({ info }: { info: ModelTuningInfo }) {
  const facts = [
    info.contextWindow ? `${formatContextLength(info.contextWindow)} context` : null,
    info.maxOutput ? `${formatContextLength(info.maxOutput)} output` : null,
    info.maxParallel ? (info.maxParallel === 1 ? '1 at a time' : `${info.maxParallel} concurrent`) : null,
    info.vision === true ? 'Vision' : null,
    info.tools === true ? 'Tools' : info.tools === false ? 'No tools' : null,
    info.thinks ? `${info.levels.length} think levels${info.known ? '' : ' (assumed: not in the catalog)'}` : 'Does not think',
    info.group ? `group: ${info.group}` : null,
    info.aliases?.length ? `aliases: ${info.aliases.join(', ')}` : null,
  ].filter(Boolean)
  return <p className="text-small text-muted-foreground">{facts.join(' · ')}</p>
}
