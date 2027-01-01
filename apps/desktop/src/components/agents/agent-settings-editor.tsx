import { ModelPicker, ProviderSelect } from '~/components/model-picker'
import { EffortSelect, ModelFacts, SpeedSelect, useModelTuning } from '~/components/agents/tuning-fields'
import { useSettingsForm } from '~/components/settings/settings-form'
import { SettingsGroup, SettingsRow } from '~/components/settings/settings-layout'
import { Button } from '~/components/ui/button'
import { Switch } from '~/components/ui/switch'
import { getProxyToolset, getToolset, type AgentProfileInfo, type ToolsetInfo } from '~/lib/agents/catalog'
import { useCatalog } from '~/lib/catalog/context'
import type { AgentModelSetting, AgentSettings } from '~/lib/app-settings'
import { effectiveProvider, effectiveProviderSettings } from '~/lib/providers'
import { pluginForAgent } from '~/plugins/registry/manifests'

/** Shared profile/model/tool editor; the enclosing SettingsForm owns saved values and drafts. */
export function AgentSettingsEditor({ profileIds, proxyAgentIds }: { profileIds: readonly string[]; proxyAgentIds: readonly string[] }) {
  const catalog = useCatalog()
  return <>
    {catalog.agentProfiles.filter((profile) => profileIds.includes(profile.id)).map((profile) => <ProfileGroup key={profile.id} profile={profile} />)}
    <ProxyAgentGroups ids={proxyAgentIds} />
  </>
}

function ModelRows({ id, value, onChange, tuning = false }: { id: string; value: AgentModelSetting; onChange: (next: AgentModelSetting) => void; tuning?: boolean }) {
  const catalog = useCatalog()
  const { settings } = useSettingsForm()
  const defaultModel = settings.defaultModel ?? null
  const usingDefault = Boolean(defaultModel?.provider && defaultModel.model && !value.provider)
  const effectiveProviderId = usingDefault ? defaultModel!.provider : value.provider
  const effectiveModelId = usingDefault ? defaultModel!.model : value.model
  const defaultProviderLabel = defaultModel ? effectiveProvider(defaultModel.provider, catalog, settings)?.label ?? defaultModel.provider : ''
  const info = useModelTuning(effectiveProviderId, effectiveModelId)
  return (
    <>
      <SettingsRow label="Provider" htmlFor={`${id}-provider`}>
        <div className="flex items-center gap-2">
          <ProviderSelect
            id={`${id}-provider`}
            value={value.provider}
            emptyLabel={defaultModel ? `Default · ${defaultProviderLabel}` : '(none)'}
            enabled={(provider) => Boolean(effectiveProviderSettings(provider, settings)?.enabled)}
            containerClassName="min-w-0 flex-1"
            onChange={(provider) => onChange({ provider, model: '' })}
          />
          {defaultModel && value.provider ? (
            <Button type="button" variant="outline" size="sm" className="shrink-0" onClick={() => onChange({ provider: '', model: '' })}>
              Use default
            </Button>
          ) : null}
        </div>
      </SettingsRow>
      <SettingsRow label="Model">
        {value.provider
          ? <ModelPicker provider={value.provider} model={value.model} onChange={(model) => onChange({ ...value, model })} />
          : usingDefault
            ? <p className="font-mono text-small text-muted-foreground">Using default · {defaultModel!.model}</p>
            : <p className="text-small text-muted-foreground">Choose a provider and model.</p>}
      </SettingsRow>
      {tuning && info ? <SettingsRow label="Model facts"><ModelFacts info={info} /></SettingsRow> : null}
      {tuning && info?.thinks ? <SettingsRow label="Think" htmlFor={`${id}-effort`}>
        <EffortSelect id={`${id}-effort`} info={info} value={value.effort} onChange={(effort) => onChange({ ...value, effort })} />
      </SettingsRow> : null}
      {tuning && info?.speeds.length ? <SettingsRow label="Speed" htmlFor={`${id}-speed`}>
        <SpeedSelect id={`${id}-speed`} info={info} value={value.speed} onChange={(speed) => onChange({ ...value, speed })} />
      </SettingsRow> : null}
    </>
  )
}

/** One toolset's switch: fixed on for required toolsets, otherwise the user's choice (`on` is the default). */
function ToolsetRow({ id, owner, toolset, required, on, onChange }: {
  id: string
  owner: string
  toolset: ToolsetInfo | undefined
  required?: boolean
  on: boolean
  onChange?: (value: boolean) => void
}) {
  const label = toolset?.label ?? id
  return (
    <SettingsRow label={label} htmlFor={required ? undefined : id} description={required ? `${toolset?.description ?? ''} Always on for this agent.` : toolset?.description}>
      <div className="flex justify-end">
        {required
          ? <Switch aria-label={`${label} for ${owner}`} checked disabled />
          : <Switch id={id} aria-label={`${label} for ${owner}`} checked={on} onCheckedChange={onChange} />}
      </div>
    </SettingsRow>
  )
}

function ProfileGroup({ profile }: { profile: AgentProfileInfo }) {
  const catalog = useCatalog()
  const owner = pluginForAgent(profile.id, profile.subject)
  const { settings, update } = useSettingsForm()
  const entry: AgentSettings = settings.agents[profile.id] ?? { provider: '', model: '', toolsets: {} }
  const set = (patch: Partial<AgentSettings>) => update((prev) => ({ ...prev, agents: { ...prev.agents, [profile.id]: { ...entry, ...patch } } }))
  return (
    <SettingsGroup title={profile.name} description={owner ? `${owner.label} agent.` : undefined}>
      <ModelRows id={profile.id} value={entry} onChange={(next) => set(next)} tuning />
      {profile.required.map((id) => <ToolsetRow key={id} id={`${profile.id}-${id}`} owner={profile.name} toolset={getToolset(id, catalog)} required on />)}
      {profile.optional.map((item) => (
        <ToolsetRow key={item.id} id={`${profile.id}-${item.id}`} owner={profile.name} toolset={getToolset(item.id, catalog)} on={entry.toolsets[item.id] ?? item.on}
          onChange={(value) => set({ toolsets: { ...entry.toolsets, [item.id]: value } })} />
      ))}
    </SettingsGroup>
  )
}

/** Agents that run inside the AI proxy; app agents reach them through their tools (e.g. Research). */
function ProxyAgentGroups({ ids }: { ids: readonly string[] }) {
  const catalog = useCatalog()
  const { settings, update } = useSettingsForm()
  return (
    <>
      {catalog.proxyAgents.filter((agent) => ids.includes(agent.id)).map((agent) => {
        const entry: AgentSettings = settings.proxyAgents[agent.id] ?? { provider: '', model: '', toolsets: {} }
        const set = (patch: Partial<AgentSettings>) => update((prev) => ({ ...prev, proxyAgents: { ...prev.proxyAgents, [agent.id]: { ...entry, ...patch } } }))
        return (
          <SettingsGroup key={agent.id} title={`Proxy agent · ${agent.name}`} description={agent.description}>
            <ModelRows id={`proxy-${agent.id}`} value={entry} onChange={(next) => set(next)} />
            {agent.optional.map((item) => (
              <ToolsetRow key={item.id} id={`proxy-${agent.id}-${item.id}`} owner={`the ${agent.name.toLowerCase()} agent`} toolset={getProxyToolset(item.id, catalog)} on={entry.toolsets[item.id] ?? item.on}
                onChange={(value) => set({ toolsets: { ...entry.toolsets, [item.id]: value } })} />
            ))}
          </SettingsGroup>
        )
      })}
    </>
  )
}
