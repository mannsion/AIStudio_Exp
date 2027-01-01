import { Link } from '@tanstack/react-router'
import { AgentSettingsEditor } from '~/components/agents/agent-settings-editor'
import { SettingsForm, useSettingsForm } from '~/components/settings/settings-form'
import { Button } from '~/components/ui/button'
import { applyDefaultModelToAll } from '~/lib/app-settings'
import { useCatalog } from '~/lib/catalog/context'
import { effectiveProvider } from '~/lib/providers'

function DefaultAiBanner() {
  const catalog = useCatalog()
  const { settings, save, status } = useSettingsForm()
  const defaultModel = settings.defaultModel ?? null
  const overriddenCount =
    Object.values(settings.agents).filter((item) => Boolean(item?.provider)).length +
    Object.values(settings.proxyAgents).filter((item) => Boolean(item?.provider)).length
  const providerLabel = defaultModel ? effectiveProvider(defaultModel.provider, catalog, settings)?.label ?? defaultModel.provider : ''

  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border bg-card px-4 py-3 text-small">
      <div className="min-w-0 text-muted-foreground">
        {defaultModel ? (
          <>
            Default AI: <span className="font-medium text-foreground">{providerLabel}</span> · <span className="font-mono text-foreground">{defaultModel.model}</span>
            {overriddenCount > 0 ? ` · ${overriddenCount} ${overriddenCount === 1 ? 'agent' : 'agents'} overridden` : ' · all agents follow default'}
            {' · '}
            <Link to="/settings/$section" params={{ section: 'providers' }} className="text-primary underline-offset-2 hover:underline">Change</Link>
          </>
        ) : (
          <>
            No default AI set.{' '}
            <Link to="/settings/$section" params={{ section: 'providers' }} className="text-primary underline-offset-2 hover:underline">Set one in AI Providers</Link>
            {' '}so agents inherit it automatically.
          </>
        )}
      </div>
      {defaultModel && overriddenCount > 0 ? (
        <Button type="button" variant="outline" size="sm" disabled={status === 'saving'} onClick={() => void save(applyDefaultModelToAll(settings))}>
          Reset all to default
        </Button>
      ) : null}
    </div>
  )
}

export function AgentsPage() {
  const catalog = useCatalog()
  return <SettingsForm title="Agents" description="Choose each agent's provider, model and tools. Model calls are routed through Conductor.">
    <DefaultAiBanner />
    <p className="text-small text-muted-foreground">What the agents are told is under Agent content in <Link to="/settings/$section" params={{ section: 'global' }} className="text-primary underline-offset-2 hover:underline">Global settings</Link>, and a workspace can change it in <Link to="/settings/$section" params={{ section: 'workspace' }} className="text-primary underline-offset-2 hover:underline">Workspace settings</Link>.</p>
    <AgentSettingsEditor profileIds={catalog.agentProfiles.map((profile) => profile.id)} proxyAgentIds={catalog.proxyAgents.map((agent) => agent.id)} />
  </SettingsForm>
}
