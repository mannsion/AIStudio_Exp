import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useNavigate, useSearch } from '@tanstack/react-router'
import { CheckCircle2, LoaderCircle, Puzzle, RefreshCw, TriangleAlert } from 'lucide-react'
import { useRef, useState } from 'react'
import { AgentSettingsEditor } from '~/components/agents/agent-settings-editor'
import { EngineLicense } from '~/components/engines/license-line'
import { SettingsForm } from '~/components/settings/settings-form'
import { SettingsPage } from '~/components/settings/settings-layout'
import { Button } from '~/components/ui/button'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { Switch } from '~/components/ui/switch'
import { useEngines } from '~/lib/catalog/context'
import { installPluginRequirements, pluginSetupQuery, pluginsSetupQuery, setPluginEnabled } from '~/lib/plugins/api'
import type { PluginModelGroup, PluginSetupIssue, PluginSetupStatus } from '~/lib/plugins/contracts'
import { cn } from '~/lib/utils'
import { pluginSetupHref } from '~/lib/plugins/routes'
import { restartRuntimeService } from '~/lib/setup/runtime-api'
import type { ControlService } from '../../../../../infrastructure/conductor/server/control/types'
import { getPluginManifest, pluginManifests } from '~/plugins/registry/manifests'
import { getPluginModule } from '~/plugins/registry/client'
import { StartupServiceList } from '~/components/startup/service-list'
import { ModelProgressRow } from '~/components/models-gate/model-progress'
import { ErrorLine } from '~/components/ui/alert'
import { errorMessage } from '~/lib/format'
import bootstrap from '../../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }

export function PluginsPage() {
  const search = useSearch({ from: '/settings/$section' })
  const navigate = useNavigate()
  const list = useQuery(pluginsSetupQuery)
  const selected = getPluginManifest(search.plugin ?? '') ?? pluginManifests[0]
  return <SettingsPage title="Plugins" description="A feature works as soon as it is turned on and nothing it needs is missing. When something is missing, it shows here first.">
    <div className="grid gap-5 lg:grid-cols-[15rem_minmax(0,1fr)]">
      <nav aria-label="Plugins" className="space-y-2">{pluginManifests.map((plugin) => {
        const state = list.data?.find((item) => item.id === plugin.id)
        const missing = state?.enabled ? state.issues.length : 0
        return <button key={plugin.id} type="button" aria-current={selected.id === plugin.id ? 'page' : undefined} onClick={() => void navigate({ href: pluginSetupHref(plugin.id) })}
          className={cn('flex w-full items-center gap-3 rounded-lg border p-3 text-left', selected.id === plugin.id ? 'border-primary bg-primary/5' : missing ? 'border-amber-500/60 bg-amber-500/5' : 'border-border bg-card')}>
          {missing ? <TriangleAlert className="size-4 shrink-0 text-amber-600 dark:text-amber-400" /> : <Puzzle className="size-4 shrink-0 text-muted-foreground" />}
          <span><span className="block text-ui font-medium">{plugin.label}</span>
            <span className={cn('text-small', missing ? 'font-medium text-amber-700 dark:text-amber-400' : 'text-muted-foreground')}>{!state ? 'Checking…' : !state.enabled ? 'Turned off' : missing ? `Needs ${missing === 1 ? 'one thing' : `${missing} things`}` : 'Ready'}</span></span>
        </button>
      })}{list.isError ? <ErrorLine variant="inline" message={errorMessage(list.error)} /> : null}</nav>
      <PluginConfiguration key={selected.id} id={selected.id} />
    </div>
  </SettingsPage>
}

/** One missing thing and its fix: a link elsewhere, or (`onHere`) a part of this page. */
function IssueRow({ issue, here, onHere }: { issue: PluginSetupIssue; here: string; onHere: () => void }) {
  return <li className="flex items-center justify-between gap-3 rounded-lg border border-amber-500/30 bg-card px-3 py-2.5">
    <div className="min-w-0"><p className="text-ui font-medium">{issue.label}</p><p className="text-small text-muted-foreground">{issue.message}</p></div>
    {issue.href === here ? <Button size="sm" className="shrink-0" onClick={onHere}>{issue.action}</Button> : <Button size="sm" className="shrink-0" asChild><Link to={issue.href}>{issue.action}</Link></Button>}
  </li>
}

/**
 * The engines a plugin's model groups bring in (its setup fetches their models), each with the licence it declares: the image and
 * video groups of Video are Qwen-Image 2.1 and MiniMax H3. Nothing shows when none of them declares a licence.
 */
function EnginesUsed({ groups }: { groups: readonly PluginModelGroup[] }) {
  const registry = useEngines()
  const engines = [...(groups.includes('image') ? registry.image : []), ...(groups.includes('video') ? registry.video : [])].filter((engine) => engine.license)
  if (!engines.length) return null
  return <section className="space-y-2 rounded-xl border border-border bg-card p-4">
    <h3 className="text-ui font-semibold">Engines it uses</h3>
    {engines.map((engine) => <EngineLicense key={engine.id} engineId={engine.id} variant="line" />)}
  </section>
}

function PluginConfiguration({ id }: { id: string }) {
  const manifest = getPluginManifest(id)!
  const PluginSettings = getPluginModule(id)?.Settings
  const queryClient = useQueryClient()
  const status = useQuery(pluginSetupQuery(id))
  const agents = useRef<HTMLDivElement>(null)
  const update = (value: PluginSetupStatus) => {
    queryClient.setQueryData(pluginSetupQuery(id).queryKey, value)
    void queryClient.invalidateQueries(pluginsSetupQuery)
  }
  const enabled = useMutation({ mutationFn: (value: boolean) => setPluginEnabled({ data: { id, enabled: value } }), onSuccess: update })
  const install = useMutation({ mutationFn: () => installPluginRequirements({ data: { id } }), onSuccess: update })
  // a running local service it uses restarts with its saved configuration, e.g. to apply a rebuilt image
  const [restarting, setRestarting] = useState<ControlService | null>(null)
  const restart = useMutation({ mutationFn: (service: string) => restartRuntimeService({ data: { ids: [service] } }), onSettled: () => void status.refetch() })
  const current = status.data
  const error = status.error ?? enabled.error ?? install.error ?? restart.error
  const here = pluginSetupHref(id)
  const missing = current?.enabled ? current.issues : []
  const notRunning = current?.configured && !current.ready ? current.runtime?.issues ?? [] : []
  // what the agents below fix, and what runtime setup fixes, is marked where it is fixed
  const agentsNeeded = missing.some((issue) => issue.href === here)
  const servicesNeeded = [...missing, ...notRunning].some((issue) => issue.href === '/settings/setup')
  const showAgents = () => agents.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  return <div className="min-w-0 space-y-5">
    <section className="space-y-3 rounded-xl border border-border bg-card p-4">
      <div className="flex items-center justify-between gap-4">
        <div><h2 className="font-serif text-heading">{manifest.label}</h2><p className="mt-1 text-small text-muted-foreground">{manifest.description}</p></div>
        {manifest.required ? <span className="shrink-0 text-small text-muted-foreground">Always on</span> : <Switch aria-label={`Turn ${manifest.label} on`} checked={current?.enabled ?? false} disabled={!current || enabled.isPending} onCheckedChange={(value) => enabled.mutate(value)} />}
      </div>
      {status.isPending ? <p role="status" className="flex items-center gap-2 text-small text-muted-foreground"><LoaderCircle className="size-4 animate-spin" />Checking…</p>
        : !current ? null
        : !current.enabled ? <p className="text-small text-muted-foreground">Turned off. Turn it on to use it.</p>
        : current.configured ? <p role="status" className="flex flex-wrap items-center gap-2 text-small text-emerald-700 dark:text-emerald-400"><CheckCircle2 className="size-4" />Ready to use.<Link to={manifest.basePath} className="text-primary underline">Open {manifest.label}</Link></p>
        : null}
      <ErrorLine variant="inline" message={error?.message} />
    </section>
    {missing.length ? <section role="alert" className="space-y-3 rounded-xl border-2 border-amber-500/60 bg-amber-500/10 p-4">
      <h3 className="flex items-center gap-2 text-ui font-semibold text-amber-800 dark:text-amber-300"><TriangleAlert className="size-4 shrink-0" />{manifest.label} can’t run yet. It needs {missing.length === 1 ? 'one thing' : `${missing.length} things`}:</h3>
      <ul className="space-y-2">{missing.map((issue) => <IssueRow key={issue.id} issue={issue} here={here} onHere={showAgents} />)}</ul>
    </section> : null}
    {current?.enabled && PluginSettings ? <PluginSettings /> : null}
    {current?.enabled && current.requiredAgents.length ? <div ref={agents} className={cn('scroll-mt-4 rounded-xl', agentsNeeded && 'ring-2 ring-amber-500/60 ring-offset-2 ring-offset-background')}>
      <SettingsForm title="Agents" description="The provider and model each of its agents runs on. Keys and sign-ins stay in this machine's private secrets."><AgentSettingsEditor profileIds={current.requiredAgents} proxyAgentIds={current.requiredProxyAgents} /></SettingsForm>
    </div> : null}
    {current?.enabled ? <section className={cn('space-y-3 rounded-xl border bg-card p-4', servicesNeeded ? 'border-amber-500/60' : 'border-border')}>
      <h3 className="text-ui font-semibold">Services it uses</h3>
      <p className="text-small text-muted-foreground">{current.requiredServices.map((service) => bootstrap.services.find((item) => item.id === service)?.label ?? service).join(', ') || 'None beyond AIStudio itself.'}</p>
      {notRunning.length ? <div className="space-y-2"><p className="text-small font-medium text-amber-700 dark:text-amber-400">Not ready yet; {manifest.label} still opens:</p><ul className="space-y-2">{notRunning.map((issue) => <IssueRow key={issue.id} issue={issue} here={here} onHere={showAgents} />)}</ul></div> : null}
      {current.runtime ? <StartupServiceList services={current.runtime.services} onRestart={setRestarting} restarting={restart.isPending ? restart.variables ?? null : null} /> : null}
      <ConfirmDialog open={restarting !== null} onOpenChange={(open) => { if (!open) setRestarting(null) }} title={`Restart ${restarting?.label ?? 'the service'}?`}
        description="It stops and starts again with its saved configuration (and the current image). Work that uses it waits until it is back."
        confirmLabel="Restart" onConfirm={async () => { if (restarting) await restart.mutateAsync(restarting.id) }} />
      {current.runtime?.models.length ? <ul className="divide-y divide-border">{current.runtime.models.map((model) => <li key={model.key} className="py-2"><ModelProgressRow model={model} /></li>)}</ul> : null}
      <div className="flex flex-wrap items-center gap-2">
        {current.configured ? <Button variant={notRunning.length ? 'default' : 'outline'} disabled={install.isPending} onClick={() => install.mutate()}>{install.isPending ? <LoaderCircle className="size-4 animate-spin" /> : <RefreshCw className="size-4" />}{notRunning.length ? 'Prepare services and models' : 'Check services and models'}</Button> : null}
        <Button variant="outline" disabled={status.isFetching} onClick={() => void status.refetch()}>Refresh</Button>
        <Link to="/settings/$section" params={{ section: 'setup' }} className="text-small text-primary underline">Runtime connections and compute devices</Link>
      </div>
    </section> : null}
    {current?.enabled ? <EnginesUsed groups={current.requiredModelGroups} /> : null}
  </div>
}
