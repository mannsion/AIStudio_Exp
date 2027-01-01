import { useState } from 'react'
import { ArrowLeft, ArrowLeftRight, ArrowRight, Cpu, LoaderCircle, RefreshCw } from 'lucide-react'
import { ModelCacheFields } from '~/components/model-library/model-cache-fields'
import { ServiceConnectionFields } from '~/components/services/service-connection-fields'
import { StartupScreen } from '~/components/startup/startup-screen'
import { StartupServiceList } from '~/components/startup/service-list'
import { WeightroomStartupAction } from './weightroom-startup-action'
import { RuntimeInstallationAction } from './runtime-installation-action'
import { Button } from '~/components/ui/button'
import { useRuntimeSetup } from '~/hooks/use-runtime-setup'
import { describeCpu } from '~/lib/setup/cpu'
import { mergeRuntimeConnectionDraft, runtimeConnections, runtimeSteps, stepAvailable, type RuntimeDraft, type RuntimeStep } from '~/lib/setup/runtime-draft'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import type { ControlService } from '../../../../../infrastructure/conductor/server/control/types'
import { ErrorLine } from '~/components/ui/alert'

const labels: Record<RuntimeStep, string> = { weightroom: 'Model library', services: 'Services & GPUs', verify: 'Start & verify' }
const primary = 'h-11 px-5 text-base disabled:bg-muted disabled:text-muted-foreground disabled:opacity-100'

export function RuntimeSetupWizard({ embedded = false }: { embedded?: boolean }) {
  const setup = useRuntimeSetup()
  const [restarting, setRestarting] = useState<ControlService | null>(null)
  const status = setup.status.data
  const draft = setup.draft?.value
  const step = setup.step
  const credential = (id: string) => ({ value: setup.credential(id).value, cleared: setup.credential(id).clear, onChange: (value: string) => setup.changeCredential(id, { value }), onClearedChange: (clear: boolean) => setup.changeCredential(id, { clear, ...(clear ? { value: '' } : {}) }) })
  const patch = (value: Partial<RuntimeDraft>) => setup.update((current) => ({ ...current, ...value,
    ...(value.connections ? { connections: Object.fromEntries(Object.entries(value.connections).map(([id, connection]) => [id, mergeRuntimeConnectionDraft(current.connections[id] ?? connection, connection)])) } : {}),
  }))
  const connections = draft && status ? runtimeConnections(draft, status.services) : {}
  const services = status?.services.map((service) => ({ ...service, connection: connections[service.id] ?? service.connection })) ?? []
  // required GPU services, then optional ones that can be turned off (the video engine: off, video runs on the image engine)
  const compute = services.filter((service) => service.hardware && (status?.requiredServices.includes(service.id) || service.allowedModes.includes('disabled')))
  const required = status?.services.flatMap((service) => status.requiredServices.includes(service.id) && service.readiness ? [service.readiness] : []) ?? []
  const navigate = (next: RuntimeStep) => { if (status && stepAvailable(next, status.stage) && !setup.busy) setup.setStep(next) }
  const body = <div className="space-y-6">
    {status && step ? <nav className="grid gap-2 sm:grid-cols-3" aria-label="Runtime setup steps">{runtimeSteps.map((item, index) => <Button key={item} className="h-auto min-h-12 justify-start whitespace-normal px-3 py-3 text-left text-base" variant={step === item ? 'secondary' : 'outline'} aria-current={step === item ? 'step' : undefined} disabled={setup.busy || !stepAvailable(item, status.stage)} onClick={() => navigate(item)}><span className="flex size-7 shrink-0 items-center justify-center rounded-full border border-border">{index + 1}</span>{labels[item]}</Button>)}</nav> : null}
    <ErrorLine variant="banner" message={setup.error} onRetry={() => void setup.status.refetch()} retryLabel="Refresh setup status" />
    {setup.draft?.conflict ? <div role="alert" className="space-y-3 rounded-xl border border-border bg-muted/30 p-4"><p className="text-base leading-relaxed">{setup.draft.conflict}</p><Button className="h-11 text-base" variant="outline" onClick={setup.reload}>Reload saved configuration</Button></div> : null}
    {!status || !draft || !step ? !setup.error ? <p role="status" className="flex items-center gap-2 text-base text-muted-foreground"><LoaderCircle className="size-4 animate-spin" />Reading runtime configuration…</p> : null : <>
      {step === 'weightroom' ? <section className="space-y-6">
        <div><h2 className="font-sans text-xl font-semibold">Choose the model library</h2><p className="mt-2 text-base leading-relaxed text-muted-foreground">Weightroom stores and downloads models for the local services. Confirm its location before configuring services.</p></div>
        <div className="rounded-xl border border-border bg-card p-5"><ModelCacheFields status={status.weightroom} home={draft.home} onHomeChange={(home) => patch({ home })} hf={credential('hf')} civitai={credential('civitai')} disabled={setup.busy} /></div>
        <WeightroomStartupAction startup={setup.weightroom} disabled={setup.busy || !setup.status.isSuccess || setup.missingCredentials.length > 0 || !draft.home.trim() || Boolean(setup.draft?.conflict)} canContinue={stepAvailable('services', status.stage)} onContinue={() => navigate('services')} />
      </section> : null}
      {step === 'services' ? <section className="space-y-6">
        <div><h2 className="font-sans text-xl font-semibold">Choose the compute devices</h2><p className="mt-2 text-base leading-relaxed text-muted-foreground">Required local services need their own valid device assignments. Language models are AI providers, configured in Settings.</p></div>
        <section className="space-y-3 rounded-xl border border-border bg-card p-5"><h3 className="flex items-center gap-2 font-sans text-lg font-semibold"><Cpu className="size-5" />Available compute devices</h3><p className="text-base leading-relaxed text-muted-foreground">{setup.gpus.data?.progress?.message ?? setup.gpus.data?.inventory?.message ?? (setup.gpus.isPending ? 'Reading local compute devices…' : `${setup.gpus.data?.inventory?.devices.length ?? 0} NVIDIA GPUs detected.`)}</p>{setup.gpus.data?.cpu ? <p className="text-base leading-relaxed text-muted-foreground">{describeCpu(setup.gpus.data.cpu)}{setup.gpus.data.cpu.capable ? '' : ` · cannot run services on the CPU: ${setup.gpus.data.cpu.reason ?? 'it lacks AVX2 or FMA'}`}</p> : null}<p className="text-sm leading-relaxed text-muted-foreground">Exclusive assignments cannot share a GPU. Applying a changed assignment restarts the affected service.</p>{setup.gpus.error || setup.discover.error ? <p role="alert" className="text-base text-destructive">{setup.gpus.error?.message ?? setup.discover.error?.message}</p> : null}<Button className="h-11 text-base" variant="outline" disabled={setup.discover.isPending || Boolean(setup.gpus.data?.progress)} onClick={() => setup.discover.mutate()}><RefreshCw className="size-4" />{setup.gpus.data?.inventory?.state === 'image-required' ? 'Prepare GPU discovery' : 'Refresh devices'}</Button></section>
        <div className="grid items-stretch gap-5 lg:grid-cols-2">
          {compute.map((service) => <section key={service.id} className="space-y-5 rounded-xl border border-border bg-card p-5"><h3 className="font-sans text-lg font-semibold">{service.label}</h3><ServiceConnectionFields service={service} services={services} inventory={setup.gpus.data?.inventory ?? null} cpu={setup.gpus.data?.cpu ?? null} value={connections[service.id]} onChange={(value) => patch({ connections: { ...draft.connections, [service.id]: value } })} credential={{ ...credential(`service:${service.id}`), stored: service.hasCredential }} disabled={setup.busy} /></section>)}
        </div>
        {setup.swapPair ? <section className="flex flex-wrap items-center gap-3 rounded-xl border border-border bg-card p-5"><p className="min-w-0 flex-1 text-base leading-relaxed text-muted-foreground">Exchange the GPUs of {setup.swapPair.map((id) => services.find((service) => service.id === id)?.label ?? id).join(' and ')}. Both restart.</p><Button className="h-11 text-base" variant="outline" disabled={setup.busy || Boolean(setup.draft?.conflict) || setup.pendingConfiguration} onClick={() => setup.swap.mutate()}>{setup.swap.isPending ? <LoaderCircle className="size-4 animate-spin" /> : <ArrowLeftRight className="size-4" />}Swap GPUs</Button></section> : null}
        <Button className={primary} disabled={setup.busy || Boolean(setup.draft?.conflict)} onClick={() => setup.services.mutate()}>{setup.services.isPending ? <LoaderCircle className="size-4 animate-spin" /> : null}Save services and continue<ArrowRight className="size-4" /></Button>
      </section> : null}
      {step === 'verify' ? <section className="space-y-6">
        <div><h2 className="font-sans text-xl font-semibold">Start and verify the services</h2><p className="mt-2 text-base leading-relaxed text-muted-foreground">Conductor starts the required local services and checks that each one answers.</p></div>
        {setup.pendingConfiguration ? <p role="alert" className="rounded-lg border border-border bg-muted/30 p-4 text-base">There are unsaved library or service changes. Return to that step and save or reload the configuration before continuing.</p> : null}
        <section className="space-y-3"><h3 className="font-sans text-lg font-semibold">Required services</h3><StartupServiceList services={required} onRestart={setRestarting} restarting={setup.restart.isPending ? setup.restart.variables ?? null : null} /><ErrorLine variant="inline" message={setup.restart.error?.message} /></section>
        <ConfirmDialog open={restarting !== null} onOpenChange={(open) => { if (!open) setRestarting(null) }} title={`Restart ${restarting?.label ?? 'the service'}?`}
          description="It stops and starts again with its saved configuration (and the current image). Work that uses it waits until it is back."
          confirmLabel="Restart" onConfirm={async () => { if (restarting) await setup.restart.mutateAsync(restarting.id) }} />
        <RuntimeInstallationAction installation={setup.installation} disabled={setup.busy || !setup.status.isSuccess || setup.pendingConfiguration} ready={status.ready} />
      </section> : null}
      {step === 'verify' && status.issues.length ? <section aria-label="Configuration requirements" className="space-y-2 rounded-xl border border-border bg-muted/20 p-4">{status.issues.map((issue) => <p key={issue.id} className="text-base leading-relaxed"><span className="font-medium">{issue.label}: </span>{issue.message}</p>)}</section> : null}
      {step !== 'weightroom' || setup.pendingConfiguration ? <footer className="flex flex-wrap items-center gap-3 border-t border-border pt-4">{step !== 'weightroom' ? <Button className="h-11 text-base" variant="outline" disabled={setup.busy} onClick={() => navigate(runtimeSteps[runtimeSteps.indexOf(step) - 1])}><ArrowLeft className="size-4" />Back</Button> : null}{setup.pendingConfiguration ? <Button className="h-11 text-base" variant="ghost" disabled={setup.busy} onClick={setup.reload}>Discard unsaved configuration</Button> : null}</footer> : null}
    </>}
  </div>
  return embedded ? <div className="w-full space-y-6"><header><h1 className="font-sans text-2xl font-semibold">Runtime setup</h1><p className="mt-2 text-base text-muted-foreground">Manage the model library, services and compute assignments.</p></header>{body}</div> : <StartupScreen title="Set up the runtime" description="Prepare the model library and required services here. The app opens after the complete runtime passes verification.">{body}</StartupScreen>
}
