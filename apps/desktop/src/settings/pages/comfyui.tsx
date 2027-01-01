import { Link } from '@tanstack/react-router'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { LoaderCircle, RotateCw } from 'lucide-react'
import { useEffect, useState } from 'react'
import { SettingsPage, SettingsGroup, SettingsRow } from '~/components/settings/settings-layout'
import { ServiceOptionFields } from '~/components/services/service-option-fields'
import { serviceStateLabel } from '~/components/startup/service-list'
import { Button } from '~/components/ui/button'
import { configureSetupService, setupStateQuery } from '~/lib/setup/api'
import { restartRuntimeService } from '~/lib/setup/runtime-api'
import { ErrorLine } from '~/components/ui/alert'
import { errorMessage } from '~/lib/format'

const SERVICE = 'comfyui'

export function ComfyPage() {
  const queryClient = useQueryClient()
  const setup = useQuery(setupStateQuery)
  const service = setup.data?.services.find((item) => item.id === SERVICE)
  const saved = service?.connection.configuration
  const [draft, setDraft] = useState<Record<string, string> | null>(null)
  const dirty = Boolean(draft && saved && JSON.stringify(draft) !== JSON.stringify(saved))
  // A saved change made elsewhere replaces an untouched draft.
  useEffect(() => { if (!dirty) setDraft(saved ?? null) }, [saved, dirty])
  const apply = useMutation({
    mutationFn: async () => {
      if (!service || !setup.data) throw new Error('ComfyUI settings are not loaded yet.')
      if (dirty && draft) queryClient.setQueryData(setupStateQuery.queryKey, await configureSetupService({ data: { service: SERVICE, connection: { ...service.connection, configuration: draft }, revision: setup.data.revision } }))
      await restartRuntimeService({ data: { ids: [SERVICE] } })
    },
    onSettled: () => queryClient.invalidateQueries({ queryKey: setupStateQuery.queryKey }),
  })
  const device = service?.connection.device
  const readiness = service?.readiness
  const local = service?.connection.mode === 'local'

  return <SettingsPage title="ComfyUI" description="The local image engine is managed by Conductor.">
    <SettingsGroup title="Service" description="ComfyUI stays local and reads models from the local Weightroom library.">
      <SettingsRow label="Status" description={readiness?.detail}><span className="text-small">{readiness ? serviceStateLabel(readiness.state) : setup.isPending ? 'Checking…' : 'Unknown'}</span></SettingsRow>
      <SettingsRow label="Compute device"><span className="font-mono text-small">{device?.kind === 'nvidia' ? device.id : device?.kind === 'cpu' ? 'CPU' : 'Choose a device in setup'}</span></SettingsRow>
      <SettingsRow label="Connection and device"><Link to="/settings/$section" params={{ section: 'setup' }} className="text-small text-primary underline">Open setup and services</Link></SettingsRow>
    </SettingsGroup>
    <SettingsGroup title="Performance" description="ComfyUI's optional speed-ups. They can change image quality slightly; compare a fixed seed before and after. Applying restarts ComfyUI and interrupts a running generation.">
      <div className="space-y-4 px-4 py-4">
        {draft ? <ServiceOptionFields serviceId={SERVICE} configuration={draft} onChange={setDraft} disabled={apply.isPending || !local} /> : <p className="text-small text-muted-foreground">{setup.error ? setup.error.message : 'Reading ComfyUI settings…'}</p>}
        {apply.isError ? <ErrorLine variant="inline" message={errorMessage(apply.error)} /> : null}
        <div className="flex flex-wrap gap-2">
          <Button disabled={!service || !local || apply.isPending} onClick={() => apply.mutate()}>{apply.isPending ? <LoaderCircle className="size-4 animate-spin" /> : <RotateCw className="size-4" />}{dirty ? 'Save and restart ComfyUI' : 'Restart ComfyUI'}</Button>
          {dirty ? <Button variant="outline" disabled={apply.isPending} onClick={() => setDraft(saved ?? null)}>Discard</Button> : null}
        </div>
      </div>
    </SettingsGroup>
  </SettingsPage>
}
