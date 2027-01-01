import { CircleCheck, CirclePause, LoaderCircle, RotateCw, TriangleAlert } from 'lucide-react'
import { Button } from '~/components/ui/button'
import type { ControlService } from '../../../../../infrastructure/conductor/server/control/types'

export function serviceStateLabel(state: ControlService['state']) {
  const labels: Record<ControlService['state'], string> = { healthy: 'Ready', 'model-loading': 'Loading model', unavailable: 'Unavailable', 'needs-configuration': 'Needs setup', disabled: 'Disabled', unhealthy: 'Needs attention', missing: 'Not started', stopped: 'Stopped', starting: 'Starting' }
  return labels[state]
}

/** Running states a restart applies to (Conductor restarts only local managed services). */
const RESTARTABLE = new Set<ControlService['state']>(['healthy', 'unhealthy', 'model-loading', 'starting'])

/** `onRestart`: offer to restart a running local service (with its saved configuration), e.g. to apply a rebuilt image. */
export function StartupServiceList({ services, onRestart, restarting = null }: { services: ControlService[]; onRestart?: (service: ControlService) => void; restarting?: string | null }) {
  return <ul className="divide-y divide-border overflow-hidden rounded-lg border border-border bg-card">
    {services.map((service) => <li key={service.id} className="flex items-start gap-3 p-4">
      {service.state === 'healthy' ? <CircleCheck className="mt-0.5 size-4 shrink-0 text-primary" /> : service.state === 'starting' || service.state === 'model-loading' ? <LoaderCircle className="mt-0.5 size-4 shrink-0 animate-spin text-primary" /> : service.state === 'unhealthy' || service.state === 'needs-configuration' ? <TriangleAlert className="mt-0.5 size-4 shrink-0 text-destructive" /> : <CirclePause className="mt-0.5 size-4 shrink-0 text-muted-foreground" />}
      <div className="min-w-0 flex-1"><p className="text-base font-medium">{service.label}</p><p className="mt-1 text-sm leading-relaxed text-muted-foreground">{service.detail}</p>
        {service.imageCurrent === false ? <p className="mt-1 text-sm leading-relaxed text-primary">Its image was rebuilt since it started. Restart it to apply the new image.</p> : null}</div>
      <span className="shrink-0 text-sm font-medium text-muted-foreground">{serviceStateLabel(service.state)}</span>
      {onRestart && service.mode === 'local' && RESTARTABLE.has(service.state)
        ? <Button size="sm" variant={service.imageCurrent === false ? 'secondary' : 'ghost'} disabled={restarting !== null} onClick={() => onRestart(service)}>
            {restarting === service.id ? <LoaderCircle className="size-3.5 animate-spin" /> : <RotateCw className="size-3.5" />}Restart
          </Button>
        : null}
    </li>)}
  </ul>
}
