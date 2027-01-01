import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { RotateCw } from 'lucide-react'
import type { ReactNode } from 'react'
import { Button } from '~/components/ui/button'
import { startupStatusQuery } from '~/lib/startup/api'
import { StartupScreen } from './startup-screen'
import { StartupServiceList } from './service-list'
import { GateHold } from '~/components/startup/boot-cover'
import { ErrorLine } from '~/components/ui/alert'
import { LoadingLine } from '~/components/ui/empty-state'
import { errorMessage } from '~/lib/format'

/** The Compose-owned foundation is observed independently of Conductor and the app's settings. */
export function StartupBootstrapGate({ children }: { children: ReactNode }) {
  const status = useQuery(startupStatusQuery)
  const services = status.data.foundation
  // Once the foundation was ready it stays passed; only the first answer is awaited.
  const [passed, setPassed] = useState(false)
  const ready = passed || (status.isSuccess && status.data.ready)
  if (ready && !passed) setPassed(true)

  if (ready) return <>{children}</>
  if (!status.isFetched) return <GateHold />
  return <StartupScreen title="Starting AIStudio" description="The launcher starts the gateway and Conductor. Their health is checked here before the settings open.">
    {!status.isFetched ? <LoadingLine what="foundation services" /> : null}
    {status.isError ? <ErrorLine variant="banner" message={errorMessage(status.error)} /> : null}
    {services.length ? <StartupServiceList services={services} /> : null}
    <Button variant="outline" onClick={() => void status.refetch()}><RotateCw className="size-3.5" />Check again</Button>
  </StartupScreen>
}
