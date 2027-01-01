import { useQuery } from '@tanstack/react-query'
import { useEffect, useState, type ReactNode } from 'react'
import { setupStateQuery } from '~/lib/setup/api'
import type { SetupStatus } from '../../../../../infrastructure/conductor/contracts/setup-status'
import { RuntimeSetupWizard } from './runtime-setup-wizard'
import { GateHold } from '~/components/startup/boot-cover'

/** How long a completed setup's services may take to come back (ComfyUI loads its models) before the wizard shows. */
const RESUME_MS = 120_000
const RESUMING_STATES: ReadonlySet<string> = new Set(['missing', 'stopped', 'starting', 'model-loading', 'healthy'])

/** A completed setup whose required services are only coming back (after a restart), none failed. */
function resuming(status: SetupStatus): boolean {
  return status.complete && status.services.filter((service) => status.requiredServices.includes(service.id))
    .every((service) => !service.readiness || RESUMING_STATES.has(service.readiness.state))
}

/** No normal app route mounts until current server-verified runtime readiness succeeds. */
export function RuntimeSetupGate({ children }: { children: ReactNode }) {
  // `setup.state` and service events refresh it (SETUP_READS); nothing polls.
  const setup = useQuery(setupStateQuery)
  // Once the runtime was ready it stays passed for this session; Settings › Setup handles later changes.
  const [passed, setPassed] = useState(false)
  const [resumeOver, setResumeOver] = useState(false)
  useEffect(() => { const timer = setTimeout(() => setResumeOver(true), RESUME_MS); return () => clearTimeout(timer) }, [])
  const ready = passed || (setup.isSuccess && setup.data.ready)
  if (ready && !passed) setPassed(true)
  if (ready) return <>{children}</>
  if (setup.isPending) return <GateHold />
  // Services resuming keep the boot cover rather than showing setup from its first step; a failure shows the wizard.
  if (setup.isSuccess && resuming(setup.data) && !resumeOver) return <GateHold />
  return <RuntimeSetupWizard />
}
