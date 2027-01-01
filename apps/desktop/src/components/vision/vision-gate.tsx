import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useRouterState } from '@tanstack/react-router'
import { LoaderCircle } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { GateHold } from '~/components/startup/boot-cover'
import { StartupScreen } from '~/components/startup/startup-screen'
import { Button } from '~/components/ui/button'
import { retryVisionBoot, visionBootQuery } from '~/lib/vision/api'
import { formatBytes } from '~/lib/utils'
import type { VisionBoot } from '~/lib/vision/types'
import { Progress } from '~/components/ui/progress'
import { ErrorLine } from '~/components/ui/alert'

/**
 * The app opens once vision is ready (or off on this machine): the models are fetched through Weightroom, then the vision
 * service converts and warms them up. The server runs the sequence and announces every step (`vision.boot`); nothing here
 * polls. Once passed it stays passed for this session, and a failure never hides the setup page (where vision can be turned
 * off), so the gate always says what it waits for.
 */
export function VisionGate({ children }: { children: ReactNode }) {
  const boot = useQuery(visionBootQuery)
  const [passed, setPassed] = useState(false)
  const setup = useRouterState({ select: (state) => state.location.pathname.startsWith('/settings/setup') })
  // A query that cannot be answered never locks the app out; the picture steps keep working without vision.
  const ok = passed || setup || boot.isError || (boot.isSuccess && (boot.data.state === 'off' || boot.data.state === 'ready'))
  if (ok && !passed && !setup) setPassed(true)
  if (ok) return <>{children}</>
  if (!boot.data) return <GateHold />
  return <VisionBootScreen boot={boot.data} />
}

function VisionBootScreen({ boot }: { boot: VisionBoot }) {
  const queryClient = useQueryClient()
  const [retrying, setRetrying] = useState(false)
  const retry = async () => {
    setRetrying(true)
    try { queryClient.setQueryData(visionBootQuery.queryKey, await retryVisionBoot()) }
    catch { /* the next vision.boot event or a retry shows the state */ }
    finally { setRetrying(false) }
  }
  if (boot.state === 'failed') {
    return <StartupScreen title="Vision could not start" description="AIStudio reads where things are in every picture, and it could not get that ready.">
      <div className="max-w-xl space-y-4">
        <ErrorLine variant="inline" message={boot.error} />
        <div className="flex flex-wrap items-center gap-4">
          <Button type="button" className="h-11 px-5 text-base" disabled={retrying} aria-label="Retry getting vision ready" onClick={() => void retry()}>{retrying ? <LoaderCircle className="size-4 animate-spin" /> : null}Retry</Button>
          <a href="/settings/setup" className="text-base text-primary underline underline-offset-4">Turn vision off in setup</a>
        </div>
      </div>
    </StartupScreen>
  }
  const downloading = boot.state === 'downloading'
  const progress = boot.state === 'downloading' ? boot.progress : boot.state === 'preparing' ? boot.progress : null
  const fraction = !progress ? null : 'bytesDone' in progress
    ? progress.bytesTotal ? Math.min(1, progress.bytesDone / progress.bytesTotal) : null
    : progress.total ? Math.min(1, progress.done / progress.total) : null
  const count = !progress ? '' : 'bytesDone' in progress
    ? progress.bytesTotal ? `${formatBytes(progress.bytesDone)} of ${formatBytes(progress.bytesTotal)}` : formatBytes(progress.bytesDone)
    : `${Math.min(progress.done + 1, progress.total)} of ${progress.total}`
  return <StartupScreen title={downloading ? 'Getting the vision models' : 'Preparing vision'}
    description={boot.state === 'downloading' || boot.state === 'preparing' ? boot.detail : 'Checking the vision service'}>
    <div className="max-w-xl space-y-3" role="status">
      <Progress fraction={fraction} size="md" label="Getting vision ready" />
      {count ? <p className="text-small text-muted-foreground">{count}</p> : null}
      <p className="text-small text-muted-foreground">{downloading ? 'The models download once, through the model library.' : 'The first start converts the models; later starts are quick.'}</p>
      <a href="/settings/setup" className="text-small text-primary underline underline-offset-4">Turn vision off in setup</a>
    </div>
  </StartupScreen>
}
