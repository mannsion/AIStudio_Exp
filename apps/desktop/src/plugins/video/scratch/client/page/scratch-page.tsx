import { useQuery } from '@tanstack/react-query'
import { ArrowLeft, Check } from 'lucide-react'
import { memo } from 'react'
import { useAgentBusy } from '~/components/agent-chat/agent-panel'
import { useBitSettings } from '~/components/bit'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { LoadingLine } from '~/components/ui/empty-state'
import { errorMessage } from '~/lib/format'
import { PluginLink } from '~/lib/plugins/host/context'
import { SCRATCH_HOME } from '~/plugins/video/contracts/paths'
import { VIDEO_PROFILE } from '../agent/scratch-session'
import { scratchViewQuery } from '../api'
import { ScratchBit } from '../bit/scratch-bit'
import { useScratchStage } from '../bit/use-scratch-stage'
import { RowDetails } from '../rows/row-details'
import { RowsView } from '../rows/rows-view'
import { ScratchProvider, useScratchActions, useScratchData } from '../state/scratch-context'
import { useScratchState } from '../state/scratch-state'
import { StringPlayer } from '../string/string-player'
import { StringTimeline } from '../string/timeline'
import { Toolbar } from './toolbar'

/** A failed change (until it is dismissed or the next change) and the small good news ("Take queued"), over the rows, never moving them. */
const Notices = memo(function Notices() {
  const { error, notice } = useScratchData('error', 'notice')
  const { setError } = useScratchActions()
  return <>
    {error
      ? <div className="absolute top-1 left-1/2 z-30 w-[min(40rem,calc(100%-1rem))] -translate-x-1/2 rounded-md bg-popover shadow-lg">
        <ErrorLine variant="banner" message={error} onClear={() => setError(null)} />
      </div>
      : null}
    {notice
      ? <div role="status" className="pointer-events-none absolute right-2 bottom-2 z-30 flex items-center gap-1.5 rounded-md border border-border bg-popover px-2.5 py-1 text-small shadow-lg">
        <Check className="size-3.5 text-emerald-500" />{notice}
      </div>
      : null}
  </>
})

const Body = memo(function Body({ stage: bitStage }: { stage: ReturnType<typeof useScratchStage>['stage'] }) {
  const { sessionId } = useScratchActions()
  return <div className="@container/page relative flex h-full min-h-0 flex-col">
    <Toolbar />
    <div className="relative flex min-h-0 flex-1 flex-col">
      <RowsView />
      <Notices />
    </div>
    <StringTimeline />
    <StringPlayer />
    <RowDetails />
    <ScratchBit sessionId={sessionId} stage={bitStage} />
  </div>
})

/** The Scratch session page (/video/scratch/$sessionId). */
function Open({ sessionId }: { sessionId: string }) {
  const state = useScratchState(sessionId)
  const bit = useBitSettings()
  const working = useAgentBusy(VIDEO_PROFILE, sessionId)
  // the session follows its events: its files (takes and media written) and its runs (`image.run`, patched in place)
  const query = useQuery(scratchViewQuery(sessionId))
  const staged = useScratchStage(sessionId, query.data ?? null, { agentRunning: working, animate: bit.on })

  if (query.error && !query.data) return <div className="space-y-3 p-6"><ErrorLine variant="banner" message={errorMessage(query.error)} /><Button asChild variant="outline" size="sm"><PluginLink href={SCRATCH_HOME}><ArrowLeft className="size-3.5" />All scratches</PluginLink></Button></div>
  if (query.data === null) return <div className="space-y-3 p-6"><p className="text-ui">This scratch was deleted.</p><Button asChild variant="outline" size="sm"><PluginLink href={SCRATCH_HOME}><ArrowLeft className="size-3.5" />All scratches</PluginLink></Button></div>
  if (!query.data || !staged.view) return <LoadingLine what="the scratch" className="p-6" />
  return <ScratchProvider sessionId={sessionId} view={staged.view} state={state}>
    <Body stage={staged.stage} />
  </ScratchProvider>
}

export function ScratchPage({ params }: { params: Record<string, string> }) {
  return <Open key={params.sessionId ?? ''} sessionId={params.sessionId ?? ''} />
}
