import { useQuery, useQueryClient } from '@tanstack/react-query'
import { LoaderCircle, OctagonX } from 'lucide-react'
import { useState } from 'react'
import { useAgentBusy } from '~/components/agent-chat/agent-panel'
import { agentConversationQuery, agentLiveStateQuery } from '~/lib/agents/api'
import { errorMessage, plural } from '~/lib/format'
import { cn } from '~/lib/utils'
import type { ScratchView } from '../../contracts/types'
import { workLine } from '../../domain/view'
import { VIDEO_PROFILE } from '../agent/scratch-session'
import { scratchViewQuery } from '../api'
import { scratchCalls } from '../calls'
import { switchAutoOff, useAutoOn } from '../string/auto'

/**
 * Stop all for one session, on the toolbar and beside Bit's chat: Auto off, Bit's turn and the requests waiting for him stopped
 * (his script writer with it), and every queued and running take, picture and stitch of the session cancelled, in one click. The
 * line says what works now in words with numbers (domain/view.ts `workLine`); with nothing running the button is muted.
 */

/** What works for the session now (null: nothing), read from its view, Auto and Bit. */
export function useWorkLine(sessionId: string): string | null {
  const auto = useAutoOn(sessionId)
  const bit = useAgentBusy(VIDEO_PROFILE, sessionId)
  const select = (view: ScratchView | null) => view ? workLine({ session: view.session, takes: view.takes, media: view.media, auto: auto || Boolean(view.run?.on), bit }) : null
  return useQuery({ ...scratchViewQuery(sessionId), select }).data ?? null
}

/** Stops everything; `done` hears what was stopped (the page's notice), else the button says it for a few seconds. */
export function StopAll({ sessionId, line, done, className }: { sessionId: string; line: string | null; done?: (message: string) => void; className?: string }) {
  const queryClient = useQueryClient()
  const [busy, setBusy] = useState(false)
  const [said, setSaid] = useState<string | null>(null)
  const working = line !== null
  const tell = (message: string) => {
    if (done) { done(message); return }
    setSaid(message)
    window.setTimeout(() => setSaid(null), 4000)
  }
  const stop = async () => {
    if (!working || busy) return
    setBusy(true)
    switchAutoOff(sessionId)
    try {
      const { cancelled } = await scratchCalls.stopAll(sessionId)
      tell(`Stopped everything${cancelled ? `: ${plural(cancelled, 'job')} cancelled` : ''}.`)
    } catch (cause) { tell(`Stop all failed: ${errorMessage(cause)}`) } finally {
      setBusy(false)
      void Promise.all([
        queryClient.invalidateQueries({ queryKey: scratchViewQuery(sessionId).queryKey }),
        queryClient.invalidateQueries({ queryKey: agentConversationQuery(VIDEO_PROFILE, sessionId).queryKey }),
        queryClient.invalidateQueries({ queryKey: agentLiveStateQuery(VIDEO_PROFILE, sessionId).queryKey }),
      ])
    }
  }
  return <button type="button" data-bit-free aria-disabled={!working} onClick={() => void stop()}
    title={working ? `Stop all: ${line}. Switches Auto off, stops Bit and cancels every queued and running job of this session.` : 'Nothing is running'}
    className={cn('inline-flex h-7 shrink-0 items-center gap-1 rounded-md px-2 text-small outline-none focus-visible:ring-2 focus-visible:ring-ring/50',
      working ? 'bg-destructive text-white hover:bg-destructive/90' : 'cursor-default text-muted-foreground/70', className)}>
    {busy ? <LoaderCircle className="size-3.5 animate-spin" /> : <OctagonX className="size-3.5" />}{said ?? 'Stop all'}
  </button>
}

/** The toolbar's Stop all: always there, red while anything works. */
export function StopAllButton({ sessionId, done }: { sessionId: string; done?: (message: string) => void }) {
  return <StopAll sessionId={sessionId} line={useWorkLine(sessionId)} done={done} />
}

/** Beside Bit's chat while something works: what is happening, with numbers, and Stop all. */
export function WorkBanner({ sessionId }: { sessionId: string }) {
  const line = useWorkLine(sessionId)
  if (!line) return null
  return <div className="flex items-center gap-2 border-b border-border bg-destructive/5 px-3 py-1.5 text-sm">
    <LoaderCircle className="size-3.5 shrink-0 animate-spin text-primary" aria-hidden />
    <span className="min-w-0 flex-1 truncate" title={line}>{line}</span>
    <StopAll sessionId={sessionId} line={line} />
  </div>
}
