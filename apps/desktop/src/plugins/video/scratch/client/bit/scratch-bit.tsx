import { useQueryClient } from '@tanstack/react-query'
import { Bot } from 'lucide-react'
import { memo, useCallback } from 'react'
import { ASK, lineFor, PresenceLayer, type Stage, useAgentRunning, useBitSettings, useToolEntries } from '~/components/bit'
import { agentConversationQuery, agentLiveStateQuery, stopAgentSession } from '~/lib/agents/api'
import { SCRATCH_BIT } from './adapter'
import type { ScratchBeat, ScratchStaged } from './diff'

/** Bit's agent profile on the scratchpad (the session id is its subject). */
const PROFILE = 'video-scratch'

/**
 * Bit over the scratch page (mounted in the page's root, a `relative` element): he performs the staged session's changes as his
 * turn makes them, looks in on a take's card while it renders (then waits in his dock in the toolbar), and locks the page while
 * his turn runs. Stop and hand it over stops his turn (the run in the queue goes on).
 */
export const ScratchBit = memo(function ScratchBit({ sessionId, stage }: { sessionId: string; stage: Stage<ScratchStaged, ScratchBeat> | null }) {
  // the tool calls and whether the turn runs: what the turn streams between calls never redraws him
  const entries = useToolEntries(PROFILE, sessionId)
  const turnRunning = useAgentRunning(PROFILE, sessionId)
  const bit = useBitSettings()
  const queryClient = useQueryClient()
  const stop = useCallback(async () => {
    const owner = queryClient.getQueryData(agentConversationQuery(PROFILE, sessionId).queryKey)?.sessionId
    if (owner) await stopAgentSession({ data: { sessionId: owner } })
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: agentConversationQuery(PROFILE, sessionId).queryKey }),
      queryClient.invalidateQueries({ queryKey: agentLiveStateQuery(PROFILE, sessionId).queryKey }),
    ])
  }, [queryClient, sessionId])
  return <PresenceLayer adapter={SCRATCH_BIT} stage={stage} entries={entries} enabled={bit.on} turnRunning={turnRunning} speed={bit.speed} onStopAgent={stop} />
})

/** What Bit is doing now, in his words (the line his bubble says), for the top of his dock; nothing between calls. */
export function ScratchBitLine({ sessionId }: { sessionId: string }) {
  const running = useToolEntries(PROFILE, sessionId)?.find((entry) => entry.running && entry.name !== ASK)
  const line = running ? lineFor(SCRATCH_BIT, running) : null
  return line ? <p role="status" className="flex items-center gap-1.5 border-b border-border px-3 py-1 text-small text-muted-foreground">
    <Bot className="size-3 shrink-0 text-primary" /><span className="min-w-0 truncate">{line}</span>
  </p> : null
}
