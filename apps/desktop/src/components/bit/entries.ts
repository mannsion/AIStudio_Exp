import { useQuery } from '@tanstack/react-query'
import { agentConversationQuery, agentLiveStateQuery, type AgentLiveState } from '~/lib/agents/api'
import type { AgentTurn } from '~/lib/agents/types'
import { ASK, type ToolEntry } from './choreography'

/** The tool calls of a turn's trace (and the questions its tools put to the model, named `ask` with their label as input). */
function entriesOf(trace: AgentTurn['trace'] | undefined): ToolEntry[] {
  return (trace ?? []).flatMap((entry): ToolEntry[] => entry.agent ? []
    : entry.kind === 'tool' ? [{ id: entry.id, name: entry.name, input: entry.input, output: entry.output, running: entry.finishedAt === null }]
    : entry.kind === 'ask' ? [{ id: entry.id, name: ASK, input: { label: entry.label }, output: entry.text, running: entry.finishedAt === null }]
    : [])
}

// One identity each (selections outside the component): React Query shares the selection's structure, so a streamed word that
// changes the trace but none of its tool calls hands back the same list, and Bit is not redrawn for it.
const liveEntries = (data: AgentLiveState) => data?.turn ? entriesOf(data.turn.trace) : null
const savedEntries = (data: { turn: AgentTurn | null } | null) => entriesOf(data?.turn?.trace)
const liveRunning = (data: AgentLiveState) => data === null ? null : Boolean(data.turn?.running)
const savedRunning = (data: { turn: AgentTurn | null } | null) => Boolean(data?.turn?.running)

/** The agent's tool calls of the live (or last) turn of a subject, as Bit plays them, with the questions a tool puts to the
 * model (a rating) among them, named `ask` with their label as input; null until the agent's view has loaded (Bit takes what is
 * there then as history). The caller redraws only when a call starts, ends or changes, never for the words streaming between. */
export function useToolEntries(profileId: string, subjectId: string): ToolEntry[] | null {
  const live = useQuery({ ...agentLiveStateQuery(profileId, subjectId), select: liveEntries })
  const saved = useQuery({ ...agentConversationQuery(profileId, subjectId), select: savedEntries })
  if (live.data === undefined && saved.data === undefined) return null
  return live.data ?? saved.data ?? []
}

/** Whether the subject's agent turn runs now (the caller redraws when that flips, not for what the turn streams). */
export function useAgentRunning(profileId: string, subjectId: string): boolean {
  const live = useQuery({ ...agentLiveStateQuery(profileId, subjectId), select: liveRunning })
  const saved = useQuery({ ...agentConversationQuery(profileId, subjectId), select: savedRunning })
  return live.data ?? saved.data ?? false
}
