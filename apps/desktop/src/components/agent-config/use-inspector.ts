import { useQuery } from '@tanstack/react-query'
import { agentInspector } from '~/lib/agents/inspect-api'
import { inspectorKey, type AgentConfigOptions } from './types'

/** The agent as it reads this turn (system prompt, State, docs, tools) for the options' agent and session. */
export function useAgentInspection(options: Pick<AgentConfigOptions, 'profileId' | 'subjectId'>) {
  return useQuery({ queryKey: inspectorKey(options), queryFn: () => agentInspector({ data: { profileId: options.profileId, subjectId: options.subjectId } }) })
}
