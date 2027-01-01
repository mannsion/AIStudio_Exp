import { useQueryClient } from '@tanstack/react-query'
import type { AgentConfigOptions } from '~/components/agent-config'
import { saveSessionOverrides } from '~/plugins/image-edit/make/client/api'
import { useImageSession } from '~/plugins/image-edit/make/client/state/session-context'

/** What the shared agent dialogs (/sysprompt, /tools, /inspect) take for the open Image › Make session. */
export function useImageOverrides(profileId: string): AgentConfigOptions {
  const queryClient = useQueryClient()
  const { session, sessionId } = useImageSession()
  return {
    profileId, subjectId: sessionId ?? '', overrides: session?.overrides ?? {},
    saveOverrides: async (overrides) => { queryClient.setQueryData(['image-session', sessionId], await saveSessionOverrides({ data: { sessionId: sessionId!, overrides } })) },
  }
}
