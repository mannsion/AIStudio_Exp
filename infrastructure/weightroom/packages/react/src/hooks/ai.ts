import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import type { AiProviderInput, AiProviderPatch, AssistantSettingsInput } from '../../../server/src/contract.ts'
import { useWeightroom } from '../context.ts'
import { weightroomKeys } from '../keys.ts'

/** `GET /api/ai` — the AI providers and the model assistant's settings (never a key). Refreshes by itself while a sign-in is waiting for its code to be entered. */
export function useAi() {
  const client = useWeightroom()
  return useQuery({
    queryKey: weightroomKeys.ai(),
    queryFn: ({ signal }) => client.ai(signal),
    refetchInterval: (query) => (query.state.data?.providers.some((provider) => provider.account?.login?.phase === 'starting' || provider.account?.login?.phase === 'waiting') ? 3_000 : false),
  })
}

/** `GET /api/ai/providers/:id/models` — the provider's own model list; off until `enabled` (the picker is open). */
export function useAiModels(providerId: string | null, enabled = true) {
  const client = useWeightroom()
  return useQuery({
    queryKey: weightroomKeys.aiModels(providerId ?? ''),
    queryFn: ({ signal }) => client.aiModels(providerId!, signal),
    enabled: enabled && providerId !== null,
    retry: false,
    staleTime: 60_000,
  })
}

function useAiMutation<I, O>(run: (input: I) => Promise<O>) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: run,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: weightroomKeys.ai() }),
  })
}

export function useUpdateAssistant() {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (input: AssistantSettingsInput) => client.updateAssistant(input),
    onSuccess: (settings) => {
      queryClient.setQueryData(weightroomKeys.ai(), settings)
      queryClient.invalidateQueries({ queryKey: weightroomKeys.health() })
    },
  })
}

export function useAddAiProvider() {
  const client = useWeightroom()
  return useAiMutation((input: AiProviderInput) => client.addAiProvider(input))
}

export function useUpdateAiProvider() {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ id, patch }: { id: string; patch: AiProviderPatch }) => client.updateAiProvider(id, patch),
    onSuccess: (_provider, { id }) => {
      queryClient.invalidateQueries({ queryKey: weightroomKeys.ai() })
      queryClient.removeQueries({ queryKey: weightroomKeys.aiModels(id) })
    },
  })
}

export function useRemoveAiProvider() {
  const client = useWeightroom()
  return useAiMutation((id: string) => client.removeAiProvider(id))
}

/** `POST /api/ai/providers/:id/test` */
export function useTestAiProvider() {
  const client = useWeightroom()
  return useMutation({ mutationFn: (id: string) => client.testAiProvider(id) })
}

export function useStartAiSignIn() {
  const client = useWeightroom()
  return useAiMutation((id: string) => client.startAiSignIn(id))
}

/** Cancels a running sign-in, else signs out. */
export function useEndAiSignIn() {
  const client = useWeightroom()
  return useAiMutation((id: string) => client.endAiSignIn(id))
}
