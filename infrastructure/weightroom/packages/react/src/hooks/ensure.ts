import { useMutation, useQueryClient } from '@tanstack/react-query'
import type { EnsureRequest } from '../../../server/src/contract.ts'
import { useWeightroom } from '../context.ts'
import { weightroomKeys } from '../keys.ts'

/** `POST /api/ensure` — make a manifest's models present; queued items also show up over SSE. */
export function useEnsure() {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: EnsureRequest) => client.ensure(body),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: [...weightroomKeys.all, 'jobs'], exact: false }),
  })
}
