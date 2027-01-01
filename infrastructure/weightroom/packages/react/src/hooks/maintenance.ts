import { useMutation, useQueryClient } from '@tanstack/react-query'
import { useWeightroom } from '../context.ts'
import { cacheJob } from '../job-cache.ts'

/** `POST /api/verify` — re-check files against their recorded hashes. */
export function useVerify() {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (ids?: string[]) => client.verify(ids),
    onSuccess: (job) => cacheJob(queryClient, job, { known: 'keep' }),
  })
}
