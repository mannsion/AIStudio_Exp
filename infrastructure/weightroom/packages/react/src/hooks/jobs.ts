import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import type { JobsQuery } from '../../../server/src/contract.ts'
import type { JobState } from '../../../core/src/types.ts'
import type { JobActionKind } from '../../../client/mod.ts'
import { useWeightroom } from '../context.ts'
import { cacheJob } from '../job-cache.ts'
import { weightroomKeys } from '../keys.ts'

/** `GET /api/jobs` — kept live by the provider's shared SSE subscription; no polling. */
export function useJobs(filter?: JobsQuery) {
  const client = useWeightroom()
  return useQuery({
    queryKey: weightroomKeys.jobs(filter),
    queryFn: ({ signal }) => client.jobs(filter, signal),
  })
}

/** `GET /api/jobs/:id` — kept live the same way. */
export function useJob(id: string | undefined) {
  const client = useWeightroom()
  return useQuery({
    queryKey: weightroomKeys.job(id ?? ''),
    queryFn: ({ signal }) => client.job(id as string, signal),
    enabled: Boolean(id),
  })
}

/** `POST /api/jobs/:id/(pause|resume|cancel)`. */
export function useJobAction() {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ id, action }: { id: string; action: JobActionKind }) => client.jobAction(id, action),
    onSuccess: (job) => cacheJob(queryClient, job, { known: 'keep' }),
  })
}

/** `DELETE /api/jobs?state=…` — every finished job in these states off the list at once (default done and cancelled). */
export function useClearJobs() {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (states?: JobState[]) => client.clearJobs(states),
    onSuccess: ({ removed }) => {
      for (const id of removed) queryClient.removeQueries({ queryKey: weightroomKeys.job(id) })
      queryClient.invalidateQueries({ queryKey: [...weightroomKeys.all, 'jobs'], exact: false })
    },
  })
}

/** `DELETE /api/jobs/:id` — finished jobs only. */
export function useRemoveJob() {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (id: string) => client.removeJob(id),
    onSuccess: (_result, id) => {
      queryClient.removeQueries({ queryKey: weightroomKeys.job(id) })
      queryClient.invalidateQueries({ queryKey: [...weightroomKeys.all, 'jobs'], exact: false })
    },
  })
}
