import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import type { RemovalRequest } from '../../../core/src/storage.ts'
import { useWeightroom } from '../context.ts'
import { cacheJob } from '../job-cache.ts'
import { weightroomKeys } from '../keys.ts'

/** `GET /api/storage` — disk use of the library by model, kind, family and source, plus weightroom's leftovers. `all`: include models the content setting hides. */
export function useStorage(options?: { all?: boolean }) {
  const client = useWeightroom()
  return useQuery({
    queryKey: weightroomKeys.storage(options),
    queryFn: ({ signal }) => client.storage(options, signal),
    // the server keeps the last measurement; only "Measure again" or a finished removal measures anew
    staleTime: 5 * 60_000,
    refetchOnWindowFocus: false,
  })
}

/** `GET /api/storage?refresh=1` — measure the disk again (seconds on a big library); the answer replaces the cached report. */
export function useMeasureStorage(options?: { all?: boolean }) {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () => client.storage({ ...options, refresh: true }),
    onSuccess: (report) => queryClient.setQueryData(weightroomKeys.storage(options), report),
  })
}

/** `POST /api/storage/plan` — what removing a selection frees, item by item (nothing is removed). Idle while the selection is empty; keeps the last plan on screen while the next one loads. */
export function useStoragePlan(request: RemovalRequest | undefined) {
  const client = useWeightroom()
  const wanted = Boolean(request && (request.ids?.length || request.leftovers?.length))
  return useQuery({
    queryKey: weightroomKeys.storagePlan(request ?? {}),
    queryFn: ({ signal }) => client.storagePlan(request as RemovalRequest, signal),
    enabled: wanted,
    placeholderData: keepPreviousData,
    staleTime: 0,
    gcTime: 30_000,
  })
}

/** `POST /api/storage/remove` — starts the removal job; follow it with `useJob`. The report refreshes by itself when the job ends. */
export function useRemoveStorage() {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (request: RemovalRequest) => client.removeStorage(request),
    onSuccess: (job) => cacheJob(queryClient, job, { known: 'keep' }),
  })
}
