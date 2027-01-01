import { useMutation, useQueryClient } from '@tanstack/react-query'
import type { DownloadRequest } from '../../../server/src/contract.ts'
import { useWeightroom } from '../context.ts'
import { cacheJob } from '../job-cache.ts'

/**
 * `POST /api/downloads` — starts a job (or answers with the same download already pending); the
 * job also arrives over SSE, this puts it in every jobs list at once so the UI shows it queued
 * the moment the request returns.
 */
export function useDownload() {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: DownloadRequest) => client.download(body),
    onSuccess: (job) => cacheJob(queryClient, job, { known: 'keep' }),
  })
}
