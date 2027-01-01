import { useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { indexDownloadJobs, installedFor, statusOf, type ModelStatus, type StatusTarget } from '../../../core/src/status.ts'
import { useWeightroom } from '../context.ts'
import { weightroomKeys } from '../keys.ts'
import { useJobs } from './jobs.ts'

/** `GET /api/installed` — which source models and versions the library holds; refreshed with every library change. */
export function useInstalled() {
  const client = useWeightroom()
  return useQuery({
    queryKey: weightroomKeys.installed(),
    queryFn: ({ signal }) => client.installed(signal),
  })
}

export type SourceStatus = {
  /** both the jobs and the installed index have arrived (until then everything reads as available) */
  ready: boolean
  /** why they did not arrive, and how to ask again */
  error: Error | null
  retry(): void
  /** a model's or version's status; `installedIds` overrides the index (e.g. a resolve preview's file matches) */
  statusOf(target: StatusTarget, installedIds?: readonly string[]): ModelStatus
}

/**
 * Live status of source models and versions for any number of cards from one jobs list (kept
 * live over SSE) and one installed index — no request per card. See `statusOf` in core for the
 * rules.
 */
export function useSourceStatus(): SourceStatus {
  const jobs = useJobs()
  const installed = useInstalled()
  const index = useMemo(() => indexDownloadJobs(jobs.data ?? []), [jobs.data])
  const ready = jobs.isSuccess && installed.isSuccess
  const error = jobs.error ?? installed.error ?? null
  const { refetch: refetchJobs } = jobs
  const { refetch: refetchInstalled } = installed
  return useMemo(() => ({
    ready,
    error,
    retry: () => { void refetchJobs(); void refetchInstalled() },
    statusOf: (target, installedIds = installedFor(target, installed.data)) => statusOf(target, index, installedIds),
  }), [ready, error, refetchJobs, refetchInstalled, index, installed.data])
}
