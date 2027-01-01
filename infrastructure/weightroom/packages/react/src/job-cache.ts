import type { QueryClient } from '@tanstack/react-query'
import type { Job, JobsQuery } from '../../client/mod.ts'
import { weightroomKeys } from './keys.ts'

const jobLists = { queryKey: [...weightroomKeys.all, 'jobs'], exact: false } as const

/** Whether a job belongs in a `useJobs(filter)` list. */
export function jobMatches(job: Job, filter: JobsQuery | undefined): boolean {
  return (!filter?.state?.length || filter.state.includes(job.state)) && (!filter?.type || job.type === filter.type)
}

/** A cached jobs list with `job` put in its place: replaced, added at the top (newest first) or dropped, as its filter says. */
export function withJob(list: readonly Job[], job: Job, filter: JobsQuery | undefined): Job[] {
  const index = list.findIndex((item) => item.id === job.id)
  if (!jobMatches(job, filter)) return index === -1 ? list as Job[] : list.filter((item) => item.id !== job.id)
  if (index === -1) return [job, ...list]
  const next = list.slice()
  next[index] = job
  return next
}

/**
 * Put a job the server reported into every cached place it belongs — its own entry and each jobs
 * list whose filter it matches — so a new download shows up everywhere at once, with no refetch
 * and no window where it looks like nothing happened. The event stream is ordered and always
 * wins; a mutation's answer (`known: 'keep'`) only fills in a job the stream hasn't delivered
 * yet, so a late HTTP response never rolls a job back (e.g. to `running` after `paused`).
 */
export function cacheJob(queryClient: QueryClient, job: Job, options: { known?: 'replace' | 'keep' } = {}): void {
  if (options.known === 'keep' && queryClient.getQueryData(weightroomKeys.job(job.id))) return
  queryClient.setQueryData(weightroomKeys.job(job.id), job)
  for (const [key, list] of queryClient.getQueriesData<Job[]>(jobLists)) {
    if (!list) continue
    const next = withJob(list, job, key[2] as JobsQuery | undefined)
    if (next !== list) queryClient.setQueryData(key, next)
  }
}

/** Drop a removed job from its entry and every list. */
export function uncacheJob(queryClient: QueryClient, id: string): void {
  queryClient.removeQueries({ queryKey: weightroomKeys.job(id) })
  queryClient.setQueriesData<Job[]>(jobLists, (old) => old?.filter((job) => job.id !== id))
}
