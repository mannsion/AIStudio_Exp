import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import bootstrap from '../../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }
import type { StartupStatus } from './types'
import { APP_SCOPE } from '~/lib/query-scope'

export const getStartupStatus = createServerFn({ method: 'GET' }).handler(async (): Promise<StartupStatus> => {
  const { readStartupStatus } = await import('~/server/startup/status')
  return readStartupStatus()
})

/**
 * The one probe left in the browser, with a reason: until the foundation (Traefik, Conductor) is healthy
 * nothing can announce it, and the event hub mounts behind this gate. It stops for good once the foundation is up.
 */
export const startupStatusQuery = queryOptions({
  queryKey: ['startup-status'], meta: APP_SCOPE, queryFn: () => getStartupStatus(),
  initialData: { foundation: [], ready: false, pollMs: bootstrap.timings.pollMs } satisfies StartupStatus,
  initialDataUpdatedAt: 0,
  refetchInterval: (query) => query.state.data?.ready ? false : query.state.data?.pollMs ?? bootstrap.timings.pollMs,
  retry: false, refetchOnWindowFocus: true,
})
