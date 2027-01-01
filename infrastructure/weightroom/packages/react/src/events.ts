import { useEffect } from 'react'
import type { QueryClient } from '@tanstack/react-query'
import type { ServerEvent, WeightroomClient } from '../../client/mod.ts'
import { cacheJob, uncacheJob } from './job-cache.ts'
import { weightroomKeys } from './keys.ts'

const modelListsFilter = { queryKey: [...weightroomKeys.all, 'models'], exact: false } as const
const storageFilter = { queryKey: [...weightroomKeys.all, 'storage'], exact: false } as const
const previewsFilter = { queryKey: [...weightroomKeys.all, 'resolve'], exact: false } as const

/**
 * The one shared SSE subscription `WeightroomProvider` mounts. `job` events put the job into
 * its `job` entry and every `jobs` list it belongs in (so a progress bar or a new download
 * appears with no refetch); `models.changed` refreshes the library lists, the installed-sources
 * index and open resolve previews (so a finished download flips to Installed by itself) and the storage report; a finished `remove` job does the same;
 * `views.changed` the views. Hooks never open their own `EventSource` — this is the only one.
 */
export function useServerEvents(client: WeightroomClient, queryClient: QueryClient): void {
  useEffect(() => {
    let connections = 0
    const unsubscribe = client.events((event: ServerEvent) => {
      switch (event.type) {
        case 'connected': {
          // back after a dropped stream (a restart, a sleeping laptop): jobs may have finished and the
          // library changed meanwhile, so refetch rather than trust what was cached
          if (connections++ > 0) {
            queryClient.invalidateQueries({ queryKey: [...weightroomKeys.all, 'jobs'], exact: false })
            queryClient.invalidateQueries(modelListsFilter)
            queryClient.invalidateQueries(storageFilter)
            queryClient.invalidateQueries(previewsFilter)
          }
          break
        }
        case 'job': {
          cacheJob(queryClient, event.job)
          // a removal that ended (done, failed or cancelled part-way) changed the disk: measure it again
          if (event.job.type === 'remove' && ['done', 'failed', 'cancelled'].includes(event.job.state)) {
            queryClient.invalidateQueries(storageFilter)
            queryClient.invalidateQueries(modelListsFilter)
          }
          break
        }
        case 'job.removed': {
          uncacheJob(queryClient, event.id)
          break
        }
        case 'models.changed': {
          queryClient.invalidateQueries(modelListsFilter)
          queryClient.invalidateQueries(storageFilter)
          queryClient.invalidateQueries(previewsFilter)
          for (const id of event.ids) queryClient.invalidateQueries({ queryKey: weightroomKeys.model(id) })
          break
        }
        case 'views.changed': {
          queryClient.invalidateQueries({ queryKey: weightroomKeys.views() })
          break
        }
        case 'ai.changed': {
          queryClient.invalidateQueries({ queryKey: weightroomKeys.ai() })
          // the assistant switching on or off changes the learning state every record shows, and a changed provider changes what health reports
          queryClient.invalidateQueries({ queryKey: weightroomKeys.health() })
          queryClient.invalidateQueries(modelListsFilter)
          break
        }
        case 'configuration.changed': {
          // the scope changed: everything it narrows needs refetching (search, vocabulary, taxonomy, targets, the library)
          queryClient.setQueryData(weightroomKeys.configuration(), event.configuration)
          queryClient.invalidateQueries({ queryKey: weightroomKeys.all, exact: false })
          break
        }
      }
    })
    return unsubscribe
  }, [client, queryClient])
}
