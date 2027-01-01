import { useState, type ReactNode } from 'react'
import { QueryClient, QueryClientProvider, useQueryClient } from '@tanstack/react-query'
import type { WeightroomClient } from '../../client/mod.ts'
import { WeightroomContext } from './context.ts'
import { useServerEvents } from './events.ts'

function useAmbientQueryClient(): QueryClient | undefined {
  try {
    // only guards the (unconditional) call's thrown "no QueryClient" error, not the call itself.
    return useQueryClient()
  } catch {
    return undefined
  }
}

function defaultQueryClient(): QueryClient {
  return new QueryClient({ defaultOptions: { queries: { staleTime: 15_000, retry: 1 } } })
}

export type WeightroomProviderProps = {
  client: WeightroomClient
  children: ReactNode
}

/**
 * Makes `client` available to every hook in this tree (`useWeightroom`), and mounts the
 * one shared SSE subscription that keeps jobs/models/views live. Reuses a `QueryClient`
 * already provided above it; otherwise creates and provides its own.
 */
export function WeightroomProvider({ client, children }: WeightroomProviderProps) {
  const ambient = useAmbientQueryClient()
  const [ownQueryClient] = useState(() => ambient ?? defaultQueryClient())
  const queryClient = ambient ?? ownQueryClient

  const body = (
    <WeightroomContext.Provider value={client}>
      <ServerEventsBridge client={client} queryClient={queryClient} />
      {children}
    </WeightroomContext.Provider>
  )

  return ambient ? body : <QueryClientProvider client={queryClient}>{body}</QueryClientProvider>
}

function ServerEventsBridge({ client, queryClient }: { client: WeightroomClient; queryClient: QueryClient }) {
  useServerEvents(client, queryClient)
  return null
}
