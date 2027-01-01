import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import type { WeightroomConfiguration } from '../../../core/src/configuration.ts'
import { useWeightroom } from '../context.ts'
import { weightroomKeys } from '../keys.ts'

/** Kinds, families and targets — changes rarely, so it's cached long. Scoped by the host's configuration (`all`: bypass it). */
export function useTaxonomy(options?: { all?: boolean }) {
  const client = useWeightroom()
  return useQuery({
    queryKey: weightroomKeys.taxonomy(options),
    queryFn: ({ signal }) => client.taxonomy(options, signal),
    staleTime: 5 * 60_000,
  })
}

/** `GET /api/configure` — the host's current configuration (`{}` when never configured). */
export function useConfiguration() {
  const client = useWeightroom()
  return useQuery({
    queryKey: weightroomKeys.configuration(),
    queryFn: ({ signal }) => client.configuration(signal),
    staleTime: 60_000,
  })
}

/** `PUT /api/configure` — states what the host supports; every scoped endpoint follows from then on. */
export function useSetConfiguration() {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (configuration: WeightroomConfiguration) => client.configure(configuration),
    onSuccess: (configuration) => {
      queryClient.setQueryData(weightroomKeys.configuration(), configuration)
      // everything scoped by the configuration needs refetching
      queryClient.invalidateQueries({ queryKey: weightroomKeys.all, exact: false })
    },
  })
}
