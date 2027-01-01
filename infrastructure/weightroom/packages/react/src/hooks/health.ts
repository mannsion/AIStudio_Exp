import { useQuery } from '@tanstack/react-query'
import { useWeightroom } from '../context.ts'
import { weightroomKeys } from '../keys.ts'

export function useHealth() {
  const client = useWeightroom()
  return useQuery({
    queryKey: weightroomKeys.health(),
    queryFn: ({ signal }) => client.health(signal),
    staleTime: 30_000,
  })
}
