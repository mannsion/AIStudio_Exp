import { useQuery } from '@tanstack/react-query'
import { useWeightroom } from '../context.ts'
import { weightroomKeys } from '../keys.ts'

/** `GET /api/targets` — the consumers a host has registered (ComfyUI workflows, Strata, …); scoped by the host's configuration (`all`: bypass it). */
export function useTargets(options?: { all?: boolean }) {
  const client = useWeightroom()
  return useQuery({
    queryKey: weightroomKeys.targets(options),
    queryFn: ({ signal }) => client.targets(options, signal),
    staleTime: 60_000,
  })
}

/** `GET /api/targets/:id/plan` — what's installed and what's still missing for one target. */
export function useTargetPlan(id: string | undefined) {
  const client = useWeightroom()
  return useQuery({
    queryKey: weightroomKeys.targetPlan(id ?? ''),
    queryFn: ({ signal }) => client.targetPlan(id as string, signal),
    enabled: Boolean(id),
  })
}
