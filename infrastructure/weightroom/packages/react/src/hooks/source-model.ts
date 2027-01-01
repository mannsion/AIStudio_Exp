import { useQuery } from '@tanstack/react-query'
import type { SourceId } from '../../../core/src/types.ts'
import { useWeightroom } from '../context.ts'
import { weightroomKeys } from '../keys.ts'

/** `GET /api/sources/:source/models/:id` — normalized remote detail (versions, files, images). */
export function useSourceModel(source: SourceId | undefined, id: string | undefined) {
  const client = useWeightroom()
  return useQuery({
    queryKey: weightroomKeys.sourceModel(source ?? '', id ?? ''),
    queryFn: ({ signal }) => client.sourceModel(source as SourceId, id as string, signal),
    enabled: Boolean(source && id),
  })
}
