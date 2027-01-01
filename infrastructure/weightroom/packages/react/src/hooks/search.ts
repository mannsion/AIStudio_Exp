import { useInfiniteQuery, useQuery, type UseQueryResult } from '@tanstack/react-query'
import { fallbackVocabulary } from '../../../core/src/search.ts'
import type { SourceId, SourceVocabulary } from '../../../core/src/types.ts'
import type { SearchParams } from '../../../server/src/contract.ts'
import { useWeightroom } from '../context.ts'
import { weightroomKeys } from '../keys.ts'

/** `GET /api/search`, paged by the server's opaque cursor; loaded pages stay cached for a while after the results are left (a detail, another section). */
export function useSearch(query: SearchParams) {
  const client = useWeightroom()
  return useInfiniteQuery({
    queryKey: weightroomKeys.search(query),
    queryFn: ({ pageParam, signal }) => client.search({ ...query, cursor: pageParam }, signal),
    initialPageParam: undefined as string | undefined,
    getNextPageParam: (lastPage) => lastPage.next ?? undefined,
    enabled: Boolean(query.source),
    gcTime: 30 * 60_000,
  })
}

/**
 * `GET /api/sources/:source/vocabulary` — what a source can be searched by (Civitai's types and base
 * models, the Hub's tasks, libraries and licenses). Shows core's lists until the source's own
 * arrive; kept for the session. Scoped by the host's configuration (`options.all`: bypass it).
 */
export function useSourceVocabulary(source: 'civitai', options?: { all?: boolean }): UseQueryResult<Extract<SourceVocabulary, { source: 'civitai' }>>
export function useSourceVocabulary(source: 'hf', options?: { all?: boolean }): UseQueryResult<Extract<SourceVocabulary, { source: 'hf' }>>
export function useSourceVocabulary(source: 'modelscope', options?: { all?: boolean }): UseQueryResult<Extract<SourceVocabulary, { source: 'modelscope' }>>
export function useSourceVocabulary(source: SourceId, options?: { all?: boolean }): UseQueryResult<SourceVocabulary> {
  const client = useWeightroom()
  return useQuery<SourceVocabulary>({
    queryKey: weightroomKeys.vocabulary(source, options),
    queryFn: ({ signal }) => client.vocabulary(source, options, signal),
    placeholderData: () => fallbackVocabulary(source),
    staleTime: 6 * 60 * 60_000,
    gcTime: 24 * 60 * 60_000,
  })
}
