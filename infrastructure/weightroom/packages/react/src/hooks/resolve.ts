import { useMutation, useQuery } from '@tanstack/react-query'
import type { ResolveRequest } from '../../../server/src/contract.ts'
import { useWeightroom } from '../context.ts'
import { weightroomKeys } from '../keys.ts'

/** `POST /api/resolve` — pin a reference, preview its files and target fit before downloading. */
export function useResolve() {
  const client = useWeightroom()
  return useMutation({
    mutationFn: (body: ResolveRequest) => client.resolve(body),
  })
}

/**
 * The same preview as a query, for a reference on screen: cached per ref and file selection
 * (`files` omitted: the source's default; given: the preflight and fits describe those files),
 * and refreshed whenever the library changes (`models.changed`), so its `installed` map follows a
 * download finishing.
 */
export function useResolvePreview(ref: string | undefined, files?: readonly string[]) {
  const client = useWeightroom()
  const picked = files ? [...files].sort() : undefined
  return useQuery({
    queryKey: weightroomKeys.resolve(ref ?? '', picked),
    queryFn: ({ signal }) => client.resolve({ ref: ref as string, ...(picked ? { files: picked } : {}) }, signal),
    enabled: Boolean(ref),
    // a new selection keeps showing the last preview until its own arrives
    placeholderData: (previous, query) => (query?.queryKey[2] === ref ? previous : undefined),
    // resolving reads the source and two header ranges: worth keeping until something changes
    staleTime: 5 * 60_000,
  })
}
