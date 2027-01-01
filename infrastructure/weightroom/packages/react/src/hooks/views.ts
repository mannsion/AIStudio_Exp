import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useWeightroom } from '../context.ts'
import { weightroomKeys } from '../keys.ts'

/** `GET /api/views` — each consumer view's path, link mode and entry count. */
export function useViews() {
  const client = useWeightroom()
  return useQuery({
    queryKey: weightroomKeys.views(),
    queryFn: ({ signal }) => client.views(signal),
  })
}

/** `POST /api/views/sync` — relink every view from the current library state. */
export function useSyncViews() {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () => client.syncViews(),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: weightroomKeys.views() }),
  })
}

/** `PUT /api/views/:view` — switch a view between symlinks and hard links, then resync it. */
export function useSetViewMode() {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ view, mode }: { view: 'comfyui' | 'llm'; mode: 'symlink' | 'hardlink' }) => client.setViewMode(view, mode),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: weightroomKeys.views() }),
  })
}
