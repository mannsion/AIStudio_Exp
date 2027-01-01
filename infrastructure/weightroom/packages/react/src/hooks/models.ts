import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import type { ModelsQuery, RecordPatch } from '../../../server/src/contract.ts'
import { useWeightroom } from '../context.ts'
import { cacheJob } from '../job-cache.ts'
import { weightroomKeys } from '../keys.ts'

/** `GET /api/models` — the installed library, paged by `limit`/`offset`. */
export function useModels(query?: ModelsQuery) {
  const client = useWeightroom()
  return useQuery({
    queryKey: weightroomKeys.models(query),
    queryFn: ({ signal }) => client.models(query, signal),
  })
}

/** `GET /api/models/:id` — one record with its derived fit, paths and media. Scoped by the host's configuration (`options.all`: bypass it). */
export function useModel(id: string | undefined, options?: { all?: boolean }) {
  const client = useWeightroom()
  return useQuery({
    queryKey: weightroomKeys.model(id ?? '', options),
    queryFn: ({ signal }) => client.model(id as string, options, signal),
    enabled: Boolean(id),
  })
}

/** `PATCH /api/models/:id` — overrides, tags, trigger words, notes. */
export function useUpdateModel() {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ id, patch }: { id: string; patch: RecordPatch }) => client.updateModel(id, patch),
    onSuccess: (view, { id }) => {
      queryClient.setQueryData(weightroomKeys.model(id), view)
      queryClient.invalidateQueries({ queryKey: [...weightroomKeys.all, 'models'], exact: false })
    },
  })
}

/** `POST /api/models/:id/resync` — rebuild a model's whole page, card, facts and images from its pinned source (overrides and notes kept). */
/** Queues the model assistant to read this model's page again; the profile appears when the job finishes. */
export function useLearn() {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (id: string) => client.learn(id),
    onSuccess: (_job, id) => {
      queryClient.invalidateQueries({ queryKey: [...weightroomKeys.all, 'model', id], exact: false })
    },
  })
}

export function useResync() {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (id: string) => client.resync(id),
    onSuccess: (view, id) => {
      queryClient.setQueryData(weightroomKeys.model(id), view)
      queryClient.invalidateQueries({ queryKey: [...weightroomKeys.all, 'model', id], exact: false })
      queryClient.invalidateQueries({ queryKey: [...weightroomKeys.all, 'models'], exact: false })
    },
  })
}

/** `POST /api/models/resync` — resync every installed model with a source, as one job (progress and failures on the job). */
export function useResyncAll() {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () => client.resyncAll(),
    onSuccess: (job) => cacheJob(queryClient, job, { known: 'keep' }),
  })
}

/** `DELETE /api/models/:id` — optionally also deletes its files. */
export function useRemoveModel() {
  const client = useWeightroom()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ id, files }: { id: string; files?: boolean }) => client.removeModel(id, { files }),
    onSuccess: (_result, { id }) => {
      queryClient.removeQueries({ queryKey: weightroomKeys.model(id) })
      queryClient.invalidateQueries({ queryKey: [...weightroomKeys.all, 'models'], exact: false })
    },
  })
}
