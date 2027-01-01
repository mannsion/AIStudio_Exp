import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { createUiSettingsSynchronizer } from '~/lib/settings-engine/ui-sync'
import { saveUiState, uiStateQuery, type UiState } from '~/lib/ui-state'
import { appStore, applyUiState, uiSnapshot } from '~/store/app-store'
import { usePolicies } from '~/lib/policies/context'

/** Keeps the running shell in sync with editable global UI settings while retaining unsaved local edits. */
export function useUiSettings() {
  const policies = usePolicies()
  const queryClient = useQueryClient()
  const initial = queryClient.getQueryData<UiState>(uiStateQuery.queryKey)
  const query = useQuery({ ...uiStateQuery, initialData: initial })
  const [saveError, setSaveError] = useState<Error | null>(null)
  const synchronizer = useRef<ReturnType<typeof createUiSettingsSynchronizer> | null>(null)
  const latest = useRef(query.data)
  latest.current = query.data

  useEffect(() => {
    const sync = createUiSettingsSynchronizer({
      readLocal: uiSnapshot,
      applyLocal: applyUiState,
      save: (state, baseline, signal) => saveUiState({ data: { state, baseline }, signal }),
      onSaved: (state) => {
        queryClient.setQueryData(uiStateQuery.queryKey, state)
        void queryClient.invalidateQueries(uiStateQuery)
      },
      onError: setSaveError,
    }, policies.ui.layoutAutosaveMs, queryClient.getQueryData<UiState>(uiStateQuery.queryKey))
    synchronizer.current = sync
    const subscription = appStore.subscribe(() => sync.localChanged())
    if (latest.current) sync.receive(latest.current)
    return () => {
      subscription.unsubscribe()
      sync.dispose()
      if (synchronizer.current === sync) synchronizer.current = null
    }
  }, [queryClient, policies.ui.layoutAutosaveMs])

  useEffect(() => {
    if (query.data) synchronizer.current?.receive(query.data)
  }, [query.data, query.dataUpdatedAt])

  return {
    error: saveError ?? (query.error instanceof Error ? query.error : null),
    retry: async () => {
      if (query.isError) await query.refetch()
      await synchronizer.current?.retry()
    },
    loadSaved: async () => {
      const result = await query.refetch()
      if (result.data && !result.isError) synchronizer.current?.loadSaved(result.data)
    },
  }
}
