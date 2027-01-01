import { type QueryClient, useQuery } from '@tanstack/react-query'
import { usePluginHostSelector } from '~/lib/plugins/host/context'
import { imageLibraryQuery, scopeViewQuery } from '~/plugins/image-edit/make/client/api'
import type { ScopeKey } from '~/plugins/image-edit/make/contracts/types'

/** The open workspace's store id: its agent docs and library are read from it. */
export function useWorkspaceStoreId(): string | undefined {
  return usePluginHostSelector((state) => state.workspace?.storeId)
}

export function useImageLibrary() {
  const storeId = useWorkspaceStoreId()
  return useQuery({ ...imageLibraryQuery, enabled: Boolean(storeId) })
}

const NO_SCOPE: ScopeKey = { kind: 'folder', id: '' }

/** A folder or session's setup and rules as the scope pages and the config dialog read them; idle while `scope` is null. */
export function useScopeView(scope: ScopeKey | null) {
  return useQuery({ ...scopeViewQuery(scope ?? NO_SCOPE), enabled: scope !== null })
}

/** After a change to the library or its sessions: every query that shows either is refetched. */
export function refreshLibrary(queryClient: QueryClient) {
  for (const queryKey of [['image-library'], ['image-sessions'], ['image-scope']]) void queryClient.invalidateQueries({ queryKey })
}
