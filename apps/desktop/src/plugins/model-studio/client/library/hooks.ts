import { type QueryClient, useQuery } from '@tanstack/react-query'
import { useMemo } from 'react'
import { imagePromptingQuery } from '~/lib/agent-docs/api'
import { type EngineLine, engineLines } from '~/lib/image-inference/lines'
import { usePluginHostSelector } from '~/lib/plugins/host/context'
import { FORGE_ENGINE } from '~/plugins/model-studio/domain/library'
import { forgeLibraryQuery, forgeSessionsQuery } from '../api'

/** The open workspace's store id: its agent docs are read from it. */
export function useWorkspaceStoreId(): string | undefined {
  return usePluginHostSelector((state) => state.workspace?.storeId)
}

/** The Qwen-Image lines of the workspace's agent docs (the one engine Model Studio runs); empty until they are read. */
export function useForgeLines(): { lines: EngineLine[]; isPending: boolean; error: Error | null } {
  const query = useQuery(imagePromptingQuery(useWorkspaceStoreId()))
  const lines = useMemo(() => query.data ? engineLines(query.data).filter((line) => line.engine === FORGE_ENGINE) : [], [query.data])
  return { lines, isPending: query.isPending, error: query.error }
}

export function useForgeLibrary() {
  return useQuery({ ...forgeLibraryQuery, enabled: Boolean(useWorkspaceStoreId()) })
}

export function useForgeSessions() {
  return useQuery({ ...forgeSessionsQuery, enabled: Boolean(useWorkspaceStoreId()) })
}

/** After a change to the library or its sessions: every query that shows either is refetched. */
export function refreshForge(queryClient: QueryClient) {
  for (const queryKey of [['forge-library'], ['forge-sessions']]) void queryClient.invalidateQueries({ queryKey })
}
