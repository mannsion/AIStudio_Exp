import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useCallback } from 'react'
import { usePluginHostSelector } from '~/lib/plugins/host/context'
import type { ScratchChange, ScratchView } from '../../contracts/types'
import { changeScratch, scratchViewQuery } from '../api'
import { H3TEST_ROUTE, SCRATCH_ROUTE } from '~/plugins/video/contracts/paths'

/** The agent profile Bit works under on Scratch. */
export const VIDEO_PROFILE = 'video-scratch'

/** The open scratch session's id from the route (`/video/scratch/<id>` or `/video/h3test/<id>`), or an empty string elsewhere. */
export function useCurrentScratchId(): string {
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const id = (SCRATCH_ROUTE.exec(pathname) ?? H3TEST_ROUTE.exec(pathname))?.[1]
  return id ? decodeURIComponent(id) : ''
}

/** A writer that sends one change to the session and refreshes the page's query. */
export function useScratchWrite(sessionId: string) {
  const queryClient = useQueryClient()
  return useCallback(async (change: ScratchChange) => {
    await changeScratch({ data: { sessionId, change } })
    await queryClient.invalidateQueries({ queryKey: ['video-scratch', sessionId] })
  }, [queryClient, sessionId])
}

/**
 * One part of the open session: the caller re-renders only when that part changes (the selection is structurally shared), never
 * for a run's progress. Define `select` outside the component so it keeps one identity.
 */
export function useScratchPart<T>(sessionId: string, select: (view: ScratchView | null) => T): T | undefined {
  return useQuery({ ...scratchViewQuery(sessionId), enabled: Boolean(sessionId), select }).data
}

/** The whole open session and its writer (for the /config dialog while it is open: it follows every change). */
export function useScratchSession(sessionId: string) {
  const view = useQuery({ ...scratchViewQuery(sessionId), enabled: Boolean(sessionId) })
  const write = useScratchWrite(sessionId)
  return { view, session: view.data?.session ?? null, write }
}
