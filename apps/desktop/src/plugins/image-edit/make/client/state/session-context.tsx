import { resources } from '~/lib/events/resources'
import { applyImageRun } from '~/lib/image-runs/live'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { type ReactNode, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { useAgentBusy } from '~/components/agent-chat/agent-panel'
import {
  cancelScratchJob, getScratchJob, imageSessionQuery, rerunScratchImage, selectScratchImage, updateImageSession,
} from '~/plugins/image-edit/make/client/api'
import type { ImageJob } from '~/lib/image-runs/types'
import type { DraggedPicture } from '~/lib/pictures/types'
import { addPicturesToSession } from '~/plugins/image-edit/make/client/pictures'
import { usePluginHost, usePluginHostSelector } from '~/lib/plugins/host/context'
import { errorMessage } from '~/lib/format'
import { stableContext } from '~/lib/stable-context'
import { imagePlace, isMakePath } from '~/plugins/image-edit/contracts/paths'

/**
 * State of the open Make session (route /image/make/$sessionId): the
 * session document, its live image run and agent turn (both followed from
 * live events), and the actions the gallery and agent panel share.
 */
function useImageSessionState() {
  const host = usePluginHost()
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const place = imagePlace(pathname)
  const sessionId = place.part === 'make' ? place.id : ''
  const isImages = isMakePath(pathname)
  const queryClient = useQueryClient()

  const sessionResult = useQuery({ ...imageSessionQuery(sessionId), enabled: Boolean(sessionId) })
  const session = sessionId ? sessionResult.data ?? null : null

  // The image agent's session (its panel shares this query): gallery actions lock while it works.
  // only whether it works (gallery actions lock meanwhile), not every live update of its turn
  const agentRunning = useAgentBusy('image-scratchpad', sessionId)

  const job = useImageSessionJob(sessionId)
  const running = Boolean(job?.running)

  const refresh = useCallback(() => Promise.all([
    queryClient.invalidateQueries({ queryKey: ['image-session', sessionId] }),
    queryClient.invalidateQueries({ queryKey: ['scratch-images'] }),
    queryClient.invalidateQueries({ queryKey: ['image-sessions'] }),
  ]), [queryClient, sessionId])

  // A run that ends (or the next run of a batch starting) means a new image: refresh the gallery.
  const lastJob = useRef('')
  useEffect(() => {
    const key = job ? `${job.id}:${job.running}` : ''
    if (lastJob.current && key !== lastJob.current) void refresh()
    lastJob.current = key
  }, [job, refresh])
  const wasAgentRunning = useRef(false)
  useEffect(() => {
    if (wasAgentRunning.current && !agentRunning) void refresh()
    wasAgentRunning.current = agentRunning
  }, [agentRunning, refresh])

  const [busy, setBusy] = useState(false)
  const [actionError, setActionError] = useState<string | null>(null)
  /** Text for the agent's composer, set by gallery actions such as "Edit with the agent". */
  const [draft, setDraft] = useState<{ text: string; at: number } | null>(null)
  useEffect(() => { setActionError(null); setDraft(null) }, [sessionId])

  const act = useCallback(async <T,>(operation: () => Promise<T>): Promise<T | undefined> => {
    setBusy(true)
    setActionError(null)
    try {
      return await operation()
    } catch (error) {
      setActionError(errorMessage(error))
      return undefined
    } finally {
      setBusy(false)
    }
  }, [])

  const actions = useMemo(() => ({
    rename: (name: string) => act(async () => {
      const current = sessionResult.data
      if (!current || !name.trim() || name.trim() === current.name) return
      queryClient.setQueryData(['image-session', sessionId], await updateImageSession({ data: { sessionId, expectedRevision: current.revision, name: name.trim() } }))
      void queryClient.invalidateQueries({ queryKey: ['image-sessions'] })
    }),
    /** The concept the session is for (what its images explore); saved as the revision guards every user-facing edit. */
    setConcept: (concept: string) => act(async () => {
      const current = sessionResult.data
      const next = concept.trim()
      if (!current || next === (current.concept ?? '').trim()) return
      queryClient.setQueryData(['image-session', sessionId], await updateImageSession({ data: { sessionId, expectedRevision: current.revision, concept: next } }))
      void queryClient.invalidateQueries({ queryKey: ['image-sessions'] })
    }),
    select: (imageId: string) => act(async () => {
      queryClient.setQueryData(['image-session', sessionId], await selectScratchImage({ data: { sessionId, imageId } }))
    }),
    /** Make the image current and hand the agent a started instruction. */
    editWithAgent: (imageId: string) => act(async () => {
      queryClient.setQueryData(['image-session', sessionId], await selectScratchImage({ data: { sessionId, imageId } }))
      host.docks.open('right')
      setDraft({ text: 'Edit the current image: ', at: Date.now() })
    }),
    rerun: (imageId: string, kind: 'replay' | 'variation') => act(async () => {
      queryClient.setQueryData(['scratch-job', sessionId], await rerunScratchImage({ data: { sessionId, imageId, kind } }))
      void refresh()
    }),
    /** Pictures dropped on the gallery or picked from imports become images of the session (copies; vision and judge are kept, not run again). */
    addPictures: (items: DraggedPicture[]) => act(async () => {
      const problem = await addPicturesToSession(queryClient, sessionId, items)
      if (problem) throw new Error(problem)
    }),
    cancelRun: () => act(async () => { queryClient.setQueryData(['scratch-job', sessionId], await cancelScratchJob({ data: { sessionId } })) }),
  }), [act, queryClient, refresh, sessionId, sessionResult.data])

  const clearActionError = useCallback(() => setActionError(null), [])
  const sessionError = sessionResult.error
  const sessionPending = sessionResult.isPending
  const refetchSession = useCallback(() => { void queryClient.refetchQueries({ queryKey: ['image-session', sessionId] }) }, [queryClient, sessionId])

  // Stable value identity so consumers (gallery, agent panel, tree, tab label) don't re-render on every tick: no live job
  // (each progress step is a new object; the progress tile reads it with useImageSessionJob) and no query result object
  // (new on every fetch state change), only `running` and the session's own fields.
  return useMemo(() => ({
    isImages, sessionId, session, sessionError, sessionPending, refetchSession, agentRunning, running,
    busy, actionError, clearActionError, draft, refresh, ...actions,
  }), [isImages, sessionId, session, sessionError, sessionPending, refetchSession, agentRunning, running, busy, actionError, clearActionError, draft, refresh, actions])
}

/** The session's live image run (the agent's too): every change arrives as an `image.run` event and becomes this query's data. */
export function useImageSessionJob(sessionId: string): ImageJob | null {
  const result = useQuery({
    queryKey: ['scratch-job', sessionId],
    queryFn: () => getScratchJob({ data: { sessionId } }),
    enabled: Boolean(sessionId),
    meta: { reads: [resources.run(sessionId)], apply: applyImageRun },
  })
  return result.data ?? null
}

export type ImageSessionWorkspace = ReturnType<typeof useImageSessionState>
const ImageSessionContext = stableContext<ImageSessionWorkspace | null>('image-session', null)

export function ImageSessionProvider({ children }: { children: ReactNode }) {
  const value = useImageSessionState()
  return <ImageSessionContext.Provider value={value}>{children}</ImageSessionContext.Provider>
}

export function useImageSession() {
  const value = useContext(ImageSessionContext)
  if (!value) throw new Error('useImageSession must be used inside ImageSessionProvider.')
  return value
}
