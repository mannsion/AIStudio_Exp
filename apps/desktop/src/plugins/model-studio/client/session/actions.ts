import { useQueryClient } from '@tanstack/react-query'
import { useCallback, useMemo, useRef, useState } from 'react'
import { markUserEdit } from '~/components/bit'
import { errorMessage } from '~/lib/format'
import type { ComponentRef, ForgeRender, ForgeRenderSummary, ForgeSession } from '~/plugins/model-studio/contracts/types'
import type { ForgeQueueState } from '~/plugins/model-studio/server/context'
import { ablateForgeRender, dissectForgeRender, type ForgeSessionPatch, type ForgeSessionView, runForgeRenders, traceForgeRender, updateForgeSession } from '../api'

/** What the session screen and its modes can do; each reports a failure through `notice` instead of throwing. */
export type ForgeActions = {
  patch(patch: ForgeSessionPatch): Promise<void>
  run(count: number, reuseSeeds: boolean): Promise<void>
  trace(renderId: string): Promise<void>
  dissect(renderId: string, features?: string[]): Promise<void>
  ablate(renderId: string, mode: 'keep' | 'drop', selection: { signature?: string; components?: ComponentRef[] }): Promise<void>
  select(renderId: string | null): void
  /** A guarded call of anything else the modes do (a server function): its failure becomes the notice. */
  guard<T>(work: () => Promise<T>): Promise<T | undefined>
  notice: string | null
  dismiss(): void
}

/** Everything a mode draws from: the session as shown (rack and renders may be held back for Bit), the selected render in full, and the actions. */
export type ModeProps = {
  sessionId: string
  session: ForgeSession
  renders: ForgeRenderSummary[]
  /** the best render of the explore task as the view shows it (staged for Bit); undefined = the task's own */
  bestId?: string | null
  queue: ForgeQueueState
  render: ForgeRender | null
  actions: ForgeActions
  /** Opens the Save LoRA… dialog on a draft. */
  saveDraft: (draftId: string) => void
}

/** The session's actions: edits land in the cached session at once (a fader follows the pointer) and are written behind it. */
export function useForgeActions(sessionId: string, onSelect: (renderId: string | null) => void): ForgeActions {
  const queryClient = useQueryClient()
  const [notice, setNotice] = useState<string | null>(null)
  const key = useMemo(() => ['forge-session', sessionId], [sessionId])

  const guard = useCallback(async <T,>(work: () => Promise<T>): Promise<T | undefined> => {
    try { return await work() } catch (cause) { setNotice(errorMessage(cause)); return undefined }
  }, [])

  // edits go to the server one after another, in order, so it never ends on an older one; the newest edit wins on screen (a
  // reply to an older patch is not applied over a newer one), and anything that reads the session waits for them first
  const latest = useRef(0)
  const chain = useRef<Promise<void>>(Promise.resolve())
  const patch = useCallback((change: ForgeSessionPatch) => {
    const seq = ++latest.current
    // the user's own edit shows at once, never staged for Bit
    markUserEdit()
    queryClient.setQueryData<ForgeSessionView>(key, (view) => {
      if (!view) return view
      const { setup, ...rest } = change
      return { ...view, session: { ...view.session, ...rest, ...(setup ? { setup: { ...view.session.setup, ...setup } } : {}) } }
    })
    const sent = chain.current.then(async () => {
      try {
        const session = await updateForgeSession({ data: { sessionId, patch: change } })
        if (seq === latest.current) queryClient.setQueryData<ForgeSessionView>(key, (view) => view ? { ...view, session } : view)
      } catch (cause) {
        setNotice(errorMessage(cause))
        void queryClient.invalidateQueries({ queryKey: key })
      }
    })
    chain.current = sent
    return sent
  }, [queryClient, key, sessionId])
  const settled = useCallback(() => chain.current, [])

  return useMemo<ForgeActions>(() => ({
    patch,
    run: async (count, reuseSeeds) => { await settled(); await guard(() => runForgeRenders({ data: { sessionId, count, reuseSeeds } })); void queryClient.invalidateQueries({ queryKey: key }) },
    trace: async (renderId) => { await settled(); await guard(() => traceForgeRender({ data: { sessionId, renderId } })); void queryClient.invalidateQueries({ queryKey: key }) },
    dissect: async (renderId, features) => { await settled(); await guard(() => dissectForgeRender({ data: { sessionId, renderId, ...(features ? { features } : {}) } })); void queryClient.invalidateQueries({ queryKey: key }) },
    ablate: async (renderId, mode, selection) => { await settled(); await guard(() => ablateForgeRender({ data: { sessionId, renderId, mode, ...selection } })); void queryClient.invalidateQueries({ queryKey: key }) },
    select: onSelect,
    guard,
    notice,
    dismiss: () => setNotice(null),
  }), [patch, settled, guard, sessionId, queryClient, key, onSelect, notice])
}
