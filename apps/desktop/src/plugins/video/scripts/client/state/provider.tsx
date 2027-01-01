import { useQuery, useQueryClient } from '@tanstack/react-query'
import { type ReactNode, useCallback, useEffect, useMemo, useRef, useSyncExternalStore } from 'react'
import { errorMessage } from '~/lib/format'
import { usePluginHost } from '~/lib/plugins/host/context'
import type { ScriptsItem, ScriptsView } from '../../contracts/types'
import type { DerivedShot } from '../../domain/derive'
import { notify } from '../kit/notices'
import { scriptsCalls } from '../calls'
import { refreshScriptsList, refreshScriptsView, scriptsViewQuery } from '../queries'
import { type ScriptsActions, SessionContext, StateContext, type StateContextValue } from './context'
import { DeriveCache, indexItems, staleDrawings } from './derive-cache'
import { parseRemembered, readSessionKey } from './remembered'
import { jobShape, knowsJobs, subscribeJobShape } from './stores'
import { uploadScriptsFiles } from './upload'

const NO_ITEMS: ScriptsItem[] = []
const noStale = () => null

/** A signature of the pool: what derivation reads of the items (their id, revision and state), so a read that changed none keeps the derivation. */
const poolSignature = (items: readonly ScriptsItem[]) => items.map((item) => `${item.id}.${item.rev}.${item.state}.${item.key ?? ''}`).join('|')

/**
 * Loads one session's view and gives the parts under it the two contexts (context.ts), each value a new object only when what it
 * carries changed. The view is the cached session document and pool items (queries.ts) with the runs' shape as its `jobs`; a run's
 * progress never reaches it (`useJob` reads that). The derived shots (domain/derive.ts) are made again only when the session's
 * revision or an item's revision, state or key changes, and then only the shots that read what changed (derive-cache.ts). The actions are the service's operations bound to this session and the
 * view in front, made once; each reads the view again once it is done, and a failure becomes a notice, never an exception.
 */
export function ScriptsProvider({ sessionId, children }: { sessionId: string; children: ReactNode }) {
  const host = usePluginHost()
  const queryClient = useQueryClient()
  const query = useQuery(scriptsViewQuery(sessionId))
  const data = query.data
  const error = query.error ? errorMessage(query.error) : data === null ? 'This script no longer exists.' : null

  // the runs' shape: the view's `jobs`, the same list while runs only make progress
  const subscribeShape = useCallback((listener: () => void) => subscribeJobShape(sessionId, listener), [sessionId])
  const readShape = useCallback(() => jobShape(sessionId), [sessionId])
  const jobs = useSyncExternalStore(subscribeShape, readShape, readShape)
  const view = useMemo<ScriptsView | null>(() => data ? { ...data, jobs } : null, [data, jobs])

  // a hot update gave the page a new, empty runs store while the view stayed cached: one more read fills it
  useEffect(() => {
    if (data !== undefined && !knowsJobs(sessionId)) refreshScriptsView(queryClient, sessionId)
  }, [data, queryClient, sessionId])

  const session = view?.session ?? null
  const items = view?.items
  const latest = useRef({ session, items })
  latest.current = { session, items }
  // the workspace's NSFW setting decides which LoRAs a shot runs with, so it is part of what the derivation reads
  const adult = view?.adultContent === true
  const signature = session && items ? `${session.id}.${session.revision}.${poolSignature(items)}.${adult ? 'adult' : ''}` : ''
  // eslint-disable-next-line react-hooks/exhaustive-deps -- the signature is what changes; the latest values are read through the ref
  const cache = useRef<DeriveCache | null>(null)
  const derived = useMemo(() => {
    if (!latest.current.session || !latest.current.items) return new Map<string, DerivedShot>()
    try {
      cache.current ??= new DeriveCache()
      return cache.current.derive(latest.current.session, latest.current.items, { adult })
    } catch (error) {
      // a derivation that breaks on one odd shot leaves the page open on the script as written, never a crashed plugin
      console.error('[scripts] the script could not be derived', error)
      return new Map<string, DerivedShot>()
    }
  }, [signature])

  const actions = useMemo<ScriptsActions>(() => {
    const area = () => parseRemembered<string>(readSessionKey(host, sessionId, 'view'), 'script')
    /** An action: the view and the list are read again once it is done, whether it worked or not; a failure shows as a notice. */
    const make = async (title: string, work: (area: string) => Promise<unknown>): Promise<void> => {
      try { await work(area()) } catch (cause) { notify(title, errorMessage(cause)) } finally {
        refreshScriptsView(queryClient, sessionId)
        refreshScriptsList(queryClient)
      }
    }
    return {
      change: (change) => make('Could not save the change', (a) => scriptsCalls.change(sessionId, change, a)),
      changes: (changes) => make('Could not save the changes', (a) => scriptsCalls.changes(sessionId, changes, a)),
      draw: (input) => make('Could not draw', (a) => scriptsCalls.draw(sessionId, input, a)),
      editDrawing: (input) => make('Could not change the drawing', (a) => scriptsCalls.editDrawing(sessionId, input, a)),
      drawSheet: (input) => make('Could not draw the views', (a) => scriptsCalls.drawSheet(sessionId, input, a)),
      composeFrame: (input) => make('Could not make the frame', (a) => scriptsCalls.composeFrame(sessionId, input, a)),
      render: (input) => make('Could not render', (a) => scriptsCalls.render(sessionId, input, a)),
      rerun: (shotId) => make('Could not render the shot', (a) => scriptsCalls.render(sessionId, { shots: [shotId], takes: 1 }, a)),
      finish: (input) => make('Could not finish the take', (a) => scriptsCalls.finish(sessionId, input, a)),
      stitch: (input) => make('Could not stitch the film', (a) => scriptsCalls.stitch(sessionId, input, a)),
      cancel: (itemId) => make('Could not stop it', (a) => scriptsCalls.cancel(sessionId, itemId, a)),
      removeItem: (itemId) => make('Could not remove it', (a) => scriptsCalls.removeItem(sessionId, itemId, a)),
      upload: (files, target) => make('Could not upload', () => uploadScriptsFiles(sessionId, files, target)),
      stopAll: () => make('Could not stop', async (a) => {
        const { stopped, drive } = await scriptsCalls.stopAll(sessionId, a)
        notify('Stopped', [drive ? 'the drive and Bit' : 'Bit', stopped ? `${stopped} running or queued` : 'nothing was being made'].join(', '))
      }),
    }
  }, [host, queryClient, sessionId])

  const list = items ?? NO_ITEMS
  const index = useMemo(() => indexItems(list), [list])
  const staleDrawing = useMemo(
    () => session ? staleDrawings(session, list, index.byId) : noStale,
    [session, list, index],
  )

  const sessionValue = useMemo(() => ({ sessionId, actions }), [sessionId, actions])
  const state = useMemo<StateContextValue>(
    () => ({ sessionId, view, session, items: list, index, derived, staleDrawing, actions, error }),
    [sessionId, view, session, list, index, derived, staleDrawing, actions, error],
  )
  return <SessionContext.Provider value={sessionValue}>
    <StateContext.Provider value={state}>{children}</StateContext.Provider>
  </SessionContext.Provider>
}
