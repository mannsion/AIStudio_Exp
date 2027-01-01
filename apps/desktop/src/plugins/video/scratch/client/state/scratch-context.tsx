import type { H3Run } from '~/plugins/video/scratch/domain/h3run'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import type { DraggedPicture } from '~/lib/pictures/types'
import { showPendingFirst } from '../rows/pending-first'
import { type ReactNode, useContext, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { markUserEdit } from '~/components/bit'
import type { ImageJob } from '~/lib/image-runs/types'
import { stableContext } from '~/lib/stable-context'
import type { H3Words } from '~/lib/video/types'
import type { MediaItem, ScratchChange, ScratchCheckpoint, ScratchMode, ScratchRow, ScratchSession, ScratchTake, ScratchVideo, ScratchView } from '~/plugins/video/scratch/contracts/types'
import { takeKey } from '../../domain/clip'
import type { PlaceOptions } from '../../domain/place'
import type { PlaceRole } from '../../contracts/targets'
import { useScratchConfig } from '../agent'
import { scratchListQuery, scratchModesQuery, scratchVideoOptionsQuery, scratchViewQuery } from '../api'
import { scratchCalls } from '../calls'
import { planEqual, planRow, type RowPlan } from '../rows/plan'
import { errorMessage } from '~/lib/format'
import { flushRowWords } from '../words/words-context'
import type { RowTab, ScratchState } from './scratch-state'

/**
 * The open session as the page reads it, in one small store outside React state: each part of the page subscribes to exactly
 * what it shows (`useScratchRow(id)`, `useScratchSelect`, `useScratchJob`) and re-renders only when that changes, so a row being
 * typed in redraws that row alone and a thousand rows stay as quick as one. A run's progress reaches only its own ring. The
 * actions (`useScratchActions`) read the store when they run, so they keep one identity for the page's life.
 */
export type ScratchData = {
  sessionId: string
  session: ScratchSession
  /** The remembered view state (each row's Details tab, the row whose Details are open, the selection, the scroll). */
  state: ScratchState
  /** The session's pictures, videos and audio by id, and as they came (oldest first). */
  media: ReadonlyMap<string, MediaItem>
  mediaList: readonly MediaItem[]
  /** The session's takes, newest first. */
  takes: readonly ScratchTake[]
  /** Each row's place in the string (0-based), by row id. */
  rowIndex: ReadonlyMap<string, number>
  /** The takes by id, and each row's takes (newest first) by row id. */
  takeById: ReadonlyMap<string, ScratchTake>
  rowTakes: ReadonlyMap<string, readonly ScratchTake[]>
  /** The live runs by owner (a take or a media item). */
  jobs: ReadonlyMap<string, ImageJob>
  modes: readonly ScratchMode[]
  /** H3Test's Auto run (server-driven), null when none was started. */
  run: H3Run | null
  checkpoints: readonly ScratchCheckpoint[]
  error: string | null
  /** A short line of good news shown for a few seconds. */
  notice: string | null
}

export type ScratchActions = {
  /** The session's id: one page shows one session for its whole life. */
  sessionId: string
  /** The data as it is now, read at the moment of an event (a key press), never subscribed. */
  read(): ScratchData
  /**
   * A user mutation: marked as the user's, run in order, the session read again after, a failure in the page's error line.
   * `reread: false` leaves the session alone for work that answers with what changed and puts it in the view itself.
   */
  run<T>(work: () => Promise<T>, options?: { reread?: boolean }): Promise<T | undefined>
  /** One change to the session; resolves true once it went through (a refusal shows as the page's error). */
  change(change: ScratchChange): Promise<boolean>
  setVideo(patch: Partial<ScratchVideo>): Promise<boolean>
  /** Changes some of a row (its words, length, seed, sound, first picture). */
  setRow(rowId: string, row: Partial<Omit<ScratchRow, 'id'>>): Promise<boolean>
  /** Adds a row (after `after`, else at the end, with `words` when given); resolves with its id, null when it was refused. */
  addRow(after?: string | null, words?: Partial<H3Words>): Promise<string | null>
  removeRow(rowId: string): Promise<boolean>
  moveRow(rowId: string, to: number): Promise<boolean>
  /** Queues takes of a row, after saving what was just typed in it (a refusal shows as the page's error). */
  render(rowId: string, options?: { variations?: number; seed?: number | null }): Promise<void>
  chooseTake(rowId: string, takeId: string): Promise<void>
  stitch(): Promise<void>
  /** Copies pictures of the app (dropped or picked) into the session's bin, keeping their metadata. */
  receivePictures(items: readonly DraggedPicture[]): Promise<MediaItem[]>
  /** Puts a dropped or picked picture on a row's first frame (copied into the bin first). */
  setFirst(rowId: string, items: readonly DraggedPicture[]): Promise<void>
  /** Puts a bin item on a row (a role: last, guide, picture, video, audio, audio_at, control…); a refusal shows as the page's error. */
  place(rowId: string, mediaId: string, role: PlaceRole, options?: PlaceOptions): Promise<boolean>
  /** Copies dropped or picked pictures into the bin, then puts each on the row in `role` (the first only for single-slot roles). */
  placePictures(rowId: string, items: readonly DraggedPicture[], role: PlaceRole, options?: PlaceOptions): Promise<boolean>
  /** Takes an input off a row (`index` for the lists: guides, pictures, videos, audios). */
  unplace(rowId: string, role: PlaceRole, index?: number): Promise<boolean>
  /** Moves a guide picture to another second. */
  retimeGuide(rowId: string, index: number, at: number): Promise<boolean>
  /** Draws a picture from words for a row's first frame. */
  makeFirst(rowId: string, prompt: string): Promise<void>
  openConfig(): void
  setError(message: string | null): void
  notify(message: string): void
  /** Opens a row's Details (at `tab`, else the tab it had); remembered until it is closed. */
  openDetails(rowId: string, tab?: RowTab): void
  closeDetails(): void
  setRowTab(rowId: string, tab: RowTab): void
  setRowView: ScratchState['setRowView']
}

type Store = { get(): ScratchData; set(data: ScratchData): void; subscribe(listener: () => void): () => void }

function createStore(initial: ScratchData): Store {
  let data = initial
  const listeners = new Set<() => void>()
  return {
    get: () => data,
    set(next) {
      if (next === data) return
      data = next
      for (const listener of listeners) listener()
    },
    subscribe(listener) {
      listeners.add(listener)
      return () => { listeners.delete(listener) }
    },
  }
}

const StoreContext = stableContext<Store | null>('video.scratch.store', null)
const ActionsContext = stableContext<ScratchActions | null>('video.scratch.actions', null)

function useStore(): Store {
  const store = useContext(StoreContext)
  if (!store) throw new Error('Scratch views need an open session.')
  return store
}

/** The page's actions: one identity for the page's life (they read the latest data when they run). */
export function useScratchActions(): ScratchActions {
  const actions = useContext(ActionsContext)
  if (!actions) throw new Error('Scratch views need an open session.')
  return actions
}

/**
 * A value derived from the session data; the caller re-renders only when it changes (`equal`, `Object.is` by default: return
 * primitives, values the data keeps, or pass `shallowEqual` for a fresh list or object).
 */
export function useScratchSelect<T>(select: (data: ScratchData) => T, equal: (a: T, b: T) => boolean = Object.is): T {
  const store = useStore()
  // keyed by the data and the selector: a selector over new props (another row) is asked again, and an equal answer keeps its identity
  const cache = useRef<{ data: ScratchData; select: (data: ScratchData) => T; value: T } | null>(null)
  const read = () => {
    const data = store.get()
    const last = cache.current
    if (last && last.data === data && last.select === select) return last.value
    const value = select(data)
    const kept = last && equal(last.value, value) ? last.value : value
    cache.current = { data, select, value: kept }
    return kept
  }
  return useSyncExternalStore(store.subscribe, read, read)
}

/** Some fields of the session data; the caller re-renders only when one of them changes. */
export function useScratchData<K extends keyof ScratchData>(...keys: K[]): Pick<ScratchData, K> {
  return useScratchSelect((data) => {
    const picked = {} as Pick<ScratchData, K>
    for (const key of keys) picked[key] = data[key]
    return picked
  }, shallowEqual)
}

/** The live run of a take or a media item (re-renders only when that run changes). */
export function useScratchJob(ownerId: string): ImageJob | undefined {
  return useScratchSelect((data) => data.jobs.get(ownerId))
}

/** A row by id (undefined once it is gone). */
export const rowOf = (data: ScratchData, rowId: string): ScratchRow | undefined => {
  const index = data.rowIndex.get(rowId)
  return index === undefined ? undefined : data.session.rows[index]
}

/** The ready take a row uses: its chosen one when ready, else none (domain/rows.ts `chosenTake`, by id). */
export const chosenOf = (data: ScratchData, row: ScratchRow): ScratchTake | null => {
  const take = row.chosenTakeId ? data.takeById.get(row.chosenTakeId) : undefined
  return take?.state === 'ready' ? take : null
}

/** One row of the string (re-renders only when that row changes; undefined once it is gone). */
export function useScratchRow(rowId: string): ScratchRow | undefined {
  return useScratchSelect((data) => rowOf(data, rowId))
}

const NO_TAKES: readonly ScratchTake[] = []

/** A row's takes, newest first (the same list while none of them changes). */
export function useRowTakes(rowId: string): readonly ScratchTake[] {
  return useScratchSelect((data) => data.rowTakes.get(rowId) ?? NO_TAKES, shallowEqual)
}

/** The ready take a row uses (null: none chosen or finished). */
export function useChosenTake(rowId: string): ScratchTake | null {
  return useScratchSelect((data) => {
    const row = rowOf(data, rowId)
    return row ? chosenOf(data, row) : null
  })
}

/** The take of a row the queue is busy with: the newest one waiting or rendering. */
export function useRowBusyTake(rowId: string): ScratchTake | null {
  return useScratchSelect((data) => data.rowTakes.get(rowId)?.find((take) => take.state === 'queued' || take.state === 'running') ?? null)
}

/** Whether the row's chosen take was made from a take its row above no longer uses, or before it became or stopped being a new scene (domain/rows.ts `continuesStale`). */
export function useRowStale(rowId: string): boolean {
  return useScratchSelect((data) => {
    const index = data.rowIndex.get(rowId)
    if (!index || data.session.kind === 'test') return false
    const row = data.session.rows[index]!
    const own = chosenOf(data, row)
    if (!own) return false
    if (row.fresh === true) return own.clip.continueFrom !== null
    if (!own.clip.continueFrom) return true
    const source = chosenOf(data, data.session.rows[index - 1]!)
    return !source || own.clip.continueFrom.key !== takeKey(source.id)
  })
}

export type RowStatus = 'none' | 'queued' | 'running' | 'ready' | 'failed'

/** Where a row stands: a take rendering or waiting, its chosen take ready, its newest take failed, or nothing yet. */
export function useRowStatus(rowId: string): RowStatus {
  return useScratchSelect((data) => {
    const takes = data.rowTakes.get(rowId) ?? NO_TAKES
    if (takes.some((take) => take.state === 'running')) return 'running'
    if (takes.some((take) => take.state === 'queued')) return 'queued'
    const row = rowOf(data, rowId)
    if (row && chosenOf(data, row)) return 'ready'
    const newest = takes[0]
    return newest && (newest.state === 'failed' || newest.state === 'cancelled') ? 'failed' : 'none'
  })
}

/** The plans of the rows for one state of the data: the rows on screen, the toolbar and the tabs share them. */
let plans: { session: ScratchSession; takes: readonly ScratchTake[]; checkpoints: readonly ScratchCheckpoint[]; modes: readonly ScratchMode[]; byRow: Map<string, RowPlan | null> } | null = null

/**
 * What a row will be made from and what keeps it from rendering (the session's planner, as the server runs it), made once per
 * state of what it reads: a run's progress changes the data many times a second and plans nothing again.
 */
export function rowPlanOf(data: ScratchData, rowId: string): RowPlan | null {
  if (!plans || plans.session !== data.session || plans.takes !== data.takes || plans.checkpoints !== data.checkpoints || plans.modes !== data.modes) {
    plans = { session: data.session, takes: data.takes, checkpoints: data.checkpoints, modes: data.modes, byRow: new Map() }
  }
  const known = plans.byRow.get(rowId)
  if (known !== undefined) return known
  const row = rowOf(data, rowId)
  const value = row ? planRow(data.session, row, data.takes as ScratchTake[], { checkpoints: data.checkpoints, modes: data.modes }) : null
  plans.byRow.set(rowId, value)
  return value
}

/** A row's plan (re-renders only when what it says changes). */
export function useRowPlan(rowId: string): RowPlan | null {
  return useScratchSelect((data) => rowPlanOf(data, rowId), (a, b) => a === b || (a !== null && b !== null && planEqual(a, b)))
}

/** Equal when two arrays hold the same items, or two objects the same values, in the same places. */
export function shallowEqual<T>(a: T, b: T): boolean {
  if (Object.is(a, b)) return true
  if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return false
  if (Array.isArray(a)) return Array.isArray(b) && a.length === b.length && a.every((item, i) => Object.is(item, b[i]))
  const keys = Object.keys(a)
  return keys.length === Object.keys(b).length && keys.every((key) => Object.is((a as Record<string, unknown>)[key], (b as Record<string, unknown>)[key]))
}

const NO_MODES: readonly ScratchMode[] = []
const NO_CHECKPOINTS: readonly ScratchCheckpoint[] = []
/** The installed H3 checkpoints, all the provider reads of the video options (the query's other fields never redraw it). */
const selectCheckpoints = (options: { checkpoints: ScratchCheckpoint[] }) => options.checkpoints

/** The takes by id and by row (each row's newest first, as the view lists them). */
function indexTakes(takes: readonly ScratchTake[]) {
  const byId = new Map<string, ScratchTake>()
  const byRow = new Map<string, ScratchTake[]>()
  for (const take of takes) {
    byId.set(take.id, take)
    if (!take.rowId) continue
    const list = byRow.get(take.rowId)
    if (list) list.push(take)
    else byRow.set(take.rowId, [take])
  }
  return { byId, byRow: byRow as ReadonlyMap<string, readonly ScratchTake[]> }
}

export function ScratchProvider({ sessionId, view, state, children }: { sessionId: string; view: ScratchView; state: ScratchState; children: ReactNode }) {
  const queryClient = useQueryClient()
  const modesQuery = useQuery(scratchModesQuery())
  const checkpointsQuery = useQuery({ ...scratchVideoOptionsQuery(), select: selectCheckpoints })
  const [, setBusy] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const config = useScratchConfig(sessionId)

  const session = view.session
  const media = useMemo(() => new Map(view.media.map((item) => [item.id, item])), [view.media])
  const rowIndex = useMemo(() => new Map(session.rows.map((row, index) => [row.id, index])), [session.rows])
  const takeIndex = useMemo(() => indexTakes(view.takes), [view.takes])
  const modes = modesQuery.data ?? NO_MODES
  const checkpoints = checkpointsQuery.data ?? NO_CHECKPOINTS
  const jobs = useMemo(() => {
    const map = new Map<string, ImageJob>()
    // the newest run of an owner wins (a take's retry, a picture redrawn)
    for (const job of view.jobs) { const had = map.get(job.ownerId); if (!had || job.startedAt >= had.startedAt) map.set(job.ownerId, job) }
    return map
  }, [view.jobs])

  // `busy` is the provider's own, never part of the data: it flips twice for every change, and carrying it here gave the whole
  // page a new data object (and every selector a fresh run) each time something was saved
  const data = useMemo<ScratchData>(() => ({
    sessionId, session, state, media, mediaList: view.media, takes: view.takes, run: view.run ?? null, rowIndex, takeById: takeIndex.byId, rowTakes: takeIndex.byRow,
    jobs, modes, checkpoints, error, notice,
  }), [sessionId, session, state, media, view.media, view.takes, view.run, rowIndex, takeIndex, jobs, modes, checkpoints, error, notice])

  const [store] = useState(() => createStore(data))
  // the subscribers re-render before the page paints, each only for what it picked
  useLayoutEffect(() => { store.set(data) }, [store, data])

  const openConfig = useRef(config.open)
  openConfig.current = config.open

  const actions = useMemo<ScratchActions>(() => {
    const chain = { current: Promise.resolve() as Promise<unknown> }
    let noticeTimer = 0
    const run = async <T,>(work: () => Promise<T>, options: { reread?: boolean } = {}): Promise<T | undefined> => {
      setBusy((count) => count + 1)
      setError(null)
      // the user's own change shows at once, as it goes out and as it comes back
      markUserEdit()
      const turn = chain.current.then(work, work)
      chain.current = turn.catch(() => undefined)
      try { return await turn } catch (cause) { setError(errorMessage(cause)); return undefined } finally {
        markUserEdit()
        setBusy((count) => count - 1)
        // `reread: false` for work that hands back what changed and puts it in the view itself
        if (options.reread !== false) void queryClient.invalidateQueries({ queryKey: scratchViewQuery(sessionId).queryKey })
        void queryClient.invalidateQueries({ queryKey: scratchListQuery().queryKey })
      }
    }
    const notify = (message: string) => {
      setNotice(message)
      window.clearTimeout(noticeTimer)
      noticeTimer = window.setTimeout(() => setNotice(null), 4000)
    }
    /**
     * One change to the session. The server answers with the session as it now stands, so that is put straight into the view the
     * page reads instead of reading the whole session again: a re-read lists and parses every take and media document of the test,
     * which is what made a change wait. What the change did to the takes and media (a row removed with its takes) comes back
     * through the session's own file events, which the view query already follows.
     */
    const change = async (next: ScratchChange) => {
      const session = await run(() => scratchCalls.change(sessionId, next), { reread: false })
      if (!session) return false
      queryClient.setQueryData(scratchViewQuery(sessionId).queryKey, (current: ScratchView | null | undefined) => current ? { ...current, session } : current)
      return true
    }
    const setRow = (rowId: string, row: Partial<Omit<ScratchRow, 'id'>>) => change({ kind: 'row', rowId, row })
    const receivePictures = async (items: readonly DraggedPicture[]): Promise<MediaItem[]> =>
      (await run(() => scratchCalls.importPictures(sessionId, items.map((item) => item.ref)))) ?? []
    return {
      sessionId,
      read: () => store.get(),
      run, change, setRow, receivePictures, notify,
      setVideo: (video) => change({ kind: 'video', video }),
      addRow: async (after, words) => {
        const made = await run(() => scratchCalls.change(sessionId, { kind: 'addRow', after: after ?? null, ...(words ? { words } : {}) }))
        if (!made) return null
        // the new row is the one right after `after`, else the last one
        const at = after ? made.rows.findIndex((row) => row.id === after) + 1 : made.rows.length - 1
        return made.rows[at]?.id ?? null
      },
      removeRow: (rowId) => change({ kind: 'removeRow', rowId }),
      moveRow: (rowId, to) => change({ kind: 'moveRow', rowId, to }),
      render: async (rowId, options) => {
        // what was just typed in the row goes out first: the save and this call run in order, and the server refuses a row that
        // cannot render, naming why
        flushRowWords(rowId)
        const made = await run(() => scratchCalls.renderRow(sessionId, rowId, { variations: store.get().session.video.variations, ...options }))
        if (made) notify(Array.isArray(made) && made.length > 1 ? `${made.length} takes queued` : 'Take queued')
      },
      chooseTake: async (rowId, takeId) => {
        await run(() => scratchCalls.chooseTake(sessionId, rowId, takeId))
      },
      stitch: async () => {
        const made = await run(() => scratchCalls.stitch(sessionId))
        if (made) notify('Stitching the string…')
      },
      setFirst: async (rowId, items) => {
        // the dropped picture shows in the row's box at once, while it is copied in
        const preview = items[0]?.thumbnailUrl
        const clear = preview ? showPendingFirst(rowId, preview) : null
        try {
          const picture = (await receivePictures(items.slice(0, 1))).find((item) => item.kind === 'picture')
          if (picture) await setRow(rowId, { first: picture.id })
        } finally {
          clear?.()
        }
      },
      place: async (rowId, mediaId, role, options) => (await run(async () => { await scratchCalls.placeInRow(sessionId, rowId, mediaId, role, options); return true })) === true,
      placePictures: async (rowId, items, role, options) => {
        const single = role !== 'picture' && role !== 'guide'
        const pictures = (await receivePictures(single ? items.slice(0, 1) : items)).filter((item) => item.kind === 'picture')
        if (!pictures.length) return false
        return (await run(async () => {
          for (const picture of pictures) await scratchCalls.placeInRow(sessionId, rowId, picture.id, role, options)
          return true
        })) === true
      },
      unplace: async (rowId, role, index) => (await run(async () => { await scratchCalls.unplaceInRow(sessionId, rowId, role, index); return true })) === true,
      retimeGuide: async (rowId, index, at) => (await run(async () => { await scratchCalls.retimeGuide(sessionId, rowId, index, at); return true })) === true,
      makeFirst: async (rowId, prompt) => {
        const { video } = store.get().session
        const made = await run(() => scratchCalls.makePicture(sessionId, { prompt, count: 1, aspect: `${video.size.width}:${video.size.height}` }))
        const picture = made?.find((item) => item.kind === 'picture')
        if (picture) { notify('Drawing the first frame…'); await setRow(rowId, { first: picture.id }) }
      },
      openConfig: () => openConfig.current(),
      setError,
      openDetails: (rowId, tab) => {
        const { state } = store.get()
        if (tab) state.setRowTab(rowId, tab)
        state.setDetails(rowId)
      },
      closeDetails: () => {
        // what was typed in the dialog goes out before it closes
        const open = store.get().state.details
        if (open) flushRowWords(open)
        store.get().state.setDetails(null)
      },
      setRowTab: (rowId, tab) => store.get().state.setRowTab(rowId, tab),
      setRowView: (key, value) => store.get().state.setRowView(key, value),
    }
  }, [queryClient, sessionId, store])

  return <StoreContext.Provider value={store}>
    <ActionsContext.Provider value={actions}>{children}{config.dialog}</ActionsContext.Provider>
  </StoreContext.Provider>
}
