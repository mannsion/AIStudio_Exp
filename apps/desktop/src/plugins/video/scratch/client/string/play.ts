import { useSyncExternalStore } from 'react'

/**
 * The string's playback, one small store outside React that the timeline, the toolbar's stitch controls and the floating player
 * share: whether the player is open and playing, what it plays, the row on screen. The time is kept apart: the player reports it
 * many times a second and only the playhead and the time readout follow it (`onTime`, written straight to the page), so nothing
 * re-renders per frame. A seek moves the playhead at once and the player follows (`onSeek`). One page plays at a time: another
 * session starts over (`attach`).
 */

/** What the player plays: the rows' chosen takes back to back, or a stitched video of the bin. */
export type PlaySource = { kind: 'takes' } | { kind: 'stitch'; mediaId: string }
export const TAKES: PlaySource = { kind: 'takes' }

export type PlayState = {
  sessionId: string
  open: boolean
  playing: boolean
  source: PlaySource
  /** The row on screen (null before anything played, and for a stitched video made of other takes). */
  rowId: string | null
  /** Whether the time is the string's: false for a stitched video made of other takes (the playhead hides). */
  mapped: boolean
  muted: boolean
}

const initial = (sessionId: string): PlayState => ({ sessionId, open: false, playing: false, source: TAKES, rowId: null, mapped: true, muted: false })
const sameSource = (a: PlaySource, b: PlaySource) => a.kind === 'takes' ? b.kind === 'takes' : b.kind === 'stitch' && a.mediaId === b.mediaId
const KEYS = Object.keys(initial('')) as (keyof PlayState)[]
const SERVER = initial('')

let state = initial('')
let time = 0
let dock: HTMLElement | null = null
const listeners = new Set<() => void>()
const timeListeners = new Set<(seconds: number) => void>()
const seekListeners = new Set<(seconds: number) => void>()
const dockListeners = new Set<() => void>()

function listen<T>(set: Set<T>, listener: T): () => void {
  set.add(listener)
  return () => { set.delete(listener) }
}

function update(patch: Partial<PlayState>) {
  const next = { ...state, ...patch }
  if (patch.source && sameSource(patch.source, state.source)) next.source = state.source
  if (KEYS.every((key) => next[key] === state[key])) return
  state = next
  for (const listener of listeners) listener()
}

function setTime(seconds: number) {
  if (seconds === time) return
  time = seconds
  for (const listener of timeListeners) listener(seconds)
}

function seek(seconds: number) {
  setTime(seconds)
  for (const listener of seekListeners) listener(seconds)
}

export const stringPlay = {
  get: (): PlayState => state,
  subscribe: (listener: () => void) => listen(listeners, listener),
  /** Where the playhead is, in the string's seconds. */
  time: () => time,
  onTime: (listener: (seconds: number) => void) => listen(timeListeners, listener),
  /** The player follows the seeks (the timeline's ruler, a double-clicked row). */
  onSeek: (listener: (seconds: number) => void) => listen(seekListeners, listener),
  /** The player says where it is: the playhead and the readout follow, nothing else. */
  report: setTime,
  /** Moves the playhead; the player follows. */
  seek,
  /** Opens the player on `source` and plays (from `from` seconds when given, else from the playhead). */
  start(source: PlaySource, from?: number) {
    update({ open: true, playing: true, source })
    if (from !== undefined) seek(from)
  },
  /** Opens the player on `source`, paused (a seek on the ruler shows its frame). */
  show(source: PlaySource) { update({ open: true, source }) },
  resume() { update({ playing: true }) },
  pause() { update({ playing: false }) },
  close() { update({ open: false, playing: false }) },
  /** The row on screen (the player says it every frame while a stitched video plays: only a change goes out). */
  setRow(rowId: string | null) { if (rowId !== state.rowId) update({ rowId }) },
  setMapped(mapped: boolean) { update({ mapped }) },
  setMuted(muted: boolean) { update({ muted }) },
  /** The page of `sessionId` owns the player; another session's page starts over, closed at the start. */
  attach(sessionId: string) {
    if (state.sessionId === sessionId) return
    state = initial(sessionId)
    for (const listener of listeners) listener()
    setTime(0)
  },
  /** Where the player floats: the timeline's dock above its right end. */
  dock: () => dock,
  onDock: (listener: () => void) => listen(dockListeners, listener),
  /** The timeline gives its dock; the returned release takes it back (only while it is still the dock). */
  attachDock(element: HTMLElement): () => void {
    dock = element
    for (const listener of dockListeners) listener()
    return () => {
      if (dock !== element) return
      dock = null
      for (const listener of dockListeners) listener()
    }
  },
}

/** A part of the play state (re-renders only when it changes: return a primitive or a value the state keeps). */
export function usePlay<T>(select: (state: PlayState) => T): T {
  return useSyncExternalStore(stringPlay.subscribe, () => select(state), () => select(SERVER))
}
