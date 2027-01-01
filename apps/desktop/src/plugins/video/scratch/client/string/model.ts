import { withTabSession } from '~/lib/session/tab-session'
import { H3_FPS, h3Frames } from '~/lib/video/h3'
import { mediaUrl, takeFileUrl, type TakeFileKind } from '~/plugins/video/scratch/contracts/storage'
import type { ScratchSession, ScratchTake } from '~/plugins/video/scratch/contracts/types'
import { takeKey } from '../../domain/clip'
import { CONTINUE_FRAMES } from '../../domain/rows'
import { type ScratchData, useScratchSelect } from '../state/scratch-context'

/**
 * The string laid out in time, as the timeline draws it and the player plays it: one segment per row, end to end, each as long
 * as its chosen take (else what the row will render), a continuation shortened by the frames it repeats of the clip before it,
 * so the string's seconds are the stitched video's. It is made again only when the session or its takes change (a run's
 * progress never does), and every segment that did not change keeps its identity, so the timeline redraws only what changed.
 */

/** Seconds a continuation repeats of the clip before it, dropped where the two join. */
export const OVERLAP = CONTINUE_FRAMES / H3_FPS

/** ready: a chosen take; running: a take on its way and none chosen; failed: its newest take failed; empty: nothing yet. */
export type SegmentState = 'ready' | 'running' | 'failed' | 'empty'

/** A row's chosen take as the string shows it (`aspect`: its canvas, width over height). */
export type StringTake = { id: string; number: number; version: number; poster: boolean; last: boolean; aspect: number }

export type Segment = {
  rowId: string
  /** The row's number, from 1. */
  number: number
  /** Where it starts in the string and how long it plays there, in seconds. */
  start: number
  length: number
  /** Seconds skipped at its clip's start: a continuation's repeated opening (0 for a plain cut). */
  trim: number
  /** It continues the row above (the two join on the repeated frames); false: a plain cut. */
  continued: boolean
  /** Its chosen take continues a take the row above no longer uses. */
  stale: boolean
  state: SegmentState
  take: StringTake | null
  /** The row's newest take still waiting or rendering (its live run), null when none. */
  run: string | null
  /** "Row 12 · 5.2 s · take 3": its tooltip and its name for screen readers. */
  label: string
}

export type StringModel = {
  segments: readonly Segment[]
  /** Each segment's end in the string, for finding the segment at a time (`segmentAt`). */
  ends: Float64Array
  /** The string's length in seconds. */
  total: number
  /** A row's index by its id. */
  index: ReadonlyMap<string, number>
  /** How many rows have a chosen take (what the player can play). */
  playable: number
}

const busy = (take: ScratchTake) => take.state === 'queued' || take.state === 'running'
const lengthText = (seconds: number) => `${Number(seconds.toFixed(1))} s`

const sameTake = (a: StringTake | null, b: StringTake | null) =>
  a === b || (a !== null && b !== null && a.id === b.id && a.number === b.number && a.version === b.version && a.poster === b.poster && a.last === b.last && a.aspect === b.aspect)

const sameSegment = (a: Segment, b: Segment) =>
  a.rowId === b.rowId && a.number === b.number && a.start === b.start && a.length === b.length && a.trim === b.trim && a.continued === b.continued &&
  a.stale === b.stale && a.state === b.state && a.run === b.run && a.label === b.label && sameTake(a.take, b.take)

function build(session: ScratchSession, takes: readonly ScratchTake[], previous: StringModel | null): StringModel {
  const byId = new Map<string, ScratchTake>()
  // each row's newest take, and its newest one still waiting or rendering
  const newest = new Map<string, ScratchTake>()
  const live = new Map<string, ScratchTake>()
  for (const take of takes) {
    byId.set(take.id, take)
    if (!take.rowId) continue
    const last = newest.get(take.rowId)
    if (!last || take.number > last.number) newest.set(take.rowId, take)
    const running = live.get(take.rowId)
    if (busy(take) && (!running || take.number > running.number)) live.set(take.rowId, take)
  }
  const rows = session.rows
  const segments: Segment[] = []
  const ends = new Float64Array(rows.length)
  const index = new Map<string, number>()
  let at = 0
  let playable = 0
  let above: ScratchTake | null = null
  let unchanged = previous !== null && previous.segments.length === rows.length
  rows.forEach((row, i) => {
    const chosen = row.chosenTakeId ? byId.get(row.chosenTakeId) : undefined
    const take = chosen?.state === 'ready' ? chosen : null
    // a row not rendered yet will continue the row above (as the server renders it), unless it opens a new scene (a cut)
    const opens = i === 0 || row.fresh === true
    const continued = take ? take.clip.continueFrom !== null : !opens
    const seconds = take ? take.seconds ?? take.frames / H3_FPS : h3Frames(row.seconds) / H3_FPS
    const trim = continued ? Math.min(OVERLAP, seconds / 2) : 0
    const length = seconds - trim
    const running = live.get(row.id) ?? null
    const latest = newest.get(row.id) ?? null
    const from = take?.clip.continueFrom ?? null
    // a new scene's take that continued a take, or a continuing row's take that continued nothing (or another take), is out of date
    const stale = i > 0 && session.kind !== 'test' && (opens ? from !== null : from === null ? take !== null : !above || from.key !== takeKey(above.id))
    const state: SegmentState = take ? 'ready' : running ? 'running' : latest?.state === 'failed' ? 'failed' : 'empty'
    const work = running ? `take ${running.number} ${running.state === 'queued' ? 'waiting' : 'rendering'}` : null
    const what = take ? `take ${take.number}${work ? ` · ${work}` : ''}` : work ?? (latest?.state === 'failed' ? `take ${latest.number} failed` : 'not rendered')
    const made: Segment = {
      rowId: row.id, number: i + 1, start: at, length, trim, continued, stale, state, run: running?.id ?? null,
      take: take ? { id: take.id, number: take.number, version: take.timings.finishedAt ?? 0, poster: take.files.poster, last: take.files.last, aspect: take.clip.width / Math.max(1, take.clip.height) } : null,
      label: `Row ${i + 1}${i > 0 && opens ? ' · new scene' : ''} · ${lengthText(seconds)} · ${what}${stale ? (opens ? ' · made before it was a new scene' : ` · not made from the take row ${i} uses`) : ''}`,
    }
    const old = previous?.segments[i]
    const segment = old && sameSegment(old, made) ? old : made
    if (segment !== old) unchanged = false
    segments.push(segment)
    at += length
    ends[i] = at
    index.set(row.id, i)
    if (take) playable += 1
    above = take
  })
  if (unchanged && previous) return previous
  return { segments, ends, total: at, index, playable }
}

let cache: { sessionId: string; session: ScratchSession; takes: readonly ScratchTake[]; model: StringModel } | null = null

/** The string of the session the data holds: the same model while the session and its takes are the same. */
export function stringOf(data: ScratchData): StringModel {
  if (cache && cache.session === data.session && cache.takes === data.takes) return cache.model
  const model = build(data.session, data.takes, cache?.sessionId === data.sessionId ? cache.model : null)
  cache = { sessionId: data.sessionId, session: data.session, takes: data.takes, model }
  return model
}

/** The string (re-renders only when a segment changed). */
export const useStringModel = (): StringModel => useScratchSelect(stringOf)

/** The index of the segment at `seconds` (the last one at or past the end, -1 when there is none). */
export function segmentAt(model: StringModel, seconds: number): number {
  const { ends } = model
  let low = 0
  let high = ends.length - 1
  if (high < 0) return -1
  while (low < high) {
    const middle = (low + high) >> 1
    if (ends[middle] > seconds) high = middle
    else low = middle + 1
  }
  return low
}

/** A take's file as this tab fetches it. */
export const takeSrc = (sessionId: string, take: Pick<StringTake, 'id' | 'version'>, file: TakeFileKind) =>
  withTabSession(takeFileUrl(sessionId, take.id, file, take.version ? { version: take.version } : {}))

/** A bin item's file as this tab fetches it (`thumb`: its poster; `download`: sent as a download). */
export const mediaSrc = (sessionId: string, mediaId: string, options: { thumb?: boolean; download?: boolean } = {}) => withTabSession(mediaUrl(sessionId, mediaId, options))

/**
 * A time as the transport shows it: 0:12.4, 1:44.0; an hour and over 1:02:03.4. `tenths: false` drops the tenths, `round`
 * rounds to them instead of cutting (a length, not a playhead).
 */
export function clockText(seconds: number, options: { tenths?: boolean; round?: boolean } = {}): string {
  const tenths = Math.max(0, options.round ? Math.round(seconds * 10) : Math.floor(seconds * 10 + 1e-6))
  const whole = Math.floor(tenths / 10)
  const hours = Math.floor(whole / 3600)
  const minutes = Math.floor(whole / 60) % 60
  const clock = hours ? `${hours}:${String(minutes).padStart(2, '0')}:${String(whole % 60).padStart(2, '0')}` : `${minutes}:${String(whole % 60).padStart(2, '0')}`
  return options.tenths === false ? clock : `${clock}.${tenths % 10}`
}
