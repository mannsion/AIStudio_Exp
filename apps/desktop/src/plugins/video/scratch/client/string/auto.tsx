import { type QueryClient, useQuery, useQueryClient } from '@tanstack/react-query'
import { Repeat } from 'lucide-react'
import { memo, useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { useAgentBusy } from '~/components/agent-chat/agent-panel'
import { bitSay, useBitSettings } from '~/components/bit'
import { agentConversationQuery, agentLiveStateQuery, sendAgentMessage, stopAgentSession } from '~/lib/agents/api'
import { agentSessionId } from '~/lib/agents/catalog'
import { errorMessage } from '~/lib/format'
import { cn } from '~/lib/utils'
import { rowsWords, unwrittenRows } from '../../domain/script'
import { takeBusy } from '../../domain/view'
import { VIDEO_PROFILE } from '../agent/scratch-session'
import { scratchViewQuery } from '../api'
import { chosenOf, type ScratchData, useScratchActions, useScratchSelect } from '../state/scratch-context'

/**
 * Auto: Bit keeps the string going on his own, one row per turn, while the switch under the timeline is on. Whenever he is idle
 * and nothing renders, he is asked for the next step: lay out the script writer's script when it is new, render the first row
 * without a finished take (rows planned ahead, by the script or by him, are made in order), else add the row that carries the
 * story on from the last one, write its whole H3 prompt and render it. A script with rows planned and not written goes back to
 * the writer first, so Auto never stops short of the concept, and past the script's last row it goes on with the story. Each take
 * that finishes starts the next turn; a turn that starts no take, a failed take (rendered again) or a request that cannot be sent
 * is asked again, and Auto stops by itself only after RETRIES of them in a row. Off: Bit stops (his turn
 * ends, with any request still waiting) and what renders finishes. Every Stop while it is on switches it off the same way: the
 * switch, the dock's Stop and Bit's own stop (his turn ends cancelled), a take's Stop (the take ends cancelled). It cannot start
 * while Bit or a take is busy: Bit says why instead. Bit switches it on himself when the user asks him to lay out the shots and render them (start_auto); the user switches it off. Not saved: a page opened again starts with it off.
 */

/** How long the page waits, after a turn of Bit's ends, for the take he started to reach it (its event can trail the turn's end). */
const TAKE_GRACE_MS = 8000
/** How many times in a row Auto asks again when a turn starts no take, a take fails or the request cannot be sent, before it stops. */
const RETRIES = 3

/** The request with a note after its first line (the first line marks it as Auto's: server/agent/tools.ts `AUTO_REQUEST`). */
const withNote = (request: string, note: string | null) => {
  if (!note) return request
  const [first, ...rest] = request.split('\n')
  return [first, note, ...rest].join('\n')
}

const listeners = new Set<() => void>()
/** The sessions Auto is on for, with when it went on (a stop since then switches it off). */
const on = new Map<string, number>()
const subscribe = (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener) } }
function setAuto(sessionId: string, value: boolean) {
  if (on.has(sessionId) === value) return
  if (value) on.set(sessionId, Date.now())
  else on.delete(sessionId)
  for (const listener of listeners) listener()
}
const useAuto = (sessionId: string) => useSyncExternalStore(subscribe, () => on.has(sessionId), () => false)
/** Whether Auto is on for the session (Stop all reads it). */
export const useAutoOn = useAuto
/** Auto off without stopping anything else: Stop all ends Bit and the work itself. */
export const switchAutoOff = (sessionId: string) => setAuto(sessionId, false)

/** Auto off and Bit stopped, the waiting request included; a take that renders finishes. */
function stopAuto(sessionId: string, queryClient: QueryClient) {
  setAuto(sessionId, false)
  const owner = queryClient.getQueryData(agentConversationQuery(VIDEO_PROFILE, sessionId).queryKey)?.sessionId ?? agentSessionId(VIDEO_PROFILE, sessionId)
  void stopAgentSession({ data: { sessionId: owner } }).catch(() => {})
}

/**
 * What Bit is asked each time: a script with rows planned and not written goes back to the writer first and is laid out; a new
 * script is laid out first; the first row without a finished take is made next, else the string goes on after its last row.
 */
const autoRequest = (last: number, pending: number | null, layOut: boolean, unwritten: readonly number[] = []) => unwritten.length ? [
  'Auto mode is on (the switch under the timeline): keep the string going, one row per turn, until the user switches it off.',
  `The script is not whole: rows ${rowsWords(unwritten)} are planned and not written. Hand them to the writer first: write_script(task="Continue the script: write rows ${rowsWords(unwritten)}.", wait=true). Then lay it out (apply_script), render the first row without a finished take as it is (render_row) and stop there.`,
  'Then say in one short sentence what happens in that row.',
].join('\n') : layOut ? [
  'Auto mode is on (the switch under the timeline): keep the string going, one row per turn, until the user switches it off.',
  'The script writer\'s script is not laid out on the rows yet: lay it out first (apply_script), then render the first row without a finished take as it is (render_row) and stop there.',
  'Then say in one short sentence what happens in that row.',
].join('\n') : pending !== null ? [
  'Auto mode is on (the switch under the timeline): keep the string going, one row per turn, until the user switches it off.',
  `Row ${pending} is the first row without a finished take, and nothing is rendering. read_scratch(row=${pending}); if its words are written, render it as it is (render_row(row=${pending})); if they are empty, write it whole first (its beat, ends and the seconds its beat needs, then its shot, soundscape and, when people talk, its lines) and render it.`,
  'Then stop, and say in one short sentence what happens in it.',
].join('\n') : [
  'Auto mode is on (the switch under the timeline): keep the string going, one row per turn, until the user switches it off.',
  `1. Read the story so far in the State: every row's beat and ends, and where each chosen take really ends.`,
  `2. If row ${last} has no finished take and nothing is rendering, render it (render_row(row=${last})) and stop there.`,
  `3. Otherwise add one row after row ${last} (add_row) with its beat: the next thing that happens, something no row has shown yet, caused by what came before, so the story moves on. Give it the seconds its beat needs (add_row's seconds): a simple action is about five seconds, every further action about three more, each line its words at 2.5 a second; never squeeze a beat into a row too short for it, never stretch it. It opens on row ${last}'s last frames (the answer's starts_from says where everyone is): its shot is one short sentence of that position, then the new beat's actions in order (the same subjects by the same names, sounds beside their actions). Never tell, re-enact or recap anything rows 1 to ${last} showed. Give it its ends (where it leaves everyone), a soundscape with a close sound and, when people talk, its lines (say) in the cast's voices within the row's speech budget. No music unless the string already has it. Fix any "Tells row N again" warning, then render_row the new row.`,
  '4. Stop, and say in one short sentence what happens in the new row.',
].join('\n')

/** Whether the string has anything to carry on: a script, a picture or words on row 1, or any take. */
const hasStory = (data: ScratchData) => data.session.script !== null || data.takes.length > 0 || data.session.rows.some((row, index) => (index === 0 && Boolean(row.first)) || row.words.shots.some((shot) => shot.text.trim()) || Boolean(row.words.raw?.trim()))

/** Why Auto cannot start now, or null when it can. */
function refusal(data: ScratchData, busy: boolean): string | null {
  if (busy) return 'I\'m busy with something else. Let me finish, then switch Auto on.'
  const rendering = data.takes.find(takeBusy)
  if (rendering) {
    const number = data.session.rows.findIndex((row) => row.id === rendering.rowId) + 1
    return `${number > 0 ? `Row ${number}` : 'A take'} is still rendering. Switch Auto on when it is done.`
  }
  if (!hasStory(data)) return 'Give row 1 a picture or a few words first, then I can keep the story going.'
  return null
}

/** Asks Bit for the next step whenever Auto is on, he is idle and nothing renders; stops Auto when a turn or a take goes wrong. */
export function useAutoDriver() {
  const { sessionId, read, setError } = useScratchActions()
  const auto = useAuto(sessionId)
  const busy = useAgentBusy(VIDEO_PROFILE, sessionId)
  const rendering = useScratchSelect((data) => data.takes.some(takeBusy))
  // when Bit's turn was stopped (the dock's Stop, Bit's own), and the newest cancelled take: a stop since Auto went on ends it
  const stoppedAt = useQuery({ ...agentLiveStateQuery(VIDEO_PROFILE, sessionId), select: (data) => data?.turn?.phase === 'cancelled' ? data.turn.startedAt : null }).data ?? null
  const cancelledAt = useScratchSelect((data) => data.takes.reduce<number | null>((latest, take) => take.state === 'cancelled' && (latest === null || take.createdAt > latest) ? take.createdAt : latest, null))
  const queryClient = useQueryClient()
  // Bit's start_auto: switched on when the ask is newer than this page and the last one handled
  const autoAskedAt = useScratchSelect((data) => data.session.autoAskedAt ?? null)
  const mounted = useRef(Date.now())
  useEffect(() => {
    if (typeof autoAskedAt !== 'number' || autoAskedAt <= mounted.current) return
    mounted.current = autoAskedAt
    const start = () => setAuto(sessionId, true)
    // one tab of this browser takes the ask (the first to claim it, held while it stays open); the others leave Auto to it
    if (typeof navigator !== 'undefined' && navigator.locks) void navigator.locks.request(`scratch-auto:${sessionId}:${autoAskedAt}`, { ifAvailable: true }, (lock) => lock ? (start(), new Promise<void>(() => {})) : undefined)
    else start()
  }, [autoAskedAt, sessionId, read])
  // the takes there were when Bit was last asked (a turn that ends without a new one means he could not go on), and since when
  // the page has waited for the take he started to reach it
  const asked = useRef<Set<string> | null>(null)
  const waiting = useRef<number | null>(null)
  // turns in a row that started no take (or could not be sent): Auto asks again until RETRIES
  const misses = useRef(0)
  const [recheck, setRecheck] = useState(0)
  const latest = useRef({ read, setError, queryClient })
  latest.current = { read, setError, queryClient }
  useEffect(() => {
    if (!auto) { asked.current = null; waiting.current = null; misses.current = 0; return }
    const since = on.get(sessionId) ?? Number.POSITIVE_INFINITY
    if ((stoppedAt !== null && stoppedAt >= since) || (cancelledAt !== null && cancelledAt >= since)) {
      asked.current = null
      return stopAuto(sessionId, latest.current.queryClient)
    }
    if (busy || rendering) return
    const { read: readNow, setError: fail, queryClient: client } = latest.current
    const data = readNow()
    const stop = (why: string) => {
      setAuto(sessionId, false)
      asked.current = null
      waiting.current = null
      misses.current = 0
      fail(why)
    }
    let note: string | null = null
    const before = asked.current
    if (before !== null && !data.takes.some((take) => !before.has(take.id))) {
      // the take he started can reach the page a moment after his turn ends: fetch the string again and look once more first
      if (waiting.current === null) {
        waiting.current = Date.now()
        void client.invalidateQueries({ queryKey: scratchViewQuery(sessionId).queryKey })
      }
      if (Date.now() - waiting.current < TAKE_GRACE_MS) {
        const timer = setTimeout(() => setRecheck((count) => count + 1), 1000)
        return () => clearTimeout(timer)
      }
      // his turn started no take: ask again, saying so, and stop only when it keeps happening
      misses.current += 1
      if (misses.current > RETRIES) return stop(`Auto stopped: Bit started no row in ${RETRIES + 1} turns in a row (his replies in the dock say why).`)
      note = 'Your last turn ended without rendering a row, and Auto is still on: do this turn\'s step to the end and render the row (render_row). If a tool refused something, fix what it says and go on; never end the turn without a render.'
    } else misses.current = 0
    waiting.current = null
    // a failed take is rendered again (a new seed) until RETRIES failures in a row
    const newestFirst = [...data.takes].sort((a, b) => b.createdAt - a.createdAt)
    const failures = newestFirst.findIndex((take) => take.state !== 'failed')
    const failedInARow = failures === -1 ? newestFirst.length : failures
    const newest = newestFirst[0]
    if (newest?.state === 'failed') {
      if (failedInARow > RETRIES) return stop(`Auto stopped: ${failedInARow} takes failed in a row, the last: ${newest.error ?? 'no reason given'}`)
      const row = data.session.rows.findIndex((item) => item.id === newest.rowId) + 1
      note = [note, `Take ${newest.number}${row > 0 ? ` of row ${row}` : ''} failed${newest.error ? ` (${newest.error})` : ''}: render ${row > 0 ? `row ${row}` : 'it'} again as it is (render_row${row > 0 ? `(row=${row})` : ''}), with a fix to its words only when the error is about them.`].filter(Boolean).join('\n')
    }
    asked.current = new Set(data.takes.map((take) => take.id))
    const pending = data.session.rows.findIndex((row) => !chosenOf(data, row))
    const script = data.session.script
    const layOut = script !== null && script.appliedAt === null
    const unwritten = script ? unwrittenRows(script) : []
    void sendAgentMessage({ data: { profileId: VIDEO_PROFILE, subjectId: sessionId, message: withNote(autoRequest(data.session.rows.length, pending >= 0 && pending < data.session.rows.length - 1 ? pending + 1 : null, layOut, unwritten), note) } })
      .then(() => Promise.all([
        client.invalidateQueries({ queryKey: agentConversationQuery(VIDEO_PROFILE, sessionId).queryKey }),
        client.invalidateQueries({ queryKey: agentLiveStateQuery(VIDEO_PROFILE, sessionId).queryKey }),
      ]))
      .catch((error: unknown) => {
        // a request that could not be sent is sent again shortly, until RETRIES
        misses.current += 1
        if (misses.current > RETRIES) return stop(`Auto stopped: ${errorMessage(error)}`)
        asked.current = null
        setTimeout(() => setRecheck((count) => count + 1), 3000)
      })
  }, [auto, busy, rendering, sessionId, stoppedAt, cancelledAt, recheck])
}

/** The switch under the timeline's play button: Auto on or off, refused (Bit says why) while Bit or a take is busy. */
export const AutoToggle = memo(function AutoToggle() {
  const { sessionId, read, setError } = useScratchActions()
  const auto = useAuto(sessionId)
  const busy = useAgentBusy(VIDEO_PROFILE, sessionId)
  const bit = useBitSettings()
  const queryClient = useQueryClient()
  const button = useRef<HTMLButtonElement>(null)
  const toggle = () => {
    if (auto) {
      // Bit stops, with any request still waiting; whatever renders finishes
      stopAuto(sessionId, queryClient)
      return
    }
    const data = read()
    const why = refusal(data, busy)
    if (why) {
      bitSay(button.current, why)
      if (!bit.on) setError(why)
      return
    }
    setAuto(sessionId, true)
  }
  return <button ref={button} type="button" data-bit-free aria-pressed={auto} onClick={toggle}
    title={auto ? 'Auto is on: Bit adds and renders the next row each time one finishes. Click to stop him (what renders finishes).' : 'Auto: Bit keeps the string going on his own, one row after another, until you switch it off'}
    className={cn('inline-flex h-4 items-center gap-0.5 rounded px-1 leading-4', auto ? 'bg-primary text-primary-foreground' : 'hover:bg-accent hover:text-foreground')}>
    <Repeat className={cn('size-2.5', auto && 'animate-pulse')} />Auto
  </button>
})
