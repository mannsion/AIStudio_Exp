import { memo, useCallback, useEffect, useRef, useState } from 'react'
import { plural } from '~/lib/format'
import { cn } from '~/lib/utils'
import type { H3Speaker } from '~/lib/video/types'
import { shallowEqual, useScratchActions, useScratchSelect } from '../state/scratch-context'
import { AddButton, INPUT, RemoveButton } from './controls'
import { nextSpeaker } from './shots'

/** The voices a string casts (the speakers H3 takes in one clip, contracts/validation.ts). */
const CAST_MAX = 8
const SAVE_AFTER_MS = 600

type Edit = { local: H3Speaker[]; base: H3Speaker[]; typing: boolean }

/**
 * The string's cast as it is typed: a local copy shows at once and is saved as one change after a short pause, when a field is
 * left, or when the tab closes; it shows until the stored cast moves on from the one it was saved over (the save coming back,
 * or Bit casting), as a row's words do.
 */
function useCast() {
  const stored = useScratchSelect((data) => data.session.cast)
  const { change } = useScratchActions()
  const [edit, setEdit] = useState<Edit | null>(null)
  const shown = edit && (edit.typing || edit.base === stored) ? edit.local : stored
  const current = useRef(stored)
  current.current = stored
  const pending = useRef<H3Speaker[] | null>(null)
  const timer = useRef(0)
  const flush = useCallback(() => {
    window.clearTimeout(timer.current)
    const next = pending.current
    pending.current = null
    if (!next) return
    setEdit((was) => was && { ...was, typing: false, base: current.current })
    void change({ kind: 'cast', cast: next })
  }, [change])
  const update = useCallback((next: H3Speaker[]) => {
    pending.current = next
    setEdit({ local: next, base: current.current, typing: true })
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(flush, SAVE_AFTER_MS)
  }, [flush])
  useEffect(() => flush, [flush])
  return { cast: shown, update, flush }
}

/** How many lines each voice says across the string. */
function useLinesBySpeaker(): Record<string, number> {
  return useScratchSelect((data) => {
    const counts: Record<string, number> = {}
    for (const row of data.session.rows) for (const line of row.words.lines) counts[line.speaker] = (counts[line.speaker] ?? 0) + 1
    return counts
  }, shallowEqual)
}

const FIELD = 'block w-full min-w-0 resize-none rounded-sm bg-transparent px-1.5 py-1 text-ui leading-5 outline-none [field-sizing:content] placeholder:text-muted-foreground/60 hover:bg-muted/50 focus:bg-background focus:ring-1 focus:ring-ring'

/**
 * Voices: the string's cast, shared by every row. Each voice has its id (S1…), the name the shots call the speaker by and one
 * sentence of how they sound; every row's lines name a voice, and each row's prompt says it at that speaker's first line, so it
 * reads the same in every row. A voice that still has lines cannot be removed.
 */
export const VoicesTab = memo(function VoicesTab() {
  const { cast, update, flush } = useCast()
  const lines = useLinesBySpeaker()
  const set = (index: number, patch: Partial<H3Speaker>) => update(cast.map((speaker, at) => at === index ? { ...speaker, ...patch } : speaker))
  const add = () => { update([...cast, { id: nextSpeaker(cast.map((speaker) => speaker.id)), name: '', voice: '' }]); flush() }
  return <div className="space-y-2 p-3">
    <p className="text-small text-muted-foreground">
      The string's voices, for every row. Name each the way the shots call them and say once how they sound (age, gender, pitch,
      timbre, pace, accent; off screen when they are never seen): each row's prompt says the voice at that speaker's first line.
    </p>
    {cast.map((speaker, index) => {
      const said = lines[speaker.id] ?? 0
      return <div key={speaker.id} data-scratch={`cast:${speaker.id}`} className="flex items-start gap-2 rounded-md border border-border/70 bg-card/40 px-2 py-1.5">
        <span className="mt-1 w-8 shrink-0 rounded-sm bg-sky-500/15 text-center text-[11px] leading-5 font-semibold text-sky-700 dark:text-sky-300">{speaker.id}</span>
        <input aria-label={`Name of ${speaker.id}`} title="The name the shots call this speaker by" value={speaker.name ?? ''} spellCheck={false} placeholder="Name: June"
          onChange={(event) => set(index, { name: event.target.value })} onBlur={flush} className={cn(INPUT, 'mt-0.5 h-7 w-44 text-ui')} />
        <textarea aria-label={`How ${speaker.id} sounds`} rows={1} value={speaker.voice} spellCheck style={{ maxHeight: '5lh' }}
          placeholder="How they sound: a woman in her thirties with a low, warm voice, unhurried, a soft London accent"
          onChange={(event) => set(index, { voice: event.target.value })} onBlur={flush} className={cn(FIELD, 'flex-1')} />
        <span className="mt-1.5 w-14 shrink-0 text-right text-[11px] text-muted-foreground tabular-nums" title="Lines this voice says across the string">{plural(said, 'line')}</span>
        <span className="mt-1">
          <RemoveButton label={said ? `${speaker.id} still says ${plural(said, 'line')}: remove them first` : `Remove ${speaker.id}`} disabled={said > 0}
            onClick={() => { update(cast.filter((_, at) => at !== index)); flush() }} />
        </span>
      </div>
    })}
    <AddButton onClick={add} disabled={cast.length >= CAST_MAX} title={cast.length >= CAST_MAX ? `A string casts at most ${CAST_MAX} voices` : 'A new voice: S1, S2…'}>Voice</AddButton>
  </div>
})
