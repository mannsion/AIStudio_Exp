import { type ReactNode, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { stableContext } from '~/lib/stable-context'
import type { H3Words } from '~/lib/video/types'

/** What changes a row's words: one identity for the row's life. */
type WordsApi = {
  /** Changes some words: shown at once, saved a moment later (and when a field is left). */
  update(patch: Partial<H3Words>): void
  /** Saves what was typed now. */
  flush(): void
}

// two contexts by how often they change: a control that only writes (a button) never redraws as the words are typed
const ApiContext = stableContext<WordsApi | null>('video.scratch.words.api', null)
const WordsContext = stableContext<H3Words | null>('video.scratch.words', null)

export function useWordsApi(): WordsApi {
  const value = useContext(ApiContext)
  if (!value) throw new Error('Words fields need their row.')
  return value
}

/** The row's words as typed (ahead of the stored ones by at most the last moment of typing). */
export function useWords(): H3Words {
  const value = useContext(WordsContext)
  if (!value) throw new Error('Words fields need their row.')
  return value
}

/**
 * Each mounted copy of a row's words (its strip, its Details) with its flush, so a render saves what was just typed first (the
 * save and the render then go out in order).
 */
const flushers = new Map<string, Set<() => void>>()

/** Saves a row's unsaved typing now (nothing when there is none, or the row is not on screen). */
export function flushRowWords(rowId: string): void {
  for (const flush of flushers.get(rowId) ?? []) flush()
}

const SAVE_AFTER_MS = 600

type Edit = { local: H3Words; base: H3Words; typing: boolean }

/**
 * The words of one row as they are typed: fields change a local copy that shows at once and is saved as one change after a short
 * pause, when a field is left, before a render, or when the row leaves the screen. The copy shows while the user types and until
 * the stored words move on from the ones it was saved over (the save coming back, or Bit writing), so nothing jumps back while a
 * save is on its way. `save` may change identity freely.
 */
export function WordsProvider({ rowId, words, save, children }: { rowId: string; words: H3Words; save: (patch: Partial<H3Words>) => void; children: ReactNode }) {
  const [edit, setEdit] = useState<Edit | null>(null)
  const local = edit && (edit.typing || edit.base === words) ? edit.local : words
  const stored = useRef(words)
  stored.current = words
  const shown = useRef(local)
  shown.current = local
  const saveRef = useRef(save)
  saveRef.current = save
  const pending = useRef<Partial<H3Words>>({})
  const timer = useRef(0)

  const send = useCallback(() => {
    window.clearTimeout(timer.current)
    const patch = pending.current
    pending.current = {}
    if (Object.keys(patch).length) saveRef.current(patch)
    return Object.keys(patch).length > 0
  }, [])
  const flush = useCallback(() => {
    // the copy stays until the stored words are no longer the ones it was saved over
    if (send()) setEdit((current) => current && { ...current, typing: false, base: stored.current })
  }, [send])
  const update = useCallback((patch: Partial<H3Words>) => {
    const next = { ...shown.current, ...patch }
    shown.current = next
    pending.current = { ...pending.current, ...patch }
    setEdit({ local: next, base: stored.current, typing: true })
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(flush, SAVE_AFTER_MS)
  }, [flush])

  useEffect(() => {
    const mine = flushers.get(rowId) ?? new Set()
    mine.add(flush)
    flushers.set(rowId, mine)
    return () => {
      mine.delete(flush)
      if (!mine.size && flushers.get(rowId) === mine) flushers.delete(rowId)
      // a row scrolled away (or deleted) keeps what was typed in it
      send()
    }
  }, [rowId, flush, send])

  const api = useMemo<WordsApi>(() => ({ update, flush }), [update, flush])
  return <ApiContext.Provider value={api}>
    <WordsContext.Provider value={local}>{children}</WordsContext.Provider>
  </ApiContext.Provider>
}
