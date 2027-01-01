/*
 * useDraftText: a text kept in a local draft while it is typed, saved after a pause or on blur.
 *
 * Replaces saving on every keystroke, and Scratch's old useDraftText(stored, save, delay):
 *   const draft = useDraftText(value, onCommit, { delayMs: 500 })
 *   <textarea value={draft.value} onChange={(e) => draft.onChange(e.target.value)} onFocus={draft.onFocus} onBlur={draft.onBlur} />
 * `delayMs: null` saves on blur (and `flush()`) only, never on a pause.
 * `flush()` saves a pending draft at once (before a dialog closes or an action runs).
 * The draft follows the stored value whenever the field is not being edited.
 */
import { useCallback, useEffect, useRef, useState } from 'react'

export function useDraftText(stored: string, onCommit: (value: string) => void, { delayMs = 500 }: { delayMs?: number | null } = {}) {
  const [draft, setDraft] = useState(stored)
  const [editing, setEditing] = useState(false)
  // The latest values, read by the timer and the callbacks so they stay stable.
  const latest = useRef({ draft, stored, onCommit })
  latest.current = { draft, stored, onCommit }

  useEffect(() => { if (!editing) setDraft(stored) }, [stored, editing])
  useEffect(() => {
    if (!editing || draft === stored || delayMs === null) return
    const id = window.setTimeout(() => latest.current.onCommit(latest.current.draft), delayMs)
    return () => window.clearTimeout(id)
  }, [draft, editing, stored, delayMs])

  const flush = useCallback(() => {
    const { draft: text, stored: kept, onCommit: save } = latest.current
    if (text !== kept) save(text)
  }, [])
  const onChange = useCallback((next: string) => { setEditing(true); setDraft(next) }, [])
  const onFocus = useCallback(() => setEditing(true), [])
  const onBlur = useCallback(() => { setEditing(false); flush() }, [flush])
  return { value: draft, onChange, onFocus, onBlur, flush }
}
