import { useEffect, useRef } from 'react'
import { scratchCalls } from '../../../scratch/client/calls'
import { useScratchActions, useScratchSelect } from '../../../scratch/client/state/scratch-context'

/** How long the selection must hold still before Bit is told. */
const PUBLISH_MS = 400

/**
 * Tells Bit which shot the user is on (the first line of his State: "Shot 2 · …"), a moment after it changes and only when it did:
 * in H3Test he writes the words of that shot alone. Mount it once inside the page's provider.
 */
export function useH3TestFocus(rowId: string | null): void {
  const { sessionId } = useScratchActions()
  const shot = useScratchSelect((data) => {
    const index = rowId ? data.session.rows.findIndex((row) => row.id === rowId) : -1
    const row = index >= 0 ? data.session.rows[index]! : null
    return row ? `${index + 1}\n${row.words.shots[0]?.text.trim() ?? ''}` : ''
  })
  const sent = useRef('')
  useEffect(() => {
    const [number, words] = shot ? shot.split('\n') as [string, string] : ['', '']
    const focus = rowId && number
      ? { area: 'h3test', selection: [{ kind: 'row', id: rowId, label: `video ${number}` }], detail: `Video ${number}` }
      : { area: 'h3test', selection: [], detail: '' }
    const key = JSON.stringify(focus)
    if (key === sent.current) return
    const timer = setTimeout(() => {
      sent.current = key
      void Promise.resolve(scratchCalls.setFocus(sessionId, { ...focus, at: Date.now() })).catch(() => {})
    }, PUBLISH_MS)
    return () => clearTimeout(timer)
  }, [sessionId, rowId, shot])
}
