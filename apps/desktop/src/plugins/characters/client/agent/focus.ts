import { useEffect, useRef } from 'react'
import type { AgentFocus } from '~/lib/agents/focus'
import { FOCUS_HOME, FOCUS_STUDIO } from '../../contracts/targets'
import { STAGE_LABELS, type StageId } from '../../contracts/types'
import { setCharactersFocus } from '../api'

/**
 * What Bit is told about where the user is: the Characters page, or one character's studio and the stage open there. Bit's one
 * conversation is the same on both pages, and this focus is how he knows which character the user means by "this one". The plugin
 * publishes it a moment after it changes (debounced), and only when it did change.
 */

/** How long the page must hold still before it is published. */
const PUBLISH_MS = 300

/** The focus for the page in front; the same inputs always give the same value (no clock in it, so it can be compared). Pure. */
export function focusOf(openId: string | null, name: string | undefined, stage: StageId | null): Omit<AgentFocus, 'at'> {
  if (!openId) return { area: FOCUS_HOME, selection: [], detail: '' }
  const label = name ?? openId
  return { area: FOCUS_STUDIO, selection: [{ kind: 'character', id: openId, label }], detail: stage ? `The ${STAGE_LABELS[stage]} stage is open in ${label}'s studio.` : '' }
}

/** Publishes the focus while the plugin is active (mount it once, in the plugin's contributions). */
export function useCharactersFocus(workspaceId: string | null, openId: string | null, name: string | undefined, stage: StageId | null): void {
  const sent = useRef('')
  useEffect(() => {
    if (!workspaceId) return
    const focus = focusOf(openId, name, stage)
    const key = `${workspaceId}\n${JSON.stringify(focus)}`
    if (key === sent.current) return
    const timer = setTimeout(() => {
      sent.current = key
      void Promise.resolve(setCharactersFocus({ data: { workspaceId, focus: { ...focus, at: Date.now() } } })).catch(() => { sent.current = '' })
    }, PUBLISH_MS)
    return () => clearTimeout(timer)
  }, [workspaceId, openId, name, stage])
}
