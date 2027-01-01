import type { AgentFocus } from '~/lib/agents/focus'
import { processSingleton } from '../process-singleton'

/**
 * What each page says its user is looking at, for the agent of that page. The page publishes its
 * focus (src/lib/agents/focus.ts) as the user moves; the newest per subject is kept in memory, never on disk, and a profile
 * renders it at the top of its State on every step, so a switch mid-turn reaches the agent at its next step. One map per process
 * (a hot reload keeps it).
 */
const focuses = processSingleton('agents.focus', () => new Map<string, AgentFocus>())

/** The most subjects whose focus is kept; the least recently published go first. */
const SUBJECTS_MAX = 500
const SELECTION_MAX = 24
const TEXT_MAX = 240
const DETAIL_MAX = 2000

const keyOf = (kind: string, subjectId: string) => `${kind}\n${subjectId}`
const cut = (value: unknown, max: number) => typeof value === 'string' ? value.slice(0, max) : ''

/** A focus from a page, held to sizes an agent's State can carry (the page is not trusted with them). */
function bounded(focus: AgentFocus): AgentFocus {
  return {
    area: cut(focus.area, 40),
    selection: (Array.isArray(focus.selection) ? focus.selection : []).slice(0, SELECTION_MAX).map((item) => ({ kind: cut(item?.kind, 40), id: cut(item?.id, 120), label: cut(item?.label, TEXT_MAX) })),
    detail: cut(focus.detail, DETAIL_MAX),
    at: Number.isFinite(focus.at) ? focus.at : Date.now(),
  }
}

/** Publishes a subject's focus; the newest wins (a late, older publish from a slow request changes nothing). Returns what is kept. */
export function setAgentFocus(kind: string, subjectId: string, focus: AgentFocus): AgentFocus {
  const next = bounded(focus)
  const key = keyOf(kind, subjectId)
  const current = focuses.get(key)
  if (current && current.at > next.at) return current
  focuses.delete(key)
  focuses.set(key, next)
  while (focuses.size > SUBJECTS_MAX) focuses.delete(focuses.keys().next().value!)
  return next
}

/** The subject's focus, or null when its page has not published one in this process. */
export function agentFocus(kind: string, subjectId: string): AgentFocus | null {
  return focuses.get(keyOf(kind, subjectId)) ?? null
}

/** Forgets a subject's focus (its session was deleted). */
export function clearAgentFocus(kind: string, subjectId: string): void {
  focuses.delete(keyOf(kind, subjectId))
}
