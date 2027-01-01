import type { AgentFocus } from '~/lib/agents/focus'
import { processSingleton } from '~/server/process-singleton'
import { FOCUS_STUDIO } from '../../contracts/targets'
import type { CharacterSummary } from '../../contracts/types'
import { summaryLine } from './words'

/**
 * The character in front of Bit's one conversation: the one whose studio the user has open (the page publishes it as the subject's
 * agent focus, client/agent/focus.ts), else, on the Characters page, the one he made or spoke of last (kept in memory per workspace).
 * Pure apart from that memory. A tool that works on one character takes it from here when it is not named, and an ambiguous or
 * missing one is answered with the list, never guessed.
 */

export type Front = { id: string; open: boolean } | null

/** The character each workspace's Bit made or spoke of last. */
const recent = processSingleton('characters.recent', () => new Map<string, string>())
export const recentCharacter = {
  get: (workspaceId: string) => recent.get(workspaceId) ?? null,
  set: (workspaceId: string, characterId: string) => { recent.set(workspaceId, characterId) },
  clear: (workspaceId: string) => { recent.delete(workspaceId) },
}

/** The character in front, or null: the open studio's, else the last made or spoken of, when it is still in the list. */
export function frontOf(list: readonly { id: string }[], focus: AgentFocus | null, last: string | null): Front {
  const known = (id: string) => list.some((item) => item.id === id)
  const open = focus?.area === FOCUS_STUDIO ? focus.selection.find((item) => item.kind === 'character' && known(item.id)) : undefined
  if (open) return { id: open.id, open: true }
  return last && known(last) ? { id: last, open: false } : null
}

/** The characters in words, for an answer that asks which one is meant. */
export const characterChoices = (list: readonly CharacterSummary[]) => [...list].sort((a, b) => b.updatedAt - a.updatedAt).map((item) => `${summaryLine(item)} (id ${item.id})`).join('\n')

/**
 * The character a tool works on: the one named (its name in any case, or its id), else the one in front, else the only one there is.
 * Throws in words, with the list, when none is named and none is in front among several, when the name matches none, or two share it.
 */
export function pickCharacter(list: readonly CharacterSummary[], ref: string | undefined, front: Front): CharacterSummary {
  if (!list.length) throw new Error('There are no characters yet: make_character makes one.')
  const which = (why: string) => new Error(`${why} Name the character (its name or id) in the call. The characters:\n${characterChoices(list)}`)
  const text = ref?.trim()
  if (text) {
    const lower = text.toLowerCase()
    const byId = list.find((item) => item.id === text)
    if (byId) return byId
    const byName = list.filter((item) => item.name.trim().toLowerCase() === lower)
    if (byName.length === 1) return byName[0]!
    throw which(byName.length ? `More than one character is called "${text}".` : `There is no character "${text}".`)
  }
  const there = front ? list.find((item) => item.id === front.id) : undefined
  if (there) return there
  if (list.length === 1) return list[0]!
  throw which('No character is in front (no studio is open and none was made or named lately).')
}
