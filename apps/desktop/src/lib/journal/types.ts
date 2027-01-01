import type { JsonObject } from '~/lib/json'

/**
 * The journal: an append-only log of every action the user or an agent takes on a subject, one
 * JSON object per line. Agents read its tail and search it; undo reads it. `src/server/journal/` appends and reads.
 */
export type JournalEntry = {
  at: number
  by: 'user' | 'agent' | 'system'
  /** the agent turn that did it */
  turn: string | null
  /** the area or page it happened in */
  area: string | null
  /** what was done, a dotted verb ("item.promote", "shot.render", "cut.trim") */
  action: string
  /** what it was done to (an item, shot, cut… id), or null */
  target: string | null
  /** the call's arguments, as plain JSON (no media bytes) */
  args: JsonObject
  /** what came of it, in a few words or ids; an error says so */
  result: string | null
}
