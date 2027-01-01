import type { AgentDocGroup, SectionSpec } from './catalog'

/** One agent doc in the list (Settings › Agent docs). */
export type AgentDocSummary = {
  id: string
  title: string
  /** The first line of its description. */
  description: string
  group: AgentDocGroup
  /** The open workspace has its own copy. */
  overridden: boolean
  /** The text in effect (the workspace's copy, else the default), for searching. */
  text: string
}

/** One agent doc for the editor: the default, the workspace's copy (null while it inherits) and its sections. */
export type AgentDocDetail = {
  id: string
  title: string
  description: string
  group: AgentDocGroup
  sections: SectionSpec[]
  defaultText: string
  overrideText: string | null
  /** The open workspace's name, or null when none is open (overriding needs one). */
  workspace: string | null
  /** The default's path in the repository. */
  file: string
}
