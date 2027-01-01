import type { AgentProfileInfo } from '../../../lib/agents/catalog'
import type { AgentDocs } from '../../../lib/agent-docs/docs'
import type { TemplateValue } from '../../../lib/agent-docs/format'
import type { ActiveImageInference } from '../../../lib/image-inference/config'
import type { AgentSessionOverrides } from '../../../lib/agents/overrides'
import type { AgentServices } from '../services'
import type { SubjectDocument } from '../subjects'

/**
 * An agent profile: its words are the agent doc `profiles/<id>` (who the agent
 * is, its constraints and how it replies, how summaries describe it); the
 * profile supplies the values its Instructions template reads from the
 * subject's current state. Tool usage rules come from its toolsets; the
 * session engine puts it all together (agent doc `session`).
 */
export type AgentProfile = {
  info: AgentProfileInfo
  values: (subject: SubjectDocument, services: AgentServices) => Record<string, TemplateValue> | Promise<Record<string, TemplateValue>>
  /**
   * This session's own overrides (`/sysprompt`, `/tools`), read fresh every turn and every `op: 'state'` refresh:
   * `systemPrompt` replaces the rendered Instructions (unset: the shipped one); `tools` turns tools on/off for this
   * session only (a tool whose `AgentTool.locked` is true can never be turned off this way).
   */
  sessionOverrides?: (services: AgentServices, subjectId: string) => AgentSessionOverrides | Promise<AgentSessionOverrides>
  /**
   * Saves this session's overrides whole (the agent's own `revise_self`, the panel's Promote/Discard and the dialogs go through it).
   * Absent: the session keeps no overrides of its own, and the agent cannot revise itself.
   */
  saveSessionOverrides?: (services: AgentServices, subjectId: string, next: AgentSessionOverrides) => Promise<void>
  /**
   * The turn's image engine for a profile whose subject owns its image setup (an image session pinned to an engine line
   * resolves its own, from its folders' and its line's setup). Absent: the profile's saved image inference applies.
   */
  imageInference?: (services: AgentServices, subjectId: string, docs: AgentDocs) => Promise<ActiveImageInference>
}
export type AgentProfileAdapter = Omit<AgentProfile, 'info'>

/** The profile's agent doc id. */
export const profileDoc = (profile: AgentProfile) => `profiles/${profile.info.id}`
