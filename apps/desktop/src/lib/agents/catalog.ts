import type { AppCatalog } from '../catalog/schema'
/**
 * Which agents the app has and which tools each may use. Agents ("profiles")
 * are one reusable chat panel + one generic Conductor turn, configured here: the
 * subject they work on (a hero, an image session), their tool groups
 * ("toolsets"), and which of those the user may switch in Settings › Agents.
 * Implementations: tools in src/server/agents/toolsets/, rules in
 * src/server/agents/profiles/, the panel in src/components/agent-chat/.
 * This file is shared by the server and the UI.
 */
export type SubjectKind = string

export type ToolsetInfo = {
  id: string
  label: string
  description: string
  /** Subjects the tools work on; 'any' for tools that do not touch the subject. */
  subjects: SubjectKind[] | 'any'
  /** Its tools or rules depend on the agent's image engine (/config in the agent panel; src/lib/image-inference/). */
  imageEngine?: boolean
  /** Runtime services required when this toolset is selected by a plugin. */
  runtimeServices?: string[]
  /** Executable tools exposed by this adapter; false removes a tool from model calls. */
  tools: Record<string, boolean>
}


export type AgentProfileInfo = {
  id: string
  /** Shown as the assistant's name and in the AI queue. */
  name: string
  subject: SubjectKind
  /** Always on: the screen does not work without them. */
  required: string[]
  /** The user may switch these; `on` is the default. */
  optional: { id: string; on: boolean }[]
  /** Its subject keeps its own image setup (an Image Edit board): no image setup of its own in workspace settings. */
  subjectImageSetup?: boolean
}


/** Tool groups that run inside Conductor (infrastructure/conductor/server/agents/toolsets/), for proxy agents. */

export type ProxyAgentInfo = {
  id: string
  name: string
  description: string
  /** Proxy toolsets the user may switch; `on` is the default. */
  optional: { id: string; on: boolean }[]
}

/** Agents that run inside the AI proxy and that app agents can hand work to. */

export function getProxyToolset(id: string, catalog: AppCatalog): ToolsetInfo | undefined {
  return catalog.proxyToolsets.find((toolset) => toolset.id === id)
}

export function getProfile(id: string, catalog: AppCatalog): AgentProfileInfo | undefined {
  return catalog.agentProfiles.find((profile) => profile.id === id)
}

export function getToolset(id: string, catalog: AppCatalog): ToolsetInfo | undefined {
  return catalog.toolsets.find((toolset) => toolset.id === id)
}

/** Whether a profile makes images (one of its required toolsets uses the image engine), and so has an image inference config. */
export function makesImages(profileId: string, catalog: AppCatalog): boolean {
  return Boolean(getProfile(profileId, catalog)?.required.some((id) => getToolset(id, catalog)?.imageEngine))
}

/** Whether a profile's image setup is a workspace setting: it makes images and its subject does not keep its own. */
export function savesImageSetup(profileId: string, catalog: AppCatalog): boolean {
  return makesImages(profileId, catalog) && !getProfile(profileId, catalog)?.subjectImageSetup
}

/**
 * One conversation = one session: a profile working on one subject. The id is
 * stable, so leaving a screen and coming back finds the same session, and the
 * AI proxy groups the session's model requests under it.
 */
export function agentSessionId(profileId: string, subjectId: string): string {
  return `${profileId}:${subjectId}`
}

export function parseAgentSessionId(sessionId: string): { profileId: string; subjectId: string } | null {
  const index = sessionId.indexOf(':')
  if (index <= 0) return null
  return { profileId: sessionId.slice(0, index), subjectId: sessionId.slice(index + 1) }
}

export type AgentToolsetChoice = Record<string, boolean>

/** The toolsets a profile runs with: required ones plus the optional ones switched on. */
export function activeToolsets(profile: Pick<AgentProfileInfo, 'optional'> & { required?: string[] }, choice: AgentToolsetChoice = {}): string[] {
  return [...(profile.required ?? []), ...profile.optional.filter((item) => choice[item.id] ?? item.on).map((item) => item.id)]
}
