/**
 * A session's own changes to its agent: the whole rendered Instructions replaced (`systemPrompt`, the
 * older `/sysprompt`), tools turned on or off (`/tools`), and single sections of the agent's documents rewritten (`sections`: its
 * profile, a toolset's rules or a tool's description). A section change is made by the user or by the agent itself (`revise_self`),
 * applies to this session's turns only, and can be promoted to the workspace's or the global document, or discarded.
 */
export type AgentSectionOverride = {
  /** the agent doc ("profiles/video-scripts") */
  doc: string
  /** its section ("Instructions", "Tool: generate") */
  section: string
  text: string
  by: 'user' | 'agent'
  /** why it was changed (the agent says) */
  why?: string
  at: number
}

export type AgentSessionOverrides = {
  /** The model this session's agent runs on instead of its Settings › Agents choice (the panel header's model picker). */
  model?: { provider: string; model: string } & import('./tuning').AgentTuning
  systemPrompt?: string
  tools?: Record<string, boolean>
  sections?: AgentSectionOverride[]
}

/** Where a session's section change is promoted to. */
export type AgentPromotionTarget = 'workspace' | 'global'

export const sectionKey = (override: Pick<AgentSectionOverride, 'doc' | 'section'>) => `${override.doc}#${override.section}`

/** The overrides with one section changed (or, `text` null, taken back). */
export function withSection(overrides: AgentSessionOverrides, change: Omit<AgentSectionOverride, 'at'> & { at?: number }, text: string | null): AgentSessionOverrides {
  const rest = (overrides.sections ?? []).filter((one) => sectionKey(one) !== sectionKey(change))
  const sections = text === null ? rest : [...rest, { ...change, text, at: change.at ?? Date.now() }]
  const next: AgentSessionOverrides = { ...overrides, sections }
  if (!sections.length) delete next.sections
  return next
}
