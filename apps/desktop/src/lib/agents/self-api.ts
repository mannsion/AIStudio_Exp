import { AGENT_EFFORTS, AGENT_SPEEDS, type AgentEffort, type AgentSpeed } from './tuning'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { sectionKey } from '../agent-docs/format'
import type { AgentSelf } from '~/server/agents/toolsets/self'

/**
 * `/self`: what an agent is made of this session and its section changes, for the agent panel (P9). Reads and changes go
 * through the same functions the agent's own tools use (server/agents/toolsets/self.ts): a change is this session's only
 * until it is promoted to the workspace's or the global document, or discarded. Each change takes the subject's stored
 * overrides, never the overrides a profile computes (a focus's tool-offs are not saved).
 */
export type { AgentSelf, SelfPart, SelfSource } from '~/server/agents/toolsets/self'

async function target() {
  const { readRuntimeConfiguration } = await import('~/server/policies/configuration')
  const { catalog, policies } = await readRuntimeConfiguration()
  const id = v.pipe(v.string(), v.minLength(1), v.maxLength(policies.validation.identifierChars))
  return {
    profileId: v.picklist(catalog.agentProfiles.map((profile) => profile.id)),
    subjectId: id,
    doc: id,
    section: id,
    text: v.nullable(v.pipe(v.string(), v.maxLength(policies.validation.instructionChars))),
  }
}

export const getAgentSelf = createServerFn({ method: 'POST' })
  .validator(async (value: { profileId: string; subjectId: string }) => {
    const { profileId, subjectId } = await target()
    return v.parse(v.strictObject({ profileId, subjectId }), value)
  })
  .handler(async ({ data }): Promise<AgentSelf> => {
    const { agentToolProvider } = await import('~/server/agents/sessions')
    return await agentToolProvider.self(data.profileId, data.subjectId)
  })

/** Sets one section of this session's change (`text` null takes the change back); returns the agent's view after it. */
export const saveAgentSection = createServerFn({ method: 'POST' })
  .validator(async (value: { profileId: string; subjectId: string; doc: string; section: string; text: string | null }) => {
    const { profileId, subjectId, doc, section, text } = await target()
    return v.parse(v.strictObject({ profileId, subjectId, doc, section, text }), value)
  })
  .handler(async ({ data }): Promise<AgentSelf> => {
    const { agentToolProvider } = await import('~/server/agents/sessions')
    const { reviseSection } = await import('~/server/agents/toolsets/self')
    const { services, catalog, policies } = await agentToolProvider.resolve(data.profileId)
    await reviseSection({ profileId: data.profileId, subjectId: data.subjectId, services, catalog, policies, doc: data.doc, section: data.section, text: data.text, by: 'user' })
    return await agentToolProvider.self(data.profileId, data.subjectId)
  })

/**
 * Writes this session's change of one section into the workspace's or the global copy of its doc (the copy in effect with
 * that section replaced), then removes it from the session. The doc is saved before the session lets go of the change.
 */
export const promoteAgentSection = createServerFn({ method: 'POST' })
  .validator(async (value: { profileId: string; subjectId: string; doc: string; section: string; target: 'workspace' | 'global' }) => {
    const { profileId, subjectId, doc, section } = await target()
    return v.parse(v.strictObject({ profileId, subjectId, doc, section, target: v.picklist(['workspace', 'global']) }), value)
  })
  .handler(async ({ data }): Promise<AgentSelf> => {
    const { agentToolProvider } = await import('~/server/agents/sessions')
    const { reviseSection } = await import('~/server/agents/toolsets/self')
    const { readSubjectOverrides } = await import('~/server/agents/subjects')
    const { agentDocStore, globalAgentDocStore } = await import('~/server/agent-docs/store')
    const { services, catalog, policies, info } = await agentToolProvider.resolve(data.profileId)
    const stored = await readSubjectOverrides(services, info.subject, data.subjectId)
    const change = stored.sections?.find((item) => item.doc === data.doc && sectionKey(item.section) === sectionKey(data.section))
    if (!change) throw new Error('This section has no change in this session.')
    await (data.target === 'workspace' ? agentDocStore : globalAgentDocStore).setSection(data.doc, change.section, change.text)
    await reviseSection({ profileId: data.profileId, subjectId: data.subjectId, services, catalog, policies, doc: data.doc, section: change.section, text: null, by: 'user' })
    return await agentToolProvider.self(data.profileId, data.subjectId)
  })

/** Takes this session's change of one section back (the shipped, workspace or global text applies again). */
export const discardAgentSection = createServerFn({ method: 'POST' })
  .validator(async (value: { profileId: string; subjectId: string; doc: string; section: string }) => {
    const { profileId, subjectId, doc, section } = await target()
    return v.parse(v.strictObject({ profileId, subjectId, doc, section }), value)
  })
  .handler(async ({ data }): Promise<AgentSelf> => {
    const { agentToolProvider } = await import('~/server/agents/sessions')
    const { reviseSection } = await import('~/server/agents/toolsets/self')
    const { services, catalog, policies } = await agentToolProvider.resolve(data.profileId)
    await reviseSection({ profileId: data.profileId, subjectId: data.subjectId, services, catalog, policies, doc: data.doc, section: data.section, text: null, by: 'user' })
    return await agentToolProvider.self(data.profileId, data.subjectId)
  })

/**
 * `/tools` and `/sysprompt` for every agent panel: sets this session's tool switches and its whole-Instructions replacement
 * (null takes one back) over the subject's stored overrides, so the section changes the agent or `/agent` made are never lost
 * to a panel that read the overrides before them.
 */
export const saveAgentOverrides = createServerFn({ method: 'POST' })
  .validator(async (value: { profileId: string; subjectId: string; systemPrompt?: string | null; tools?: Record<string, boolean> | null; model?: { provider: string; model: string; effort?: AgentEffort; speed?: AgentSpeed } | null }) => {
    const { profileId, subjectId, text } = await target()
    const word = (max: number) => v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(max))
    return v.parse(v.strictObject({
      profileId, subjectId, systemPrompt: v.optional(text), tools: v.optional(v.nullable(v.record(v.pipe(v.string(), v.maxLength(120)), v.boolean()))),
      model: v.optional(v.nullable(v.strictObject({ provider: word(200), model: word(400), effort: v.optional(v.picklist(AGENT_EFFORTS)), speed: v.optional(v.picklist(AGENT_SPEEDS)) }))),
    }), value)
  })
  .handler(async ({ data }): Promise<AgentSelf> => {
    const { agentToolProvider } = await import('~/server/agents/sessions')
    const { readSubjectOverrides } = await import('~/server/agents/subjects')
    const { getProfileImplementation } = await import('~/server/agents/profiles')
    const { services, catalog, info } = await agentToolProvider.resolve(data.profileId)
    const profile = getProfileImplementation(data.profileId, catalog)
    if (!profile?.saveSessionOverrides) throw new Error('This agent keeps no changes for a session.')
    const next = { ...await readSubjectOverrides(services, info.subject, data.subjectId) }
    if (data.systemPrompt !== undefined) {
      if (data.systemPrompt === null || !data.systemPrompt.trim()) delete next.systemPrompt
      else next.systemPrompt = data.systemPrompt
    }
    if (data.tools !== undefined) {
      if (data.tools === null || !Object.keys(data.tools).length) delete next.tools
      else next.tools = data.tools
    }
    if (data.model !== undefined) {
      if (data.model === null) delete next.model
      else next.model = data.model
    }
    await profile.saveSessionOverrides(services, data.subjectId, next)
    return await agentToolProvider.self(data.profileId, data.subjectId)
  })
