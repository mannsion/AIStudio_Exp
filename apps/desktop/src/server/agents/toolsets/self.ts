import * as v from 'valibot'
import { activeToolsets, getProfile, getToolset } from '../../../lib/agents/catalog'
import { effectiveAgentModel } from '../../../lib/app-settings'
import type { AppCatalog } from '../../../lib/catalog/schema'
import type { AppPolicies } from '../../../lib/policies/schema'
import { agentDocSpec, type AgentDocSpec, type SectionSpec } from '../../../lib/agent-docs/catalog'
import { checkTemplate, parseAgentDoc, sectionKey, type AgentDoc } from '../../../lib/agent-docs/format'
import { withSection, type AgentSectionOverride, type AgentSessionOverrides } from '../../../lib/agents/overrides'
import type { AgentMessage, AgentTraceEntry } from '../../../lib/agents/types'
import { profileDoc } from '../profiles/types'
import type { AgentServices } from '../services'
import { readSubjectOverrides, type SubjectDocument } from '../subjects'
import { defineTool, errorText, once, useConfiguredTool, type AgentTool, type AgentToolResult } from '../tools'
import type { Toolset, ToolsetContext } from './types'

/**
 * The shared toolset every agent has (the session engine adds it to each profile's turn; no profile lists it): an agent
 * reads its own setup (`my_setup`), what it did and why (`my_turns`), revises one section of its own docs for this
 * session (`revise_self`) and lists those changes (`my_revisions`). Its words are agent doc `toolsets/agent-self`.
 * The same functions serve the panel (`getAgentSelf` and the section changes in lib/agents/self-api.ts).
 */
export const SELF_TOOLSET = 'agent-self'
const DOC = `toolsets/${SELF_TOOLSET}`
const SESSION_DOC = 'session'

/** Where a part of the system prompt comes from: the shipped doc, the workspace's or the global copy, or this session's change. */
export type SelfSource = 'shipped' | 'workspace' | 'global' | 'session'

/** One part of an agent's system prompt, labelled with the doc and section it came from. */
export type SelfPart = { doc: string; section: string; source: SelfSource; text: string }

export type SelfTool = { name: string; toolset: string; description: string; locked: boolean; enabled: boolean; subagent: string }

export type SelfRevision = { doc: string; section: string; text: string; by: 'user' | 'agent'; why: string; at: number }

/** What an agent is made of this session (`my_setup`, and the panel's `getAgentSelf` with the same parts). */
export type AgentSelf = {
  profile: { id: string; name: string; subject: string }
  model: { provider: string; model: string; images: boolean }
  /** /sysprompt: the whole Instructions replaced for this session. */
  systemPromptChanged: boolean
  systemPrompt: SelfPart[]
  toolsets: { id: string; label: string }[]
  tools: SelfTool[]
  subagents: { id: string; label: string; instructions: string }[]
  /** This session's section changes, each with who made it and why. */
  revisions: SelfRevision[]
}

type CopyPair = { workspace: AgentDoc | null; global: AgentDoc | null }

/** A profile's implementation (its session hooks), loaded when needed: the profile registry reaches the plugins. */
async function implementationOf(profileId: string, catalog: AppCatalog) {
  const { getProfileImplementation } = await import('../profiles')
  return getProfileImplementation(profileId, catalog) ?? null
}

/** The session's overrides as they stand now (the profile's own read, fresh). */
async function overridesNow(context: ToolsetContext): Promise<AgentSessionOverrides> {
  const profile = await implementationOf(context.profileId, context.catalog)
  return (await profile?.sessionOverrides?.(context.services, context.subject.id)) ?? {}
}

async function subjectDocOf(context: ToolsetContext): Promise<SubjectDocument | null> {
  const store = context.services.subjects[context.subject.kind]?.store
  return store ? await store.get(context.subject.id) : null
}

/**
 * The agent docs an agent may revise: its profile, the rules of its toolsets (not this one) and, when one of its toolsets
 * makes images, the engine guide. Nothing else is its own.
 */
export async function ownDocsOf(profileId: string, services: AgentServices, catalog: AppCatalog): Promise<string[]> {
  const info = getProfile(profileId, catalog)
  if (!info) return []
  const choice = (await services.settings()).agents[profileId]?.toolsets ?? {}
  const toolsets = [...new Set(activeToolsets(info, choice))].filter((id) => id !== SELF_TOOLSET)
  const docs = [`profiles/${profileId}`, ...toolsets.map((id) => `toolsets/${id}`)]
  if (toolsets.some((id) => getToolset(id, catalog)?.imageEngine)) docs.push('engines/guide')
  return docs
}

/** The contract's section a change names (the name as the doc spells it); throws in words the agent reads. */
function sectionOf(catalog: AppCatalog, doc: string, section: string): SectionSpec {
  const spec: AgentDocSpec | null = agentDocSpec(doc, catalog)
  if (!spec) throw new Error(`"${doc}" is not an agent doc.`)
  const own = spec.sections.find((item) => !item.retired && sectionKey(item.name) === sectionKey(section))
  if (!own) throw new Error(`${doc} has no section "${section}". Its sections: ${spec.sections.filter((item) => !item.retired).map((item) => item.name).join(', ')}.`)
  return own
}

/** A section's new text checked against its contract (template values, choices, length, no headings of its own). */
function checkedText(own: SectionSpec, policies: AppPolicies, text: string): string {
  const body = text.trim()
  if (!body) throw new Error(`## ${own.name} needs text.`)
  if (body.length > policies.validation.instructionChars) throw new Error(`## ${own.name} is longer than ${policies.validation.instructionChars} characters.`)
  if (/^##\s/m.test(body)) throw new Error(`## ${own.name} cannot hold a heading of its own.`)
  if (own.kind === 'template') {
    const problems = checkTemplate(body, Object.keys(own.values ?? {}))
    if (problems.length) throw new Error(`## ${own.name}: ${problems.join(' ')}`)
  }
  if (own.choices && !own.choices.includes(body)) throw new Error(`## ${own.name} is one of: ${own.choices.join(', ')}.`)
  return body
}

/** Problems with a section's text as a user or agent would save it; the text is returned trimmed when it is fine. */
export function checkSectionText(catalog: AppCatalog, policies: AppPolicies, doc: string, section: string, text: string): { section: string; text: string } {
  const own = sectionOf(catalog, doc, section)
  return { section: own.name, text: checkedText(own, policies, text) }
}

/**
 * Rewrites one section of one of the agent's docs for this session (`text` null: takes the change back). The profile
 * keeps it through its `saveSessionOverrides`; the next turn of the session reads it. Refuses what the agent may not change.
 */
export async function reviseSection(input: {
  profileId: string; subjectId: string; services: AgentServices; catalog: AppCatalog; policies: AppPolicies
  doc: string; section: string; text: string | null; by: 'user' | 'agent'; why?: string
}): Promise<{ doc: string; section: string }> {
  const profile = await implementationOf(input.profileId, input.catalog)
  if (!profile) throw new Error('This agent is not known.')
  if (!profile.saveSessionOverrides) throw new Error('This agent keeps no changes for a session, so it cannot revise itself.')
  if (!(await ownDocsOf(input.profileId, input.services, input.catalog)).includes(input.doc)) throw new Error(`${input.doc} is not one of this agent's own documents.`)
  const own = sectionOf(input.catalog, input.doc, input.section)
  const text = input.text === null ? '' : checkedText(own, input.policies, input.text)
  // the subject's stored overrides, never what sessionOverrides computes (a focus's tool-offs are not saved)
  const subjectKind = getProfile(input.profileId, input.catalog)?.subject
  if (!subjectKind) throw new Error('This agent has no subject.')
  const current = await readSubjectOverrides(input.services, subjectKind, input.subjectId)
  const change = { doc: input.doc, section: own.name, text, by: input.by, ...(input.why ? { why: input.why } : {}) }
  await profile.saveSessionOverrides(input.services, input.subjectId, withSection(current, change, input.text === null ? null : text))
  return { doc: input.doc, section: own.name }
}

/** Each doc's copies in the workspace and in the global settings (a null copy inherits the shipped doc). */
async function copiesOf(ids: readonly string[]): Promise<Map<string, CopyPair>> {
  const copies = new Map<string, CopyPair>()
  let stores: Awaited<typeof import('~/server/agent-docs/store')> | null = null
  try { stores = await import('~/server/agent-docs/store') } catch { stores = null }
  for (const id of ids) {
    const [workspace, global] = stores
      ? await Promise.all([stores.agentDocStore.detail(id).catch(() => null), stores.globalAgentDocStore.detail(id).catch(() => null)])
      : [null, null]
    copies.set(id, {
      workspace: workspace?.overrideText ? parseAgentDoc(workspace.overrideText) : null,
      global: global?.overrideText ? parseAgentDoc(global.overrideText) : null,
    })
  }
  return copies
}

const revisionView = (item: AgentSectionOverride): SelfRevision => ({ doc: item.doc, section: item.section, text: item.text, by: item.by, why: item.why ?? '', at: item.at })

/**
 * What an agent is made of this session, as a turn assembles it: its system prompt in parts (the session frame, the
 * profile's Instructions, each toolset's rules), each labelled with its doc, section and where it comes from; its
 * toolsets, its tools with their descriptions, its subagents and this session's changes. `context` is a turn's context
 * (or one with only what the rules read), `toolsets` the turn's implementations, `overrides` the session's own.
 */
export async function describeSelf(context: ToolsetContext, toolsets: readonly Toolset[], overrides: AgentSessionOverrides): Promise<AgentSelf> {
  const profileId = context.profileId
  const info = getProfile(profileId, context.catalog)
  const profile = await implementationOf(profileId, context.catalog)
  const loadedSettings = await context.services.settings()
  const choice = effectiveAgentModel(loadedSettings.agents[profileId], loadedSettings)
  const subject = await subjectDocOf(context)
  const values = profile && subject ? await profile.values(subject, context.services) : null
  const profileDocId = profile ? profileDoc(profile) : `profiles/${profileId}`
  const copies = await copiesOf([SESSION_DOC, profileDocId, ...toolsets.map((toolset) => `toolsets/${toolset.id}`)])
  const sourceOf = (doc: string, section: string): SelfSource => {
    const key = sectionKey(section)
    if (overrides.sections?.some((item) => item.doc === doc && sectionKey(item.section) === key)) return 'session'
    const copy = copies.get(doc)
    if (copy?.workspace?.sections.some((item) => item.key === key)) return 'workspace'
    if (copy?.global?.sections.some((item) => item.key === key)) return 'global'
    return 'shipped'
  }
  const docs = context.docs

  const systemPrompt: SelfPart[] = [{ doc: SESSION_DOC, section: 'Instructions', source: sourceOf(SESSION_DOC, 'Instructions'), text: docs.text(SESSION_DOC, 'Instructions') }]
  const agentText = overrides.systemPrompt ?? (values ? docs.render(profileDocId, 'Instructions', values) : docs.text(profileDocId, 'Instructions'))
  systemPrompt.push({ doc: profileDocId, section: 'Instructions', source: overrides.systemPrompt !== undefined ? 'session' : sourceOf(profileDocId, 'Instructions'), text: agentText })
  for (const toolset of toolsets) {
    if (!toolset.instructions) continue
    const doc = `toolsets/${toolset.id}`
    systemPrompt.push({ doc, section: 'Instructions', source: sourceOf(doc, 'Instructions'), text: await toolset.instructions(context) })
  }

  const toolsetOf = new Map<string, string>()
  for (const toolset of toolsets) {
    for (const [name, enabled] of Object.entries(getToolset(toolset.id, context.catalog)?.tools ?? {})) {
      if (enabled && context.tools.has(name)) toolsetOf.set(name, toolset.id)
    }
  }
  const tools: SelfTool[] = [...context.tools.values()].map((tool) => ({
    name: tool.name, toolset: toolsetOf.get(tool.name) ?? '', description: tool.description, locked: Boolean(tool.locked),
    enabled: Boolean(tool.locked) || overrides.tools?.[tool.name] !== false, subagent: tool.agent ?? '',
  }))
  const subagents = (await Promise.all(toolsets.map(async (toolset) => (await toolset.subagents?.(context)) ?? [])))
    .flat()
    .map((item) => ({ id: item.id, label: item.label, instructions: item.instructions }))

  return {
    profile: { id: profileId, name: info?.name ?? profileId, subject: info?.subject ?? '' },
    model: { provider: choice?.provider ?? '', model: choice?.model ?? '', images: context.images },
    systemPromptChanged: overrides.systemPrompt !== undefined,
    systemPrompt,
    toolsets: toolsets.map((toolset) => ({ id: toolset.id, label: getToolset(toolset.id, context.catalog)?.label ?? toolset.id })),
    tools,
    subagents,
    revisions: (overrides.sections ?? []).map(revisionView),
  }
}

const clip = (text: string | undefined | null, max: number) => {
  const flat = text ?? ''
  return flat.length > max ? `${flat.slice(0, Math.max(0, max - 1))}…` : flat
}

type TurnStep = { kind: string; name: string; input: string; thinking: string; output: string; error: boolean }
type TurnView = { turn: number; at: string; model: string; phase: string; request: string; reply: string; thinking: string; steps: TurnStep[] }

/** A turn's log as the agent reads it: summary turns are short, a single turn is given in full. */
function stepsOf(trace: readonly AgentTraceEntry[], full: boolean): TurnStep[] {
  const max = full ? { thinking: 3000, input: 1000, output: 1500, steps: 120 } : { thinking: 400, input: 200, output: 300, steps: 25 }
  return trace.slice(0, max.steps).map((entry): TurnStep => {
    const kind = entry.agent ? `${entry.kind} (${entry.agent})` : entry.kind
    switch (entry.kind) {
      case 'model': return { kind, name: '', input: '', thinking: clip(entry.reasoning, max.thinking), output: clip(entry.text, max.output), error: false }
      case 'tool': return { kind, name: entry.name, input: clip(entry.input, max.input), thinking: '', output: clip(entry.output, max.output), error: entry.error }
      case 'ask': return { kind, name: entry.label, input: '', thinking: clip(entry.reasoning, max.thinking), output: clip(entry.text, max.output), error: entry.error }
      case 'steer': return { kind, name: '', input: clip(entry.text, max.input), thinking: '', output: entry.delivered ? 'delivered' : 'not yet delivered', error: false }
      case 'task': return { kind, name: entry.task ?? '', input: clip(entry.text, max.input), thinking: '', output: clip(entry.report, max.output), error: entry.status === 'failed' }
      default: return { kind, name: '', input: '', thinking: '', output: '', error: false }
    }
  })
}

/** One finished request of the conversation: what was asked, what it kept of its thinking and what it did. */
function turnView(doc: SubjectDocument, message: AgentMessage, number: number, full: boolean): TurnView {
  const turn = message.turn!
  const reply = doc.messages.find((item) => item.role === 'assistant' && item.id === message.runId)
  const trace = turn.trace ?? []
  // a log whose model steps keep their own thinking shows that; an older log keeps the turn's whole reasoning instead
  const stepsThink = trace.some((entry) => entry.kind === 'model' && Boolean(entry.reasoning))
  return {
    turn: number,
    at: new Date(turn.startedAt).toISOString(),
    model: turn.model,
    phase: turn.phase,
    request: clip(message.content, full ? 2000 : 600),
    reply: clip(reply?.content, full ? 2000 : 600),
    thinking: stepsThink ? '' : clip(turn.reasoning, full ? 3000 : 400),
    steps: stepsOf(trace, full),
  }
}

const optionalInt = (max: number) => v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(max)))

function register(context: ToolsetContext) {
  const describe = (name: string) => context.docs.render(DOC, `Tool: ${name}`, {})
  // Every tool here is always offered: a session's /tools cannot turn an agent's view of itself off.
  const offer = <T extends v.GenericSchema>(name: string, input: T, run: (data: v.InferOutput<T>) => Promise<AgentToolResult>) => {
    useConfiguredTool(context, SELF_TOOLSET, defineTool({
      name, description: describe(name), input, locked: true,
      run: (call) => once(context, call.toolCallId, () => run(call.data)),
    }) as AgentTool<T>)
  }

  offer('my_setup', v.object({}), async () => {
    const { toolsets: implementations } = await import('./index')
    const active = context.toolsets.map((id) => implementations[id]).filter((toolset): toolset is Toolset => Boolean(toolset))
    return { output: await describeSelf(context, active, await overridesNow(context)) }
  })

  offer('my_turns', v.object({ count: optionalInt(10), turn: optionalInt(200) }), async (data): Promise<AgentToolResult> => {
    const doc = await subjectDocOf(context)
    if (!doc) return { output: { ok: false, error: 'This conversation no longer exists.' } }
    const requests = doc.messages.filter((item) => item.role === 'user' && Boolean(item.turn)).reverse()
    if (data.turn !== undefined) {
      const message = requests[data.turn - 1]
      if (!message) return { output: { ok: false, error: requests.length ? `There are ${requests.length} finished turns; turn is 1 to ${requests.length}, 1 being the newest.` : 'No turn has finished yet.' } }
      return { output: { ok: true, total: requests.length, turns: [turnView(doc, message, data.turn, true)] } }
    }
    return { output: { ok: true, total: requests.length, turns: requests.slice(0, data.count ?? 3).map((message, index) => turnView(doc, message, index + 1, false)) } }
  })

  offer('revise_self', v.object({
    doc: v.pipe(v.string(), v.minLength(1), v.maxLength(context.policies.validation.identifierChars)),
    section: v.pipe(v.string(), v.minLength(1), v.maxLength(context.policies.validation.identifierChars)),
    text: v.pipe(v.string(), v.minLength(1), v.maxLength(context.policies.validation.instructionChars)),
    why: v.pipe(v.string(), v.minLength(1), v.maxLength(context.policies.validation.activityLabelChars)),
  }), async (data): Promise<AgentToolResult> => {
    try {
      const changed = await reviseSection({
        profileId: context.profileId, subjectId: context.subject.id, services: context.services, catalog: context.catalog, policies: context.policies,
        doc: data.doc, section: data.section, text: data.text, by: 'agent', why: data.why,
      })
      return { output: { ok: true, doc: changed.doc, section: changed.section, scope: 'this session', promotable: true } }
    } catch (error) {
      return { output: { ok: false, error: errorText(error) } }
    }
  })

  offer('my_revisions', v.object({}), async () => {
    const overrides = await overridesNow(context)
    return {
      output: {
        ok: true,
        systemPromptChanged: overrides.systemPrompt !== undefined,
        toolsOff: Object.entries(overrides.tools ?? {}).filter(([, enabled]) => !enabled).map(([name]) => name),
        revisions: (overrides.sections ?? []).map(revisionView),
      },
    }
  })
}

export const agentSelfToolset: Toolset = {
  id: SELF_TOOLSET,
  instructions: (context) => context.docs.render(DOC, 'Instructions', {}),
  register,
}
