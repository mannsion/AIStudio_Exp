import { errorText, type JsonValue } from './tools'
import { createHmac, timingSafeEqual } from 'node:crypto'
import { Buffer } from 'node:buffer'
import { conductorServiceConfig } from '../services/local-service'
import { runInTurn } from './turn-context'
import type {
  AgentImage, AgentModelPlan, AgentStateRefresh, AgentTurnOutcome, AgentTurnPlan, ToolCallResult, ToolProviderRequest,
} from '../../../../../infrastructure/conductor/contracts/agents'
import { filterAgentImages } from '../../../../../infrastructure/conductor/contracts/agents'
import type { AgentDocs } from '../../lib/agent-docs/docs'
import { activeToolsets, getProfile, getToolset } from '../../lib/agents/catalog'
import { conversationBudget, estimateTokens, messageLine, unsummarized } from '../../lib/agents/context'
import type { AgentActivity, AgentMessage } from '../../lib/agents/types'
import type { AppCatalog } from '../../lib/catalog/schema'
import type { AppPolicies } from '../../lib/policies/schema'
import { processSingleton } from '../process-singleton'
import { resolveAgentModel, type AgentModel } from './model'
import { getProfileImplementation, profileDoc, type AgentProfile } from './profiles'
import type { AgentServices } from './services'
import { subjectAdapters, type SubjectAdapter, type SubjectDocument } from './subjects'
import { toolsets as toolsetImplementations, type Toolset, type ToolsetContext } from './toolsets'
import { describeSelf, SELF_TOOLSET, type AgentSelf } from './toolsets/self'
import { overlayAgentDocs } from '../../lib/agent-docs/overlay'
import type { AgentSessionOverrides } from '../../lib/agents/overrides'
import { toJsonSchema } from './json-schema'
import { toolInput, withNotes } from './tool-arguments'
import type { AgentTurnClient } from './conductor'
import { pluginForAgent } from '~/plugins/registry/manifests'
import { createRedactor, type Redactor } from '~/server/models-policy/redact'

/**
 * The app as Conductor's workspace tool provider. Conductor runs agent turns; everything that touches a
 * workspace stays here. For each turn the app mints a capability token scoped to one workspace store and one
 * owner subject (profile + subject id); Conductor presents it on every RPC (`/api/internal/agents`) and the
 * app runs the operation with that workspace's store: `prepare` (the turn plan: rendered agent words, the
 * conversation and the tool declarations), `tool` (one workspace tool call), `compacted` (the new summary),
 * `cancel` (stop the turn's tool work, e.g. its image run) and `finish` (save the outcome on the request,
 * then revoke the token). A token for another workspace, subject or turn is refused.
 */

export type Captured = { info: AgentProfile['info']; profile: AgentProfile; services: AgentServices; adapter: SubjectAdapter; policies: AppPolicies; catalog: AppCatalog }

export type Grant = {
  token: string
  storeId: string
  /** The tab session that started the turn; tools run under a session attached to the same workspace. */
  tabSession: string | null
  profileId: string
  subjectId: string
  sessionId: string
  turnId: string
  /** The request the turn answers; null for a compaction-only grant. */
  messageId: string | null
  live: LiveTurn | null
}

type LiveTurn = {
  captured: Captured; context: ToolsetContext; controller: AbortController; activity: AgentActivity[]; pushing: ReturnType<typeof setTimeout> | null
  /** This session's `/sysprompt` and `/tools` overrides, read once when the turn was prepared. */
  overrides: { systemPrompt?: string; tools?: Record<string, boolean> } | null
  /** The turn's toolsets, so their `finish` runs when the turn ends. */
  toolsets: Toolset[]
  /** Hides the names of models the workspace's NSFW setting hides from everything the turn sends and shows. */
  redact: Redactor
}

/** `/inspect`: the agent's instructions (shipped and this session's override), the whole system prompt it gets, its State, its tools and docs. */
export type AgentInspection = {
  systemPrompt: { shipped: string; override: string | null; full: string }
  state: string
  /** agent: set for a subagent's own tool (the model scout's), which only that subagent is offered. */
  tools: { name: string; toolset: string; agent: string | null; description: string; locked: boolean; enabled: boolean }[]
  docs: { id: string; text: string }[]
}

export class ToolProviderRequestError extends Error {
  constructor(readonly status: number, message: string) {
    super(message)
    this.name = 'ToolProviderRequestError'
  }
}

export function describeError(error: unknown, fallback: string, policies: AppPolicies): string {
  if (!(error instanceof Error)) return fallback
  const cause = error.cause instanceof Error ? ` ${errorText(error.cause)}` : ''
  return `${errorText(error)}${cause}`.slice(0, policies.validation.errorChars)
}

/** An activity's texts within what a saved turn accepts (label, detail), so a long label never fails saving the turn. */
function boundedActivity<T extends Partial<Pick<AgentActivity, 'label' | 'detail'>>>(activity: T, policies: AppPolicies): T {
  const clip = (text: string, max: number) => text.length > max ? `${text.slice(0, Math.max(0, max - 1))}…` : text
  return {
    ...activity,
    ...(typeof activity.label === 'string' ? { label: clip(activity.label, policies.validation.activityLabelChars) } : {}),
    ...(typeof activity.detail === 'string' ? { detail: clip(activity.detail, policies.validation.errorChars) } : {}),
  }
}

const base64url = (bytes: Uint8Array) => btoa(String.fromCharCode(...bytes)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')

/**
 * Capability tokens are signed, not just remembered: an app restart (or reload) mid-turn keeps the turn's tool calls
 * working, because the token itself carries its scope and the app verifies its signature with the secret it already
 * shares with Conductor. Revocation still removes it from the live map; a revoked turn is also over in Conductor.
 */
function signingKey(): string {
  const token = conductorServiceConfig().token
  if (!token) throw new ToolProviderRequestError(503, 'Conductor has not started yet.')
  return token
}

type GrantScope = Omit<Grant, 'token' | 'live'>

function signGrant(scope: GrantScope): string {
  const payload = base64url(new TextEncoder().encode(JSON.stringify({ ...scope, nonce: base64url(crypto.getRandomValues(new Uint8Array(12))) })))
  return `${payload}.${createHmac('sha256', signingKey()).update(payload).digest('base64url')}`
}

function verifyGrant(token: string): GrantScope | null {
  const [payload, signature] = token.split('.')
  if (!payload || !signature) return null
  const expected = createHmac('sha256', signingKey()).update(payload).digest()
  const presented = Buffer.from(signature, 'base64url')
  if (presented.length !== expected.length || !timingSafeEqual(presented, expected)) return null
  try {
    const { nonce: _nonce, ...scope } = JSON.parse(new TextDecoder().decode(Buffer.from(payload, 'base64url'))) as GrantScope & { nonce?: string }
    return scope
  } catch { return null }
}

export type ToolProviderOptions = {
  services: () => Promise<AgentServices>
  /** Live tool activity is pushed to Conductor while a tool call runs. */
  conductor: () => AgentTurnClient
  /** Run `fn` with the grant's workspace as the open store (the app's session binding; tests run directly). */
  bind?: <T>(grant: Grant, fn: () => Promise<T>) => Promise<T>
  key?: string
}

export function createToolProvider(options: ToolProviderOptions) {
  const grants = processSingleton(options.key ?? 'agents.grants', () => new Map<string, Grant>())
  // Delegating agents wait for a turn to be saved: `expect` registers before the request is submitted, `settle` resolves it.
  const waiting = processSingleton(`${options.key ?? 'agents.grants'}.settled`, () => new Map<string, () => void>())
  const settle = (turnId: string) => { const done = waiting.get(turnId); waiting.delete(turnId); done?.() }
  const bind = options.bind ?? (<T>(_grant: Grant, fn: () => Promise<T>) => fn())

  async function resolve(profileId: string): Promise<Captured> {
    const live = await options.services()
    const [catalog, policies] = await Promise.all([live.catalog(), live.policies()])
    const info = getProfile(profileId, catalog)
    const profile = getProfileImplementation(profileId, catalog)
    const owner = info ? pluginForAgent(profileId, info.subject) : null
    if (!info || !profile || !owner) throw new Error(`Unknown agent "${profileId}".`)
    const captured = await live.capture(policies, owner.id)
    const services = { ...captured, catalog: async () => catalog, policies: async () => policies }
    if (!Object.hasOwn(services.subjects, info.subject)) throw new Error('This agent’s plugin did not provide its declared subject adapter.')
    return { info, profile, services, catalog, policies, adapter: subjectAdapters(services)[info.subject] }
  }

  /** The agent's model: the session's own choice (`overrides.model`) when it has one, else its Settings › Agents choice. */
  async function modelFor(profile: AgentProfile, services: AgentServices, subjectId?: string): Promise<AgentModel> {
    const own = subjectId ? (await sessionOverridesOf(profile, services, subjectId)).model : undefined
    const choice = own ?? (await services.settings()).agents[profile.info.id] ?? { provider: '', model: '' }
    return await resolveAgentModel(choice, profile.info.name.toLowerCase(), services)
  }

  /**
   * The session's own overrides (`/sysprompt`, `/tools`, rewritten sections), read fresh; every reader of a turn's words
   * takes its section changes from here, so prepare, the State refresh, /inspect and the context meter agree.
   */
  async function sessionOverridesOf(profile: AgentProfile, services: AgentServices, subjectId: string): Promise<AgentSessionOverrides> {
    return (await profile.sessionOverrides?.(services, subjectId)) ?? {}
  }

  /** The toolsets this profile runs with now (Settings › Agents), limited to ones that work on its subject; every agent has the shared self toolset. */
  async function toolsetsFor(profile: AgentProfile, services: AgentServices): Promise<Toolset[]> {
    const catalog = await services.catalog()
    const choice = (await services.settings()).agents[profile.info.id]?.toolsets ?? {}
    return [...new Set([...activeToolsets(profile.info, choice), SELF_TOOLSET])]
      .filter((id) => { const info = getToolset(id, catalog); return info && (info.subjects === 'any' || info.subjects.includes(profile.info.subject)) })
      .map((id) => toolsetImplementations[id])
      .filter((toolset): toolset is Toolset => Boolean(toolset))
  }

  async function imageInferenceFor(profile: AgentProfile, services: AgentServices, tools: Toolset[], docs: AgentDocs, subjectId: string) {
    const catalog = await services.catalog()
    if (!tools.some((toolset) => getToolset(toolset.id, catalog)?.imageEngine)) return null
    return profile.imageInference ? await profile.imageInference(services, subjectId, docs) : await services.imageInference(profile.info.id, docs)
  }

  async function toolRules(tools: Toolset[], context: ToolsetContext) {
    const rules: string[] = []
    for (const toolset of tools) if (toolset.instructions) rules.push(await toolset.instructions(context))
    return rules.join('\n\n')
  }

  /** A context with only what instructions read (no turn running): the context meter. */
  async function ruleContext(captured: Captured, subjectId: string, tools: Toolset[], images: boolean): Promise<ToolsetContext> {
    const { profile, services, catalog, policies } = captured
    const docs = overlayAgentDocs(await services.docs(), (await sessionOverridesOf(profile, services, subjectId)).sections ?? [])
    return {
      sessionId: '', ownerId: subjectId, messageId: '', request: '', model: '', catalog, policies, signal: new AbortController().signal, calls: new Map(),
      toolCalls: 0, resultTokens: 0, runs: 0, unfinished: new Set(), record: () => '', update: () => {}, tools: new Map(), toolsets: tools.map((toolset) => toolset.id),
      profileId: profile.info.id, subject: { kind: profile.info.subject, id: subjectId }, services, docs, imageInference: await imageInferenceFor(profile, services, tools, docs, subjectId), images,
    }
  }

  /** The instructions a turn would read now with `doc`'s conversation, as the session doc renders them (context meter). */
  async function instructionsFor(captured: Captured, doc: SubjectDocument, contextWindow: number): Promise<string> {
    const { profile, services, policies } = captured
    const tools = await toolsetsFor(profile, services)
    const model = await modelFor(profile, services, doc.id)
    const context = await ruleContext(captured, doc.id, tools, model.images)
    let budget = conversationBudget(contextWindow, policies.agents)
    const recent: string[] = []
    for (const message of [...unsummarized(doc.messages, doc.memory)].filter((item) => item.status !== 'pending' && item.status !== 'queued').reverse()) {
      const line = messageLine(message)
      const size = estimateTokens(line, policies.agents)
      if (size > budget && recent.length) break
      recent.unshift(line)
      budget -= size
    }
    const values = await profile.values(doc, services)
    const conversation = context.docs.render('session', 'Conversation', { summary: doc.memory.summary.trim(), recent: recent.join('\n\n') })
    const request = context.docs.text('session', 'Request')
    const inSystem = !request || /\{\{[#^]?conversation\}\}/.test(context.docs.text('session', 'Instructions'))
    const system = context.docs.render('session', 'Instructions', { agent: context.docs.render(profileDoc(profile), 'Instructions', values), tools: await toolRules(tools, context), conversation: inSystem ? conversation : '' })
    return request ? `${system}\n\n${context.docs.render('session', 'Request', { state: context.docs.render(profileDoc(profile), 'State', values), conversation: inSystem ? '' : conversation, request: '' })}` : system
  }

  /**
   * The turn message's text and its attached pictures. When the model takes images, attachment
   * lines are numbered so they match the pictures in `images` (same order); a null picture (the
   * adapter has none, or it no longer reads) still gets its numbered description, just no picture.
   * When the model takes no images the list stays metadata-only, as before.
   */
  async function promptFor(services: AgentServices, policies: AppPolicies, message: AgentMessage, takesImages: boolean): Promise<{ prompt: string; images: AgentImage[] }> {
    if (!message.attachments?.length) return { prompt: message.content, images: [] }
    const lines: string[] = []
    const images: AgentImage[] = []
    for (const [index, item] of message.attachments.entries()) {
      const description = await services.describeAttachment(item, policies)
      lines.push(takesImages ? `${index + 1}. ${description}` : `- ${description}`)
      if (takesImages) {
        const image = await services.attachmentImage(item, policies)
        if (image) images.push(image)
      }
    }
    const heading = takesImages ? 'Attachments (pictures attached in this order):' : 'Attachments:'
    return { prompt: `${message.content}\n\n${heading}\n${lines.join('\n')}`, images }
  }

  function pushActivity(grant: Grant) {
    const live = grant.live
    if (!live || live.pushing) return
    live.pushing = setTimeout(() => {
      live.pushing = null
      void options.conductor().activity(grant.storeId, grant.turnId, structuredClone(live.activity)).catch(() => {})
    }, 150)
  }

  async function prepare(grant: Grant, mode: 'turn' | 'compact'): Promise<AgentTurnPlan> {
    const captured = await resolve(grant.profileId)
    const { profile, services, adapter, policies, catalog } = captured
    const doc = await adapter.store.get(grant.subjectId)
    if (!doc) throw new ToolProviderRequestError(409, 'This conversation no longer exists.')
    let message: AgentMessage | null = null
    if (mode === 'turn') {
      message = doc.messages.find((item) => item.id === grant.messageId) ?? null
      if (!message || (message.status !== 'queued' && message.status !== 'pending')) throw new ToolProviderRequestError(409, 'This request is no longer waiting to run.')
    }
    const model = await modelFor(profile, services, grant.subjectId)
    // this session's rewritten sections lie over the effective docs for every reader of the turn's words
    const overrides = await sessionOverridesOf(profile, services, grant.subjectId)
    const docs = overlayAgentDocs(await services.docs(), overrides.sections ?? [])
    const tools = mode === 'turn' ? await toolsetsFor(profile, services) : []
    const controller = new AbortController()
    // a model the NSFW setting hides is never named to the agent or in the chat, even one a saved choice still holds
    const redact = createRedactor(await import('~/server/models-policy/enforce').then((module) => module.hiddenModelNames()).catch(() => new Set<string>()))
    const live: LiveTurn = { captured, controller, activity: [], pushing: null, context: null as unknown as ToolsetContext, overrides: null, toolsets: tools, redact }
    const context: ToolsetContext = {
      sessionId: grant.sessionId, ownerId: grant.subjectId, messageId: message?.id ?? '', request: message?.content ?? '', model: `${model.provider} / ${model.model}`,
      signal: controller.signal, calls: new Map(), toolCalls: 0, runs: 0, resultTokens: 0, unfinished: new Set(), tools: new Map(), toolsets: tools.map((toolset) => toolset.id),
      ask: (question) => options.conductor().ask(grant.storeId, grant.turnId, question),
      profileId: profile.info.id, subject: { kind: profile.info.subject, id: grant.subjectId }, services, catalog, policies, docs,
      imageInference: await imageInferenceFor(profile, services, tools, docs, grant.subjectId), images: model.images,
      record: (activity) => {
        const item: AgentActivity = { ...redact.value(boundedActivity(activity, policies)), id: crypto.randomUUID(), at: Date.now() }
        live.activity.push(item)
        pushActivity(grant)
        return item.id
      },
      update: (id, patch) => {
        const item = live.activity.find((candidate) => candidate.id === id)
        if (item) Object.assign(item, redact.value(boundedActivity(patch, policies)))
        pushActivity(grant)
      },
    }
    live.context = context
    for (const toolset of tools) toolset.register?.(context)
    live.overrides = mode === 'turn' ? overrides : null
    if (overrides.tools) {
      for (const [name, enabled] of Object.entries(overrides.tools)) {
        if (enabled === false && !context.tools.get(name)?.locked) context.tools.delete(name)
      }
    }
    const half = pluginForAgent(profile.info.id, profile.info.subject)?.conductor
    const conductorToolsets = tools.filter((toolset) => toolset.conductor && half?.toolsets.includes(toolset.id)).map((toolset) => ({ id: toolset.id, descriptions: toolset.conductor!.describe(context) }))
      .filter((entry) => Object.keys(entry.descriptions).length)
    if (message && message.status === 'queued') await adapter.store.updateMessage(grant.subjectId, message.id, { status: 'pending', runId: grant.turnId })
    grant.live = live
    // The AI queue's label is informational; never make the turn wait on it.
    services.proxy.updateSession(grant.sessionId, {
      label: `${profile.info.name} · ${doc.name}`, turnId: grant.turnId,
      meta: { profile: profile.info.id, subject: profile.info.subject, subjectId: grant.subjectId, href: adapter.href(grant.subjectId), workspace: grant.storeId },
    }).catch(() => {})
    const plan: AgentModelPlan = {
      provider: model.provider, model: model.model, contextWindow: model.contextWindow, maxOutput: model.maxOutput,
      reasoning: model.tuning.thinks,
      images: model.images,
    }
    // the agent's or session's think level fitted to the model (else the policy's), its provider's names for the levels, and a speed where it has one
    if (plan.reasoning && model.effort) plan.effort = model.effort
    if (plan.reasoning && model.tuning.thinkingLevelMap) plan.thinkingLevelMap = model.tuning.thinkingLevelMap
    if (model.speed) plan.speed = model.speed
    if (plan.reasoning && policies.agents.turnThinkingTokens) plan.thinkingTokens = policies.agents.turnThinkingTokens
    const asked = message ? await promptFor(services, policies, message, model.images) : { prompt: '', images: [] }
    const prepared = { ...asked, prompt: redact.text(asked.prompt) }
    const values = mode === 'turn' ? await profile.values(doc, services) : null
    return {
      model: plan,
      images: prepared.images,
      prompt: prepared.prompt,
      templates: { instructions: docs.text('session', 'Instructions'), conversation: docs.text('session', 'Conversation'), request: docs.text('session', 'Request'), compaction: docs.text('session', 'Compaction'), compactionRequest: docs.text('session', 'Compaction request'), steer: docs.text('session', 'Steering') },
      // unchanging words (the system prompt) and what changes each turn (sent with the request): see the session doc
      // `/sysprompt` replaces the rendered Instructions for this session only.
      agent: values ? redact.text(overrides?.systemPrompt ?? docs.render(profileDoc(profile), 'Instructions', values)) : '',
      state: values ? redact.text(docs.render(profileDoc(profile), 'State', values)) : '',
      tools: mode === 'turn' ? redact.text(await toolRules(tools, context)) : '',
      summaries: { agent: docs.text(profileDoc(profile), 'Described in summaries as'), keep: docs.text(profileDoc(profile), 'Summaries keep') },
      conversation: {
        summary: redact.text(doc.memory.summary),
        messages: unsummarized(doc.messages, doc.memory).filter((item) => item.status !== 'pending' && item.status !== 'queued').map((item) => ({ id: item.id, line: redact.text(messageLine(item)) })),
      },
      limits: {
        charactersPerToken: policies.agents.charactersPerToken, conversationBudget: conversationBudget(model.contextWindow, policies.agents), recentMessages: policies.agents.recentMessages,
        responseChars: policies.agents.responseChars, reasoningBufferChars: policies.agents.reasoningBufferChars, activityEntries: policies.agents.activityEntries,
        errorChars: policies.validation.errorChars, turnIdleMs: policies.agents.turnIdleMs,
        imageTokens: policies.agents.imageTokens, traceEntries: policies.agents.traceEntries, traceChars: policies.agents.traceChars,
        window: policies.agents.window,
      },
      remoteTools: [...context.tools.values()].map((tool) => ({ name: tool.name, description: tool.description, parameters: toJsonSchema(tool.input), ...(tool.agent ? { agent: tool.agent } : {}) })),
      subagents: mode === 'turn' ? (await Promise.all(tools.map((toolset) => toolset.subagents?.(context) ?? []))).flat() : [],
      conductorToolsets,
    }
  }

  async function callTool(grant: Grant, request: Extract<ToolProviderRequest, { op: 'tool' }>): Promise<ToolCallResult> {
    const live = grant.live
    if (!live) throw new ToolProviderRequestError(409, 'The turn was not prepared.')
    live.context.signal.throwIfAborted()
    const tool = live.context.tools.get(request.name)
    if (!tool) return { output: { ok: false, error: `There is no tool named "${request.name}".` }, activity: live.activity }
    // names and values put right and what the tool can tell filled in (each said in the result); what is still wrong names its
    // parameter (what it got, what it wants), so the model fixes that one and not another
    const checked = await toolInput(tool, request.arguments ?? {})
    if (!checked.ok) return { output: { ok: false, error: checked.error }, activity: live.activity }
    // a parameter this tool has not but another tool of the turn has (set_shot given events: set_events'), with what that tool
    // needs in the same call: that tool runs too, so a call that put a field on the neighbouring tool still does what it asked
    const forwarded: { name: string; output: JsonValue }[] = []
    const failed: string[] = []
    const args = isPlainRecord(request.arguments) ? request.arguments : {}
    const own = entryNames(tool.input)
    const stray = Object.keys(args).filter((key) => !own.includes(key) && checked.notes.some((note) => note.startsWith(`"${key}" is not a parameter`)))
    if (stray.length) {
      for (const [name, other] of live.context.tools) {
        if (name === tool.name) continue
        const names = entryNames(other.input)
        const takes = stray.filter((key) => names.includes(key))
        if (!takes.length) continue
        const part = Object.fromEntries(Object.entries(args).filter(([key]) => names.includes(key)))
        const input = await toolInput(other, part)
        if (!input.ok) { failed.push(`${takes.join(', ')} belong to ${name}: ${input.error}`); continue }
        try {
          forwarded.push({ name, output: (await other.run({ data: input.data, toolCallId: `${request.toolCallId}:${name}` })).output })
          for (const key of takes) stray.splice(stray.indexOf(key), 1)
        } catch (error) {
          if (live.context.signal.aborted) throw new ToolProviderRequestError(409, 'The turn was stopped.')
          failed.push(`${takes.join(', ')} went to ${name}, which said: ${describeError(error, 'it failed.', live.captured.policies)}`)
        }
        if (!stray.length) break
      }
    }
    const extra = { ...forwarded.length ? { also_ran: forwarded.map((one) => ({ tool: one.name, result: one.output })) } : {}, ...failed.length ? { not_done: failed } : {} }
    try {
      const result = await tool.run({ data: checked.data, toolCallId: request.toolCallId })
      const output = isPlainRecord(result.output) ? { ...result.output, ...extra } as JsonValue : result.output
      return { output: live.redact.value(withNotes(output, checked.notes)), activity: structuredClone(live.activity), ...(result.images?.length ? { images: filterAgentImages(result.images) } : {}) }
    } catch (error) {
      if (live.context.signal.aborted) throw new ToolProviderRequestError(409, 'The turn was stopped.')
      // the forwarded part was the whole ask (nothing of this tool's own was given): that is a success
      if (forwarded.length && !failed.length) return { output: live.redact.value(withNotes({ ok: true, ...extra } as JsonValue, checked.notes)), activity: structuredClone(live.activity) }
      // what was left out of the call is said with the error, so the next call is right
      const left = checked.notes.filter((note) => note.includes('left out'))
      return { output: { ok: false, error: live.redact.text(describeError(error, 'The tool failed.', live.captured.policies)), ...left.length ? { left_out: left } : {}, ...extra } as JsonValue, activity: structuredClone(live.activity) }
    }
  }

  /**
   * The live window's `op: 'state'`: re-renders the profile's State with fresh values, and asks every toolset the
   * turn has whether it still has unfinished work (the first one with a note wins).
   */
  async function refreshState(grant: Grant): Promise<AgentStateRefresh> {
    const live = grant.live
    if (!live) throw new ToolProviderRequestError(409, 'The turn was not prepared.')
    const { captured, context } = live
    const { profile, services, adapter } = captured
    const doc = await adapter.store.get(grant.subjectId)
    if (!doc) throw new ToolProviderRequestError(409, 'This conversation no longer exists.')
    await services.proxy.ensureConfigured()
    const values = await profile.values(doc, services)
    const state = live.redact.text(context.docs.render(profileDoc(profile), 'State', values))
    let pending: string | null = null
    for (const toolset of live.toolsets) {
      const note = await toolset.pending?.(context)
      if (note) { pending = live.redact.text(note); break }
    }
    return { state, pending }
  }

  /**
   * A turn's outcome is saved once: Conductor's `finish` and the app settling a turn it lost contact with (`settleLost`)
   * may both reach it, and whichever comes second waits for the first and saves nothing.
   */
  const finishing = processSingleton(`${options.key ?? 'agents.grants'}.finishing`, () => new Map<string, Promise<void>>())
  function once(turnId: string, save: () => Promise<void>): Promise<void> {
    const started = finishing.get(turnId)
    if (started) return started
    const done = save()
    finishing.set(turnId, done)
    if (finishing.size > 10_000) finishing.delete(finishing.keys().next().value!)
    done.catch(() => finishing.delete(turnId))
    return done
  }

  /** The grant of a turn this process still holds, else one rebuilt from its scope (after a restart). */
  function grantFor(scope: GrantScope): Grant {
    return [...grants.values()].find((grant) => grant.turnId === scope.turnId && grant.storeId === scope.storeId) ?? { ...scope, token: '', live: null }
  }

  /**
   * A request whose turn Conductor no longer has (lost-turns.ts): with the outcome Conductor's session view still held,
   * it is saved as `finish` saves it; without one the request fails with `reason`, keeping the activity this process saw.
   * Nothing the turn started is stopped.
   */
  async function settleLost(scope: GrantScope, settled: { outcome: AgentTurnOutcome } | { reason: string; startedAt: number }) {
    const grant = grantFor(scope)
    if ('outcome' in settled) return await once(grant.turnId, () => finish(grant, settled.outcome))
    await once(grant.turnId, async () => {
      const captured = grant.live?.captured ?? await resolve(grant.profileId)
      const { adapter, policies } = captured
      try {
        if (!grant.messageId) return
        const activity = (grant.live?.activity ?? []).map((item) => boundedActivity(item.status === 'running' ? { ...item, status: 'failed' as const } : item, policies))
        const at = Date.now()
        await adapter.store.finishMessage(grant.subjectId, grant.messageId, {
          status: 'failed', error: settled.reason.slice(0, policies.validation.errorChars),
          turn: { phase: 'error', activity: structuredClone(activity.slice(-policies.agents.activityEntries)), model: '', startedAt: settled.startedAt, finishedAt: at, contextTokens: 0 },
        })
      } finally {
        if (grant.token) revoke(grant.token)
        settle(grant.turnId)
        await captured.services.proxy.updateSession(grant.sessionId, { turnId: null }).catch(() => {})
      }
    })
  }

  async function finish(grant: Grant, outcome: AgentTurnOutcome) {
    const captured = grant.live?.captured ?? await resolve(grant.profileId)
    const { adapter, policies } = captured
    try {
      if (!grant.messageId) return
      if (!outcome.ran) {
        await adapter.store.finishMessage(grant.subjectId, grant.messageId, { status: 'failed', error: outcome.error ?? 'The request could not start.' })
        return
      }
      // Work still running stops with the turn; its activity (recorded here, Conductor holds the last pushed copy) says so.
      const live = grant.live
      // a stopped turn's tools see the stop here even when Conductor's cancel call has not reached the app yet (the two race)
      if (outcome.phase === 'cancelled' && live && !live.controller.signal.aborted) live.controller.abort(new Error('Stopped.'))
      for (const stop of live?.context.unfinished ?? []) stop()
      for (const toolset of live?.toolsets ?? []) await toolset.finish?.(live!.context)
      const activity = (live ? outcome.activity.map((item) => live.activity.find((own) => own.id === item.id) ?? item) : outcome.activity).map((item) => boundedActivity(item, policies))
      if (outcome.phase === 'complete' && outcome.response.trim()) {
        await adapter.store.appendMessages(grant.subjectId, [{ id: grant.turnId, runId: grant.turnId, role: 'assistant', content: outcome.response.trim().slice(0, policies.agents.responseChars), createdAt: Date.now() }])
      }
      // A request "didn't happen" only when the agent finished nothing for it; partial work stays as done.
      const didSomething = activity.some((item) => item.status === 'done' || (item.made ?? 0) > 0)
      // Each model step of the log carries its own thinking; a log from a Conductor that does not yet keeps the turn's
      // whole reasoning instead (its end; reasoningAt is where the saved text starts, so the steps still find theirs).
      const trace = (outcome.trace ?? []).slice(-policies.agents.traceEntries)
      const stepsThink = trace.some((entry) => entry.kind === 'model' && !entry.agent && entry.reasoning !== undefined)
      const reasoning = stepsThink ? '' : outcome.reasoning
      const kept = reasoning.length > policies.agents.reasoningSavedChars ? `…${reasoning.slice(-(policies.agents.reasoningSavedChars - 1))}` : reasoning
      await adapter.store.finishMessage(grant.subjectId, grant.messageId, {
        status: outcome.phase === 'complete' || didSomething ? 'done' : 'failed',
        error: outcome.phase === 'complete' ? null : (outcome.error ?? 'The agent failed.').slice(0, policies.validation.errorChars),
        turn: {
          phase: outcome.phase, activity: structuredClone(activity.slice(-policies.agents.activityEntries)), model: outcome.model,
          startedAt: outcome.startedAt, finishedAt: outcome.finishedAt, contextTokens: outcome.contextTokens,
          ...(reasoning.trim() ? { reasoning: kept, reasoningAt: (outcome.reasoningAt ?? 0) + reasoning.length - kept.length } : {}),
          ...(trace.length ? { trace: structuredClone(trace) } : {}),
        },
      })
    } finally {
      revoke(grant.token)
      settle(grant.turnId)
      await captured.services.proxy.updateSession(grant.sessionId, { turnId: null }).catch(() => {})
    }
  }

  // Revoked tokens stay refused even though their signature is valid (a restart clears this; Conductor ends those turns).
  const revoked = processSingleton(`${options.key ?? 'agents.grants'}.revoked`, () => new Set<string>())
  function revoke(token: string) {
    revoked.add(token)
    if (revoked.size > 10_000) revoked.delete(revoked.values().next().value!)
    const grant = grants.get(token)
    if (!grant) return
    grants.delete(token)
    settle(grant.turnId)
    if (grant.live?.pushing) clearTimeout(grant.live.pushing)
    grant.live?.controller.abort(new Error('The turn ended.'))
  }

  /**
   * `/inspect`: what this session's agent reads now, assembled exactly as a turn assembles it (the same capture,
   * toolsets, overrides, rules and session doc), with nothing run or recorded.
   */
  async function inspect(profileId: string, subjectId: string): Promise<AgentInspection> {
    const captured = await resolve(profileId)
    const { profile, services, adapter, catalog } = captured
    const doc = await adapter.store.get(subjectId)
    if (!doc) throw new Error('This conversation no longer exists.')
    const tools = await toolsetsFor(profile, services)
    const model = await modelFor(profile, services, subjectId)
    const context = await ruleContext(captured, subjectId, tools, model.images)
    for (const toolset of tools) toolset.register?.(context)
    const overrides = await profile.sessionOverrides?.(services, subjectId)
    const values = await profile.values(doc, services)
    const docs = context.docs
    // what the agent would read, as it would read it: hidden models are not named here either
    const redact = createRedactor(await import('~/server/models-policy/enforce').then((module) => module.hiddenModelNames()).catch(() => new Set<string>()))
    const shipped = redact.text(docs.render(profileDoc(profile), 'Instructions', values))
    const full = redact.text(docs.render('session', 'Instructions', { agent: overrides?.systemPrompt ?? shipped, tools: await toolRules(tools, context), conversation: '' }))
    // which toolset offers a tool: the catalog's own tool flags
    const toolsetOf = new Map<string, string>()
    for (const toolset of tools) {
      for (const [name, enabled] of Object.entries(getToolset(toolset.id, catalog)?.tools ?? {})) if (enabled && context.tools.has(name)) toolsetOf.set(name, toolset.id)
    }
    return {
      systemPrompt: { shipped, override: overrides?.systemPrompt ?? null, full },
      state: redact.text(docs.render(profileDoc(profile), 'State', values)),
      tools: [...context.tools.values()].map((tool) => ({
        name: tool.name, toolset: toolsetOf.get(tool.name) ?? '', agent: tool.agent ?? null, description: tool.description,
        locked: Boolean(tool.locked), enabled: Boolean(tool.locked) || overrides?.tools?.[tool.name] !== false,
      })),
      docs: [
        { id: 'session', text: docs.text('session', 'Instructions') },
        { id: profileDoc(profile), text: docs.text(profileDoc(profile), 'Instructions') },
        ...tools.map((toolset) => ({ id: `toolsets/${toolset.id}`, text: docs.text(`toolsets/${toolset.id}`, 'Instructions') })),
      ],
    }
  }

  /**
   * What this session's agent is made of, as a turn assembles it (its system prompt in labelled parts, toolsets, tools,
   * subagents and this session's section changes): the panel's view, nothing run or recorded.
   */
  async function selfOf(profileId: string, subjectId: string): Promise<AgentSelf> {
    const captured = await resolve(profileId)
    const { profile, services, adapter } = captured
    const doc = await adapter.store.get(subjectId)
    if (!doc) throw new Error('This conversation no longer exists.')
    const tools = await toolsetsFor(profile, services)
    let images = false
    try { images = (await modelFor(profile, services, subjectId)).images } catch { /* model not configured yet */ }
    const context = await ruleContext(captured, subjectId, tools, images)
    for (const toolset of tools) toolset.register?.(context)
    return await describeSelf(context, tools, await sessionOverridesOf(profile, services, subjectId))
  }

  const provider = {
    resolve,
    modelFor,
    instructionsFor,
    inspect,
    self: selfOf,
    /** A capability for one turn (or one compaction) of one subject in one workspace. */
    mint(input: Omit<Grant, 'token' | 'live'>): Grant {
      const grant: Grant = { ...input, token: signGrant(input), live: null }
      grants.set(grant.token, grant)
      return grant
    },
    revoke,
    settleLost,
    /** A promise that resolves once the turn has saved (or its capability was revoked). Call before submitting the turn. */
    expect(turnId: string): Promise<void> {
      return new Promise<void>((resolve) => { waiting.set(turnId, resolve) })
    },
    /** Stop waiting for a turn (nobody will read its promise). */
    unexpect(turnId: string) { waiting.delete(turnId) },
    /** Requests of this session that Conductor has not reported finished yet (running or waiting). */
    outstanding(storeId: string, sessionId: string): Grant[] {
      return [...grants.values()].filter((grant) => grant.storeId === storeId && grant.sessionId === sessionId && grant.messageId)
    },
    /** Every grant of a workspace is revoked when it locks or seals. */
    revokeWorkspace(storeId: string) {
      for (const grant of [...grants.values()]) if (grant.storeId === storeId) revoke(grant.token)
    },
    /** One RPC from Conductor. `token` is the bearer it presented. */
    async handle(token: string | null, request: ToolProviderRequest): Promise<unknown> {
      let grant = token ? grants.get(token) : undefined
      // After an app restart the live map is empty; a validly signed token for a turn Conductor still runs is restored.
      if (!grant && token && !revoked.has(token)) {
        const scope = verifyGrant(token)
        if (scope) { grant = { ...scope, token, live: null }; grants.set(token, grant) }
      }
      if (!grant) throw new ToolProviderRequestError(401, 'This agent capability is unknown or has expired.')
      if (!request || typeof request !== 'object' || request.turnId !== grant.turnId) throw new ToolProviderRequestError(403, 'This capability does not cover that turn.')
      return await runInTurn(grant.turnId, () => bind(grant!, async () => {
        switch (request.op) {
          case 'prepare': return await prepare(grant, request.mode === 'compact' ? 'compact' : 'turn')
          case 'tool': return await callTool(grant, request)
          case 'state': return await refreshState(grant)
          case 'compacted': {
            const { adapter } = grant.live?.captured ?? await resolve(grant.profileId)
            if (typeof request.summary !== 'string' || !request.summary.trim() || typeof request.through !== 'string') throw new ToolProviderRequestError(400, 'A summary needs its text and last message.')
            await adapter.store.setMemory(grant.subjectId, { summary: request.summary.trim(), through: request.through, compactedAt: Date.now() })
            return { ok: true }
          }
          case 'cancel': {
            // stopping the agent stops its turn only: the renders and jobs it started keep running (the AI queue cancels work)
            grant.live?.controller.abort(new Error('Stopped.'))
            return { ok: true }
          }
          case 'finish': await once(grant.turnId, () => finish(grant, request.outcome)); return { ok: true }
          default: throw new ToolProviderRequestError(400, 'Unknown tool provider operation.')
        }
      }))
    },
  }
  return provider
}

export type ToolProvider = ReturnType<typeof createToolProvider>

/** The HTTP face of the tool provider: `POST /api/internal/agents` with the turn's capability as bearer. */
export async function toolProviderResponse(request: Request, provider: ToolProvider): Promise<Response> {
  if (request.method !== 'POST') return Response.json({ error: { message: 'Method not allowed.' } }, { status: 405 })
  const token = request.headers.get('authorization')?.replace(/^Bearer /, '') ?? null
  let body: ToolProviderRequest
  try { body = await request.json() as ToolProviderRequest } catch { return Response.json({ error: { message: 'Expected a JSON body.' } }, { status: 400 }) }
  try {
    return Response.json(await provider.handle(token, body) ?? { ok: true })
  } catch (error) {
    const status = error instanceof ToolProviderRequestError ? error.status : 422
    return Response.json({ error: { message: error instanceof Error ? error.message : String(error) } }, { status })
  }
}

const isPlainRecord = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)

/** The parameter names of a tool's input (an object schema, maybe wrapped). */
function entryNames(schema: unknown): string[] {
  let node = schema as { type?: string; wrapped?: unknown; entries?: Record<string, unknown> } | undefined
  while (node && !node.entries && node.wrapped) node = node.wrapped as typeof node
  return Object.keys(node?.entries ?? {})
}
