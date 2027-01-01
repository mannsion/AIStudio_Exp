import * as v from 'valibot'
import type { AgentSessionView } from '../../../../../infrastructure/conductor/contracts/agents'
import { agentSessionId, getProfile, parseAgentSessionId } from '../../lib/agents/catalog'
import { conversationBudget, estimateTokens, messageLine, unsummarized } from '../../lib/agents/context'
import type { AgentAttachment, AgentContextInfo, AgentMessage, AgentTurn } from '../../lib/agents/types'
import type { ImageJob } from '../../lib/image-runs/types'
import { createAgentValidation } from '../../lib/agents/validation'
import { beforeWorkspaceChange, mirrorableWorkspaces } from '../workspaces/session'
import { attachSession, currentSessionId, getSession, runWithSession, sessionsOn, touchSession } from '../workspaces/sessions'
import { createAgentTurnClient, type AgentTurnClient } from './conductor'
import { createToolProvider, ToolProviderRequestError, type Captured, type Grant, type ToolProvider } from './provider'
import { LOST_TURN_REASON, lostRequests } from '../../lib/agents/lost-turns'
import { appServices, type AgentServices } from './services'
import { pluginForAgent } from '~/plugins/registry/manifests'

/** What the AI queue shows for an agent's requests: its profile and feature ("Scripts director (Video Scripts)"), never the subject's name. */
function agentSource(info: { id: string; name: string; subject?: string }) {
  const feature = pluginForAgent(info.id, info.subject)?.label
  return { kind: 'agent', label: feature ? `${info.name} (${feature})` : info.name }
}

/**
 * Agent sessions, as the app sees them: one per profile and subject ('hero-designer:<hero id>'). Conductor
 * runs the turns (infrastructure/conductor/server/agents/turns.ts): one at a time per session, later requests
 * waiting in its queue, even after the screen closes. The app saves every request in the subject's own
 * document before Conductor sees it, mints the turn's capability for its tool provider (./provider.ts), and
 * saves how the turn ended when Conductor reports it. Live turn state comes from Conductor (`agent.turn`
 * events, or its session view); the conversation is read from the workspace.
 */
export type QueuedRequest = { messageId: string; text: string; createdAt: number }

export type AgentSessionState = {
  sessionId: string
  profileId: string
  subjectId: string
  /** The subject's name, e.g. the hero's. */
  label: string
  href: string
  /** The running turn, or the last one Conductor ran. */
  turn: AgentTurn | null
  queued: QueuedRequest[]
  /** The subject's image run (live or last), shown under the activity that started it. */
  job: ImageJob | null
}

/** What another agent gets back from a request it sent into a session. */
export type DelegateResult = {
  status: 'done' | 'failed' | 'working' | 'queued'
  turnId: string
  messageId: string
  /** The agent's answer once done; the failure text when failed; null while it works. */
  reply: string | null
}

export type AgentSessionDependencies = {
  services: () => Promise<AgentServices>
  conductor: () => AgentTurnClient
  /** The requesting tab session's workspace (the store a new turn belongs to). */
  workspace: () => string | null
  provider?: ToolProvider
  /** Where Conductor reaches the tool provider when it has no configured app address (tests). */
  providerUrl?: () => string | undefined
  key?: string
}

const isBusy = (view: AgentSessionView | null | undefined) => Boolean(view?.turn?.running || view?.queued.length)

export function createAgentSessions(deps: AgentSessionDependencies) {
  const provider = deps.provider ?? createToolProvider({ services: deps.services, conductor: deps.conductor, key: deps.key ? `${deps.key}.grants` : undefined })

  function workspace(): string {
    const storeId = deps.workspace()
    if (!storeId) throw new Error('Open a workspace first.')
    return storeId
  }

  async function remote(storeId: string, sessionId: string): Promise<AgentSessionView | null> {
    if (!provider.outstanding(storeId, sessionId).length) return null
    return (await deps.conductor().sessions(storeId).catch(() => [])).find((entry) => entry.sessionId === sessionId) ?? null
  }

  async function state(profileId: string, subjectId: string, view: AgentSessionView | null, label?: string): Promise<AgentSessionState> {
    const { adapter } = await provider.resolve(profileId)
    return {
      sessionId: agentSessionId(profileId, subjectId), profileId, subjectId, label: label ?? subjectId, href: adapter.href(subjectId),
      turn: view?.turn ? structuredClone(view.turn) as AgentTurn : null,
      queued: (view?.queued ?? []).map((item) => ({ messageId: item.messageId, text: item.text, createdAt: item.createdAt })),
      job: await adapter.job(subjectId).catch(() => null),
    }
  }

  /**
   * Sessions with a request being saved and handed to Conductor. Until its grant exists the session looks idle, so a
   * live-state read in that window must not mark the new request as left behind by a restart.
   */
  const submitting = new Map<string, number>()
  const submittingKey = (storeId: string, sessionId: string) => `${storeId}\n${sessionId}`

  async function enqueue(input: { profileId: string; subjectId: string; turnId?: string; from?: string } & ({ request: { message: string; attachments?: AgentAttachment[] } } | { retry: string })): Promise<AgentSessionState & { turnId: string; messageId: string }> {
    const storeId = workspace()
    const captured = await provider.resolve(input.profileId)
    const { info, profile, services, adapter, policies } = captured
    const doc = await adapter.store.get(input.subjectId)
    if (!doc) throw new Error('This conversation no longer exists.')
    const retry = 'retry' in input ? doc.messages.find((message) => message.id === input.retry) : null
    if ('retry' in input && (!retry || retry.role !== 'user' || retry.status !== 'failed')) throw new Error('Only requests that did not run can be retried.')
    const candidate = 'request' in input ? input.request : { message: retry!.content, attachments: retry!.attachments }
    const validation = createAgentValidation(policies)
    const content = v.parse(validation.agentRequestText, candidate.message)
    const attachments = v.parse(validation.agentAttachmentsSchema, candidate.attachments ?? [])
    for (const attachment of attachments) await services.describeAttachment(attachment, policies)
    // Fail fast when nothing can run it (no silent model fallback); the turn resolves the model again when it starts.
    await provider.modelFor(profile, services, input.subjectId)
    await services.proxy.ensureConfigured()
    const sessionId = agentSessionId(info.id, input.subjectId)
    // claimed in the same step as the check, so two requests sent at once never both start as running: the second queues
    const key = submittingKey(storeId, sessionId)
    const inFlight = submitting.get(key) ?? 0
    submitting.set(key, inFlight + 1)
    const busy = inFlight > 0 || provider.outstanding(storeId, sessionId).length > 0
    const turnId = input.turnId ?? crypto.randomUUID()
    const from = input.from ?? retry?.from
    const message: AgentMessage = {
      id: crypto.randomUUID(), role: 'user', content, createdAt: Date.now(), error: null,
      ...(busy ? { status: 'queued' as const } : { status: 'pending' as const, runId: turnId }),
      ...(attachments.length ? { attachments } : {}),
      ...(from ? { from } : {}),
    }
    let grant: ReturnType<typeof provider.mint>
    try {
      if ('retry' in input) await adapter.store.retryMessage(input.subjectId, input.retry, message)
      else await adapter.store.appendMessages(input.subjectId, [message])
      grant = provider.mint({ storeId, tabSession: currentSessionId(), profileId: info.id, subjectId: input.subjectId, sessionId, turnId, messageId: message.id })
    } finally {
      const left = (submitting.get(key) ?? 1) - 1
      if (left) submitting.set(key, left); else submitting.delete(key)
    }
    try {
      const view = await deps.conductor().submit({
        turnId, workspaceId: storeId, sessionId, profileId: info.id, subjectId: input.subjectId, messageId: message.id, text: content, source: agentSource(info),
        provider: { token: grant.token, ...(deps.providerUrl?.() ? { url: deps.providerUrl!() } : {}) },
      })
      return { ...await state(info.id, input.subjectId, view, doc.name), turnId, messageId: message.id }
    } catch (error) {
      provider.revoke(grant.token)
      await adapter.store.finishMessage(input.subjectId, message.id, { status: 'failed', error: error instanceof Error ? error.message.slice(0, policies.validation.errorChars) : 'The request could not start.' }).catch(() => {})
      throw error
    }
  }

  async function cancelQueued(sessionId: string, messageId: string, steered = false, inStore?: string) {
    const parsed = parseAgentSessionId(sessionId)
    if (!parsed) throw new Error(`Unknown agent session "${sessionId}".`)
    const storeId = inStore ?? workspace()
    const grant = provider.outstanding(storeId, sessionId).find((entry: Grant) => entry.messageId === messageId)
    const view = grant ? await deps.conductor().cancelTurn(storeId, grant.turnId) : await remote(storeId, sessionId)
    const { adapter } = await provider.resolve(parsed.profileId)
    if (!grant) await adapter.store.updateMessage(parsed.subjectId, messageId, { status: 'failed', error: 'Cancelled before it ran.' })
    if (steered) await adapter.store.deleteMessage(parsed.subjectId, messageId)
    return await state(parsed.profileId, parsed.subjectId, view)
  }

  /**
   * Settles the subject's open requests that no turn in Conductor answers any more (lost-turns.ts) and returns Conductor's
   * view of the session. Conductor is asked only while a request is open or this process holds a turn of the session;
   * unreachable, it settles nothing while this process holds a turn (it may still run), and with none, every open request.
   */
  async function reconcile(storeId: string, profileId: string, subjectId: string, adapter: Captured['adapter']): Promise<AgentSessionView | null> {
    const sessionId = agentSessionId(profileId, subjectId)
    const key = submittingKey(storeId, sessionId)
    const doc = await adapter.store.get(subjectId).catch(() => null)
    const open = doc?.messages.some((message) => message.role === 'user' && (message.status === 'pending' || message.status === 'queued')) ?? false
    const held = provider.outstanding(storeId, sessionId)
    if (!open && !held.length) return null
    let view: AgentSessionView | null = null
    let reachable = true
    try { view = (await deps.conductor().sessions(storeId)).find((entry) => entry.sessionId === sessionId) ?? null } catch { reachable = false }
    if (!doc || !open || submitting.has(key)) return view
    if (!reachable) {
      if (!held.length) await adapter.store.failPendingMessages(subjectId, LOST_TURN_REASON)
      return null
    }
    const turnOf = (messageId: string) => held.find((grant: Grant) => grant.messageId === messageId)?.turnId ?? null
    for (const lost of lostRequests({ messages: doc.messages, view, turnOf, now: Date.now() })) {
      const message = doc.messages.find((item) => item.id === lost.messageId)!
      const scope = { storeId, tabSession: currentSessionId(), profileId, subjectId, sessionId, turnId: lost.turnId ?? crypto.randomUUID(), messageId: lost.messageId }
      await provider.settleLost(scope, lost.kind === 'outcome' ? { outcome: lost.outcome } : { reason: LOST_TURN_REASON, startedAt: message.createdAt })
        .catch((error: unknown) => console.warn(`[agents] settling ${sessionId}'s lost request:`, error))
    }
    return view
  }

  const submit = async (input: Parameters<typeof enqueue>[0]): Promise<AgentSessionState> => {
    const { turnId: _turnId, messageId: _messageId, ...session } = await enqueue(input)
    return session
  }

  /** A request's outcome as saved in the subject's conversation (survives a restart). */
  async function report(input: { profileId: string; subjectId: string; messageId: string }): Promise<DelegateResult> {
    const storeId = workspace()
    const { adapter } = await provider.resolve(input.profileId)
    const sessionId = agentSessionId(input.profileId, input.subjectId)
    const doc = await adapter.store.get(input.subjectId)
    const index = doc ? doc.messages.findIndex((message) => message.id === input.messageId) : -1
    const message = doc?.messages[index]
    if (!doc || !message) return { status: 'failed', turnId: '', messageId: input.messageId, reply: 'That request is no longer in the conversation.' }
    const turnId = message.runId ?? ''
    const alive = provider.outstanding(storeId, sessionId).some((grant: Grant) => grant.messageId === message.id) || submitting.has(submittingKey(storeId, sessionId))
    if (message.status === 'failed') return { status: 'failed', turnId, messageId: message.id, reply: message.error ?? 'The request did not run.' }
    if (message.status === 'queued' || message.status === 'pending') {
      if (!alive) return { status: 'failed', turnId, messageId: message.id, reply: 'The request was left behind when AIStudio restarted.' }
      return { status: message.status === 'queued' ? 'queued' : 'working', turnId, messageId: message.id, reply: null }
    }
    const answer = doc.messages.slice(index + 1).find((item) => item.role === 'assistant' && (!message.runId || item.runId === message.runId || item.id === message.runId))
    return { status: 'done', turnId, messageId: message.id, reply: answer?.content ?? '' }
  }

  /**
   * Send a request into another agent's session (from another agent) and wait up to `waitMs` for it to be saved:
   * 'working' / 'queued' when it is still going (read it later with `report`). Aborting `signal` takes the request
   * out of the queue or stops its turn.
   */
  async function delegate(input: { profileId: string; subjectId: string; message: string; from: string; signal?: AbortSignal; waitMs: number }): Promise<DelegateResult> {
    const storeId = workspace()
    const turnId = crypto.randomUUID()
    const settled = provider.expect(turnId)
    let sent: Awaited<ReturnType<typeof enqueue>>
    try {
      sent = await enqueue({ profileId: input.profileId, subjectId: input.subjectId, request: { message: input.message }, from: input.from, turnId })
    } catch (error) {
      provider.unexpect(turnId)
      throw error
    }
    const ref = { profileId: input.profileId, subjectId: input.subjectId, messageId: sent.messageId }
    const sessionId = agentSessionId(input.profileId, input.subjectId)
    let timer: ReturnType<typeof setTimeout> | undefined
    let onAbort: (() => void) | undefined
    const stopped = new Promise<void>((resolve) => {
      onAbort = () => { cancelQueued(sessionId, sent.messageId, false, storeId).catch(() => {}).then(() => resolve()) }
      if (input.signal?.aborted) onAbort(); else input.signal?.addEventListener('abort', onAbort, { once: true })
    })
    const timeout = new Promise<void>((resolve) => { timer = setTimeout(resolve, Math.max(0, input.waitMs)) })
    try {
      await Promise.race([settled, stopped, timeout])
      if (input.signal?.aborted) await Promise.race([settled, new Promise((resolve) => setTimeout(resolve, 2000))])
    } finally {
      clearTimeout(timer)
      if (onAbort) input.signal?.removeEventListener('abort', onAbort)
      provider.unexpect(turnId)
    }
    return { ...await report(ref), turnId }
  }

  async function cancel(sessionId: string): Promise<AgentSessionState> {
    const parsed = parseAgentSessionId(sessionId)
    if (!parsed) throw new Error(`Unknown agent session "${sessionId}".`)
    const storeId = workspace()
    const view = await deps.conductor().cancelSession(storeId, sessionId)
    // Stop means stop: the subject's own loop and work end with the turn
    const { adapter } = await provider.resolve(parsed.profileId)
    await Promise.resolve(adapter.stopped?.(parsed.subjectId)).catch((error: unknown) => console.warn(`[agents] stopping ${sessionId}'s work:`, error))
    return await state(parsed.profileId, parsed.subjectId, view)
  }

  // Turns write into their workspace: stop that workspace's turns, and wait until they have saved, before it
  // changes, locks or seals. Turns of any other open workspace are untouched.
  beforeWorkspaceChange(async (storeId) => {
    const views = await deps.conductor().sessions(storeId).catch(() => [])
    await Promise.all(views.filter(isBusy).map((view) => deps.conductor().cancelSession(storeId, view.sessionId).catch(() => null)))
    provider.revokeWorkspace(storeId)
  })

  return {
    sessionId: agentSessionId,
    provider,
    /** New and retried requests validate before one atomic subject mutation. */
    send: (input: { profileId: string; subjectId: string; message: string; attachments?: AgentAttachment[] }) => submit({ profileId: input.profileId, subjectId: input.subjectId, request: input }),
    retry: (profileId: string, subjectId: string, messageId: string) => submit({ profileId, subjectId, retry: messageId }),
    /**
     * The session's live state. Requests the conversation shows as waiting or running that Conductor no longer has a turn
     * for are settled first (lost-turns.ts): saved from Conductor's view when it still holds the outcome, else failed.
     */
    async get(profileId: string, subjectId: string): Promise<AgentSessionState> {
      const storeId = workspace()
      const { adapter } = await provider.resolve(profileId)
      const view = await reconcile(storeId, profileId, subjectId, adapter)
      const doc = await adapter.store.get(subjectId).catch(() => null)
      return await state(profileId, subjectId, view, doc?.name)
    },
    /** Stop the running turn and every waiting request. */
    cancel,
    /** Stop the session, wait until its turn has saved: its subject is being deleted. */
    async forget(profileId: string, subjectId: string) {
      const storeId = deps.workspace()
      if (!storeId) return
      const sessionId = agentSessionId(profileId, subjectId)
      if (!provider.outstanding(storeId, sessionId).length) return
      await deps.conductor().cancelSession(storeId, sessionId).catch(() => null)
      for (const grant of provider.outstanding(storeId, sessionId)) provider.revoke(grant.token)
    },
    /** A message for the session's running (or waiting) turn: the model reads it before its next request. */
    async steer(sessionId: string, turnId: string, text: string) {
      const storeId = workspace()
      if (!provider.outstanding(storeId, sessionId).some((entry: Grant) => entry.turnId === turnId)) throw new Error('This request is no longer running.')
      await deps.conductor().steer(storeId, turnId, text)
    },
    /**
     * Take one waiting request out of the queue (it shows as not run). `steered`: it was sent to the running turn
     * instead ("Steer instead"), which already read it, so it leaves the conversation rather than showing as not run.
     */
    cancelQueued,
    delegate,
    report,
    /** Delete a request that did not run. */
    async deleteMessage(profileId: string, subjectId: string, messageId: string) {
      const { adapter } = await provider.resolve(profileId)
      await adapter.store.deleteMessage(subjectId, messageId)
    },
    /** A new chat: clear the subject's messages and summary (its other state stays). Refused while the agent works or has requests waiting. */
    async reset(profileId: string, subjectId: string) {
      const storeId = workspace()
      const { adapter } = await provider.resolve(profileId)
      const sessionId = agentSessionId(profileId, subjectId)
      if (provider.outstanding(storeId, sessionId).length || submitting.has(submittingKey(storeId, sessionId))) throw new Error('Wait for the agent to finish, or stop it, before starting a new chat.')
      if (!await adapter.store.get(subjectId)) throw new Error('This conversation no longer exists.')
      await adapter.store.clearConversation(subjectId, null)
    },
    async contextInfo(profileId: string, subjectId: string): Promise<AgentContextInfo> {
      const captured = await provider.resolve(profileId)
      const { profile, services, adapter, policies } = captured
      const doc = await adapter.store.get(subjectId)
      if (!doc) throw new Error('This conversation no longer exists.')
      let contextWindow = policies.agents.contextWindowFallback
      try { contextWindow = (await provider.modelFor(profile, services, subjectId)).contextWindow } catch { /* model not configured yet */ }
      const pending = unsummarized(doc.messages, doc.memory)
      const instructions = await provider.instructionsFor(captured, { ...doc, messages: [], memory: { summary: '', through: null, compactedAt: null } }, contextWindow)
      return {
        contextWindow,
        instructionTokens: estimateTokens(instructions, policies.agents),
        summaryTokens: estimateTokens(doc.memory.summary, policies.agents),
        conversationTokens: pending.reduce((total, item) => total + estimateTokens(messageLine(item), policies.agents), 0),
        conversationBudget: conversationBudget(contextWindow, policies.agents),
        compactable: Math.max(0, pending.length - policies.agents.recentMessages),
      }
    },
    /** Fold older messages into the summary now; Conductor runs the summary under a compaction-only capability. */
    async compact(profileId: string, subjectId: string): Promise<AgentContextInfo> {
      const storeId = workspace()
      const { info, services } = await provider.resolve(profileId)
      const sessionId = agentSessionId(info.id, subjectId)
      if (provider.outstanding(storeId, sessionId).length) throw new Error('Wait for the agent to finish before compacting.')
      await services.proxy.ensureConfigured()
      const grant = provider.mint({ storeId, tabSession: currentSessionId(), profileId: info.id, subjectId, sessionId, turnId: crypto.randomUUID(), messageId: null })
      let compacted = false
      try {
        compacted = await deps.conductor().compact({ workspaceId: storeId, sessionId, source: agentSource(info), provider: { token: grant.token, ...(deps.providerUrl?.() ? { url: deps.providerUrl!() } : {}) } })
      } finally { provider.revoke(grant.token) }
      if (!compacted) throw new Error('Nothing to compact yet: the newest messages are always kept as they are.')
      return await this.contextInfo(profileId, subjectId)
    },
    /** Sessions with a running turn or waiting requests in the requesting workspace, for the AI queue. */
    async list(): Promise<AgentSessionState[]> {
      const storeId = deps.workspace()
      if (!storeId) return []
      const catalog = await (await deps.services()).catalog()
      const views = (await deps.conductor().sessions(storeId).catch(() => [])).filter(isBusy)
      return await Promise.all(views.filter((view) => getProfile(view.profileId, catalog)).map(async (view) => {
        const { adapter } = await provider.resolve(view.profileId)
        const doc = await adapter.store.get(view.subjectId).catch(() => null)
        return await state(view.profileId, view.subjectId, view, doc?.name)
      }))
    },
    /** Whether the subject's session is working or has requests waiting (requests Conductor has not reported finished). */
    busy(profileId: string, subjectId: string): boolean {
      const storeId = deps.workspace()
      return Boolean(storeId && provider.outstanding(storeId, agentSessionId(profileId, subjectId)).length)
    },
  }
}

export type AgentSessions = ReturnType<typeof createAgentSessions>

const tabWorkspace = () => getSession(currentSessionId() ?? '')?.storeId ?? null

/** Tools run with the grant's workspace as the open store: under a tab session attached to it. */
const bindWorkspace = async <T,>(grant: Grant, fn: () => Promise<T>): Promise<T> => {
  let tab = sessionsOn(grant.storeId)[0]?.id ?? (grant.tabSession && getSession(grant.tabSession)?.storeId === grant.storeId ? grant.tabSession : null)
  if (!tab && mirrorableWorkspaces().some((workspace) => workspace.storeId === grant.storeId)) {
    tab = grant.tabSession ?? `agent:${grant.storeId}`
    attachSession(tab, grant.storeId)
  }
  if (!tab) throw new ToolProviderRequestError(409, 'The workspace is not open.')
  touchSession(tab)
  const keepalive = setInterval(() => {
    if (getSession(tab)?.storeId === grant.storeId) touchSession(tab)
  }, 15_000)
  keepalive.unref?.()
  try {
    return await runWithSession(tab, fn)
  } finally {
    clearInterval(keepalive)
  }
}

const turnClient = createAgentTurnClient()
export const agentToolProvider = createToolProvider({ services: appServices, conductor: () => turnClient, bind: bindWorkspace })
export const agentSessions = createAgentSessions({ services: appServices, conductor: () => turnClient, workspace: tabWorkspace, provider: agentToolProvider })
