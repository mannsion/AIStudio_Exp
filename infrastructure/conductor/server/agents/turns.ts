import {
  filterAgentImages, parseAgentStateRefresh, parseAgentTurnPlan, type AgentActivity, type AgentAsk, type AgentCompactRequest, type AgentModelAsk, type AgentQueuedView, type AgentSessionView, type AgentTraceEntry, type AgentTurnOutcome,
  type AgentTurnPlan, type AgentTurnSubmit, type AgentTurnView, type JsonValue, type ToolCallResult, type ToolProviderAccess,
} from '../../contracts/agents.ts'
import type { AgentPlugin, AgentToolContext } from '../../contracts/plugins.ts'
import type { LiveContexts } from '../events/contexts.ts'
import type { EventPublisher } from '../events/publisher.ts'
import type { JobStore } from '../jobs/store.ts'
import type { AgentRunRequest, AgentRunResult, ProviderConfig, ProxyConfig } from '../types.ts'
import { completeAnswer, completeText, loopModel, messageTokens, runLoop, withSource, type LoopMessage, type LoopModel, type LoopTool } from './loop.ts'
import { draftScanner, type DraftScanner } from './drafts.ts'
import { createToolProviderClient, pause, retryDelay, ToolProviderError, type ToolProviderClient } from './provider-rpc.ts'
import { renderTemplate } from './template.ts'

/**
 * AIStudio agent turns, run inside Conductor. One session per agent profile and subject runs one turn at a
 * time; later turns wait in its queue, first come first served, and run even after every screen closed.
 * A turn asks the app's tool provider for its plan (rendered agent words, the conversation, tools), compacts
 * the conversation when it outgrew its budget, assembles the instructions, runs the loop (workspace tools by
 * RPC under the turn's capability token, AI-only tools from agent plugins) and reports the outcome back to
 * the app, which saves it in the workspace. Tool calls, image runs (jobs with this turn as parent) and
 * research runs are children of the turn: cancelling it cancels them. State is memory only; every change is
 * published as `agent.turn` on `workspace:<id>` (coalesced while it streams; the view carries the reply so far).
 * The view also carries the turn's detailed log (each model request, tool call and steering message) for the
 * turn dialog; the user can steer a running turn, and the model reads it before its next request.
 */

const IDLE_STOP = 'The turn made no progress for too long and was stopped.'
const PUBLISH_MS = 250
/**
 * A live view sends the newest log entries whole and older ones light (their long texts cut to a short tail, thinking
 * included), and only the newest activity, so an update stays small however long a turn runs; the outcome the app saves
 * keeps every entry whole.
 */
const LIVE_WHOLE = 48
const LIVE_LIGHT_CHARS = 600
/** Each text inside an older tool call's JSON input or output, in the live view. */
const LIVE_LIGHT_TEXT = 160
const LIVE_ACTIVITY = 160
/**
 * How long a finished turn's outcome keeps being offered to the app (a restart or a long recompile), tries growing to
 * `FINISH_WAIT_MAX_MS` apart. Until it is saved the session's view shows it; after, it shows it with the error.
 */
const FINISH_RETRY_MS = 5 * 60 * 1000
const FINISH_WAIT_MAX_MS = 15_000
/** The live notice while AIStudio does not answer a turn's calls. */
const WAIT_NOTICE = 'AIStudio is not answering; trying again'
/** Steering a turn accepts before its plan (and so its limits) arrived. */
const STEER_CHARS = 4000

type Turn = {
  submit: AgentTurnSubmit
  rpc: ToolProviderClient
  view: AgentTurnView
  queuedAt: number
  controller: AbortController
  started: boolean
  /** Whether the turn went on from the previous one's messages (`Continuity`) rather than the app's conversation. */
  continued?: boolean
  remote: AgentActivity[]
  local: AgentActivity[]
  contextRevision: string | null
  limits: AgentTurnPlan['limits'] | null
  /** Steering not read by the model yet, oldest first (ids of their log entries). */
  steering: { id: string; text: string }[]
  /** Reasoning characters the turn received in all, including what the buffer dropped. */
  reasoned: number
  /** The turn's model and whether it takes pictures, once the plan arrived (a tool's one-off questions use it). */
  model: { loop: LoopModel; images: boolean } | null
  /** Tasks the agent handed its subagents, oldest first. */
  tasks: Task[]
  /** The agent's own tool call in progress (a one-off question asked meanwhile is logged under it). */
  tool: string | null
  /** Resets the turn's idle timer (anything the model produces counts as progress, a one-off question's thinking too). */
  idle: () => void
  done: Promise<void>
}

/** A task a subagent works on beside the agent (AgentTurnPlan.subagents): its own model loop, stopped with the turn. */
type Task = {
  id: string
  agent: string
  text: string
  status: 'running' | 'done' | 'failed' | 'cancelled'
  report: string | null
  error: string | null
  controller: AbortController
  done: Promise<void>
  /** The agent was told it answered while this task ran. */
  reminded: boolean
  /** The agent has the task's outcome (read with the report tool, waited for, or handed over before a step). */
  delivered: boolean
  /** The user's steering sent while it ran: the task reads it before its next request, as the agent does. */
  steering: string[]
}

/** Tasks one subagent may work on at once. */
const TASKS_AT_ONCE = 2

type Session = {
  key: string
  workspaceId: string
  sessionId: string
  profileId: string
  subjectId: string
  active: Turn | null
  last: Turn | null
  queue: Turn[]
  timer: ReturnType<typeof setTimeout> | null
  /** The last finished turn's messages, for the next turn to go on from (memory only; gone with the process). */
  continuity?: Continuity
}

/**
 * A session carried from one turn to the next: the messages the model last read (the window's trims applied), under which
 * instructions, tools and model they were read, and their size. The next turn goes on from them when all three are the same
 * and they fit the conversation budget; otherwise it starts from the app's conversation (summary and recent lines).
 */
type Continuity = { system: string; tools: string; model: string; messages: LoopMessage[]; tokens: number }

export type TurnHostOptions = {
  selfUrl: () => string
  token: string
  config: () => ProxyConfig | null
  /** The request field a provider reads as a thinking cap (its provider plugin's `thinkingCapField`), or null. */
  thinkingCapField?: (provider: ProviderConfig) => string | null
  /** What the provider's server is doing with its requests right now (its plugin's `live`), or null when it cannot say. */
  liveStatus?: (provider: ProviderConfig, model: string, signal: AbortSignal) => Promise<string | null>
  /** Agent plugins (AI-only toolsets). */
  agentPlugins: () => AgentPlugin[]
  /** Conductor's own agent host, for AI-only tools that delegate (research). */
  runAgent?: (name: string, request: AgentRunRequest, signal: AbortSignal) => Promise<AgentRunResult>
  jobs?: Pick<JobStore, 'view' | 'cancel'>
  publisher?: () => EventPublisher
  contexts?: () => LiveContexts | null
  /** The app's tool provider address as Conductor reaches it (through the gateway); null in tests. */
  appUrl?: () => string | null
  /** Ends a queued or running model request by its key (the queue's `cancelKey`), so a stopped call does not wait for a disconnect. */
  cancelRequest?: (key: string) => void
  fetch?: typeof fetch
  rpcTimeoutMs?: number
  /** How long a call to the app keeps trying while it does not answer (default `PROVIDER_RETRY_MS`). */
  rpcRetryMs?: number
  /** How long a finished turn's outcome keeps being offered to the app (default `FINISH_RETRY_MS`). */
  finishRetryMs?: number
  now?: () => number
}

export class TurnRequestError extends Error {
  constructor(readonly status: number, message: string) {
    super(message)
    this.name = 'TurnRequestError'
  }
}

const tokensOf = (text: string, charactersPerToken: number) => Math.ceil(text.length / Math.max(1, charactersPerToken))

export function createTurnHost(options: TurnHostOptions) {
  const now = options.now ?? (() => Date.now())
  const sessions = new Map<string, Session>()
  const turns = new Map<string, { session: Session; turn: Turn }>()
  let watched: LiveContexts | null = null
  let unwatch = () => {}
  /** Ends the waits of outcomes still being offered to the app when the host stops. */
  const closing = new AbortController()

  const keyOf = (workspaceId: string, sessionId: string) => `${workspaceId}\n${sessionId}`

  function watchContexts() {
    const contexts = options.contexts?.() ?? null
    if (contexts === watched) return
    unwatch()
    watched = contexts
    unwatch = contexts ? contexts.onChange((key) => {
      if (key !== 'global' && !contexts.workspace(key.workspaceId)) host.cancelWorkspace(key.workspaceId, 'The workspace locked or sealed.')
    }) : () => {}
  }

  function rpcFor(access: ToolProviderAccess, onWait?: (waiting: boolean) => void): ToolProviderClient {
    const url = options.appUrl?.() ?? access.url
    if (!url) throw new TurnRequestError(503, 'Conductor does not know where to reach AIStudio\'s tool provider.')
    return createToolProviderClient({ url, token: access.token, timeoutMs: options.rpcTimeoutMs ?? 30_000, fetch: options.fetch, retryMs: options.rpcRetryMs, now, onWait })
  }

  /**
   * While any call of the turn waits for AIStudio to answer again, its activity shows a running notice saying so; it is
   * done when the calls get through, failed when the turn ended without them getting through.
   */
  function waitNotice(session: Session, turn: Turn): (waiting: boolean) => void {
    let waiters = 0
    let item: AgentActivity | null = null
    return (waiting) => {
      waiters += waiting ? 1 : -1
      if (waiting && waiters === 1) {
        item = { id: crypto.randomUUID(), kind: 'notice', label: WAIT_NOTICE, status: 'running', detail: null, imageId: null, at: now() }
        turn.local.push(item)
      } else if (!waiting && waiters === 0 && item) {
        item.status = 'done'
        item = null
      } else return
      publish(session)
    }
  }

  function activity(turn: Turn): AgentActivity[] {
    const merged = [...turn.remote, ...turn.local].sort((a, b) => a.at - b.at)
    return turn.limits ? merged.slice(-turn.limits.activityEntries) : merged
  }

  function clip(turn: Turn, text: string) {
    const max = turn.limits?.traceChars ?? STEER_CHARS
    return text.length > max ? `${text.slice(0, Math.max(0, max - 1))}…` : text
  }

  /** Whether a log entry still changes (a tool call, task or question in progress): those stay until they end. */
  const unfinished = (entry: AgentTraceEntry) => (entry.kind === 'tool' || entry.kind === 'ask') ? entry.finishedAt === null : entry.kind === 'task' && entry.status === 'running'

  /** Adds a log entry, dropping the oldest finished ones past the plan's limit (an entry in progress is never dropped before it ends). */
  /**
   * While a model step has nothing back yet, its log entry carries what the provider's server says it is doing (read every two
   * seconds when the provider plugin exposes `live`), so a wait is never blank. Stops at the first token, when the step ends, when
   * the turn stops, or after ten minutes.
   */
  function watchLive(session: Session, model: LoopModel, entry: Extract<AgentTraceEntry, { kind: 'model' }>, signal: AbortSignal): () => void {
    const live = options.liveStatus
    if (!live) return () => {}
    let stopped = false
    const until = now() + 10 * 60 * 1000
    const tick = async () => {
      if (stopped || signal.aborted || entry.answeringAt || now() > until) return
      const text = await live(model.provider, model.entry.id, signal).catch(() => null)
      if (stopped || signal.aborted || entry.answeringAt) return
      if (text) { entry.live = { at: now(), text }; publish(session) }
      setTimeout(() => { void tick() }, 2000)
    }
    setTimeout(() => { void tick() }, 1500)
    return () => { stopped = true }
  }

  function trace(turn: Turn, entry: AgentTraceEntry) {
    const list = turn.view.trace
    list.push(entry)
    const max = turn.limits?.traceEntries
    if (max === undefined || list.length <= max) return
    let excess = list.length - max
    for (let index = 0; index < list.length && excess > 0;) {
      if (unfinished(list[index])) { index++; continue }
      list.splice(index, 1)
      excess--
    }
  }

  /** An older log entry as a live view sends it: its long texts cut to their end (the outcome keeps them whole). */
  function light(entry: AgentTraceEntry): AgentTraceEntry {
    const cut = (text: string) => text.length > LIVE_LIGHT_CHARS ? `… ${text.slice(-LIVE_LIGHT_CHARS)}` : text
    const head = (text: string) => text.length > LIVE_LIGHT_CHARS ? `${text.slice(0, LIVE_LIGHT_CHARS)}…` : text
    // a tool's JSON stays JSON with each long text cut (a label after a long prompt survives); cut off, it would read as nothing
    const json = (text: string) => {
      if (text.length <= LIVE_LIGHT_CHARS) return text
      try {
        const lighter = JSON.stringify(JSON.parse(text), (_key, value) => typeof value === 'string' && value.length > LIVE_LIGHT_TEXT ? `${value.slice(0, LIVE_LIGHT_TEXT)}…` : value)
        if (lighter.length <= LIVE_LIGHT_CHARS * 4) return lighter
      } catch {
        // not JSON: its start
      }
      return head(text)
    }
    switch (entry.kind) {
      case 'model': return { ...entry, text: cut(entry.text), ...(entry.reasoning !== undefined ? { reasoning: cut(entry.reasoning) } : {}) }
      case 'tool': return { ...entry, input: json(entry.input), output: entry.output === null ? null : json(entry.output) }
      case 'ask': return { ...entry, text: head(entry.text), reasoning: cut(entry.reasoning) }
      case 'task': return { ...entry, report: entry.report === null ? null : cut(entry.report) }
      default: return entry
    }
  }

  function view(session: Session): AgentSessionView {
    const shown = session.active ?? session.last
    const live = shown?.view
    const cut = live ? Math.max(0, live.trace.length - LIVE_WHOLE) : 0
    return {
      sessionId: session.sessionId, workspaceId: session.workspaceId, profileId: session.profileId, subjectId: session.subjectId,
      turn: shown && live ? structuredClone({
        ...live, activity: activity(shown).slice(-LIVE_ACTIVITY),
        trace: live.trace.map((entry, index) => index >= cut || unfinished(entry) ? entry : light(entry)),
      }) : null,
      queued: session.queue.map((turn): AgentQueuedView => ({ turnId: turn.submit.turnId, messageId: turn.submit.messageId, text: turn.submit.text, createdAt: turn.queuedAt })),
    }
  }

  function flush(session: Session) {
    if (session.timer) { clearTimeout(session.timer); session.timer = null }
    const publisher = options.publisher?.()
    if (!publisher) return
    const current = view(session)
    publisher.publish(`workspace:${session.workspaceId}`, 'agent.turn', { sessionId: session.sessionId, turn: current.turn, queued: current.queued })
  }

  function publish(session: Session, immediate = false) {
    if (immediate) return flush(session)
    session.timer ??= setTimeout(() => flush(session), PUBLISH_MS)
  }

  function sessionFor(submit: Pick<AgentTurnSubmit, 'workspaceId' | 'sessionId' | 'profileId' | 'subjectId'>): Session {
    const key = keyOf(submit.workspaceId, submit.sessionId)
    let session = sessions.get(key)
    if (!session) {
      session = { key, workspaceId: submit.workspaceId, sessionId: submit.sessionId, profileId: submit.profileId, subjectId: submit.subjectId, active: null, last: null, queue: [], timer: null }
      sessions.set(key, session)
    }
    return session
  }

  function describe(error: unknown, limit: number): string {
    const message = error instanceof Error ? `${error.message}${error.cause instanceof Error ? ` ${error.cause.message}` : ''}` : String(error)
    return message.slice(0, Math.max(1, limit))
  }

  /**
   * Offers a finished turn's outcome to the app until it is saved or `finishRetryMs` passed (the client rides out 502/503,
   * timeouts and no answer; other server errors are tried again here); a refusal (4xx) ends it at once. A turn whose
   * outcome was not saved keeps it on the session's view with an error saying so.
   */
  async function report(turn: Turn, outcome: AgentTurnOutcome) {
    const until = now() + (options.finishRetryMs ?? FINISH_RETRY_MS)
    for (let attempt = 1; ; attempt++) {
      try {
        await turn.rpc.call({ op: 'finish', turnId: turn.submit.turnId, outcome }, closing.signal, { retryMs: Math.max(0, until - now()) })
        return
      } catch (error) {
        const refused = error instanceof ToolProviderError && error.status >= 400 && error.status < 500 && error.status !== 408 && error.status !== 429
        const delay = Math.min(FINISH_WAIT_MAX_MS, retryDelay(attempt))
        if (refused || closing.signal.aborted || now() + delay > until || !await pause(delay, closing.signal).then(() => true, () => false)) {
          turn.view.phase = 'error'
          turn.view.error = `The turn's result could not be saved in AIStudio: ${describe(error, 300)}`
          for (const item of turn.local) if (item.label === WAIT_NOTICE && item.status === 'running') item.status = 'failed'
          return
        }
      }
    }
  }

  /** The conductor-side tools a plan asks for, from registered agent plugins and the pushed toolset availability. */
  function conductorTools(plan: AgentTurnPlan, context: AgentToolContext): LoopTool[] {
    const available = options.config()?.toolsets ?? {}
    const tools: LoopTool[] = []
    for (const wanted of plan.conductorToolsets) {
      const allowed = available[wanted.id]?.tools
      const toolset = options.agentPlugins().flatMap((plugin) => plugin.capabilities.toolsets).find((entry) => entry.id === wanted.id)
      if (!toolset) throw new Error(`Conductor has no agent plugin for the "${wanted.id}" toolset.`)
      for (const tool of toolset.tools) {
        if (!Object.hasOwn(wanted.descriptions, tool.name) || allowed?.[tool.name] === false) continue
        tools.push({
          name: tool.name, description: wanted.descriptions[tool.name], parameters: tool.parameters,
          run: async (_id, input) => ({ text: JSON.stringify(await tool.run({ ...context, description: (name) => wanted.descriptions[name] ?? '' }, input as JsonValue)) }),
        })
      }
    }
    return tools
  }

  /** The app's tools for the agent (`agent` unset) or for one of its subagents, called under `signal`. */
  function remoteTools(turn: Turn, plan: AgentTurnPlan, agent: string | null = null, signal: AbortSignal = turn.controller.signal): LoopTool[] {
    return plan.remoteTools.filter((tool) => (tool.agent ?? null) === agent).map((tool) => ({
      name: tool.name, description: tool.description, parameters: tool.parameters,
      run: async (toolCallId, input) => {
        const result = await turn.rpc.call<ToolCallResult>({ op: 'tool', turnId: turn.submit.turnId, toolCallId, name: tool.name, arguments: (input ?? {}) as JsonValue }, signal)
        if (Array.isArray(result.activity)) turn.remote = result.activity
        const text = JSON.stringify(result.output ?? null)
        // Conductor only forwards pictures to the model when the plan says the model takes images.
        const images = plan.model.images ? filterAgentImages(result.images) : []
        return { text, images }
      },
    }))
  }

  /**
   * The agent's tools for its subagents: one starts a task (its own loop on the turn's model, with the subagent's
   * instructions and tools, running beside the agent unless it asks to wait), one reads a task's report. Every step of a
   * task goes in the turn's log under the subagent's name.
   */
  function subagentTools(session: Session, turn: Turn, plan: AgentTurnPlan, model: LoopModel, idle: () => void): LoopTool[] {
    const cpt = plan.limits.charactersPerToken
    const outcome = (task: Task) => {
      if (task.status !== 'running') task.delivered = true
      return JSON.stringify({ task: task.id, status: task.status, ...(task.report ? { report: task.report } : {}), ...(task.error ? { error: task.error } : {}) })
    }
    const settle = (task: Task) => {
      const entry = turn.view.trace.find((item) => item.kind === 'task' && item.id === task.id)
      if (entry?.kind === 'task') Object.assign(entry, { status: task.status, report: task.report ?? (task.error ? clip(turn, task.error) : null), finishedAt: now() })
      publish(session)
    }
    function run(sub: NonNullable<AgentTurnPlan['subagents']>[number], task: Task): Promise<void> {
      const tools = remoteTools(turn, plan, sub.id, task.controller.signal)
      let current: Extract<AgentTraceEntry, { kind: 'model' }> | null = null
      const tag = { agent: sub.id, task: task.id }
      // a task that stops without a report is asked for one, once
      let answered = ''
      let asked = false
      let owed = false
      /** The tool calls the step in progress is writing, by their place in its answer. */
      let drafting = new Map<number, DraftScanner>()
      let stopLive = () => {}
      return runLoop(withSource(model, { kind: 'subagent', label: `${sub.label} (subagent of ${turnSource(turn).label})` }), {
        // a subagent thinks briefly whatever the turn's model is set to: it has one task and a report to hand in
        system: sub.instructions, prompt: task.text, tools, signal: task.controller.signal, reasoning: 'low',
        contextWindow: plan.model.contextWindow, answerTokens: plan.model.maxOutput ?? Math.ceil(plan.limits.responseChars / cpt),
        startTokens: tokensOf(sub.instructions, cpt) + tokensOf(task.text, cpt) + tokensOf(JSON.stringify(tools.map(({ name, description, parameters }) => ({ name, description, parameters }))), cpt),
        estimate: { charactersPerToken: cpt, imageTokens: plan.limits.imageTokens },
        onText: () => {
          idle()
          if (current && !current.answeringAt) { current.answeringAt = now(); publish(session) }
        },
        onReasoning: (delta) => {
          idle()
          if (current) {
            current.answeringAt ??= now()
            current.reasoning = `${current.reasoning ?? ''}${delta}`.slice(-plan.limits.traceChars * 4)
          }
          publish(session)
        },
        onStep: () => {
          idle()
          drafting = new Map()
          current = { kind: 'model', id: crypto.randomUUID(), at: now(), reasoningAt: 0, text: '', reasoning: '', ...tag }
          trace(turn, current)
          stopLive()
          stopLive = watchLive(session, model, current, task.controller.signal)
          publish(session)
        },
        onToolDraft: (draft) => {
          idle()
          if (!current) return
          current.answeringAt ??= now()
          const scanner = drafting.get(draft.index) ?? draftScanner(draft.name)
          drafting.set(draft.index, scanner)
          scanner.rename(draft.name)
          scanner.push(draft.delta)
          if (draft.done) scanner.finish()
          current.drafts = [...drafting.values()].map((one) => one.view())
          publish(session)
        },
        onAnswer: (text) => {
          answered = text
          stopLive()
          if (current) { current.text = clip(turn, text); delete current.drafts }
          publish(session)
        },
        steered: () => {
          if (task.steering.length) return true
          if (answered.trim() || asked || !sub.unreported) return false
          asked = owed = true
          return true
        },
        steering: () => {
          const read = task.steering.splice(0).map((text) => plan.templates.steer ? renderTemplate(plan.templates.steer, { text }) : text)
          if (!owed) return read
          owed = false
          return [...read, sub.unreported!]
        },
        onToolStart: (call) => {
          idle()
          let input: string
          try { input = JSON.stringify(call.arguments ?? {}, null, 2) } catch { input = String(call.arguments) }
          trace(turn, { kind: 'tool', id: call.id, at: now(), name: call.name, input: clip(turn, input), output: null, error: false, images: 0, finishedAt: null, ...tag })
          publish(session)
        },
        onToolEnd: (id, result) => {
          idle()
          const entry = turn.view.trace.findLast((item) => item.kind === 'tool' && item.id === id && item.task === task.id)
          if (entry?.kind === 'tool') Object.assign(entry, { output: clip(turn, result.text), error: Boolean(result.isError), images: result.images?.length ?? 0, finishedAt: now() })
          publish(session)
        },
      }).then((reply) => {
        task.status = 'done'
        task.report = clip(turn, reply.text || 'It finished without a report.')
      }, (error) => {
        task.status = task.controller.signal.aborted ? 'cancelled' : 'failed'
        task.error = task.controller.signal.aborted
          ? (task.controller.signal.reason instanceof Error ? task.controller.signal.reason.message : 'Stopped.')
          : describe(error, plan.limits.errorChars)
      }).finally(() => settle(task))
    }
    return (plan.subagents ?? []).flatMap((sub): LoopTool[] => [
      {
        name: sub.start.name, description: sub.start.description,
        parameters: { type: 'object', properties: { task: { type: 'string', description: 'What to do, self-contained: the goal, what you know, and what to bring back.' }, wait: { type: 'boolean', description: 'Wait for its report instead of working on meanwhile.' } }, required: ['task'] },
        run: async (_id, input) => {
          const { task: text, wait } = (input ?? {}) as { task?: unknown; wait?: unknown }
          if (typeof text !== 'string' || !text.trim()) return { text: 'Say what the task is.', isError: true }
          if (turn.tasks.filter((item) => item.agent === sub.id && item.status === 'running').length >= TASKS_AT_ONCE) return { text: `${sub.label} is already working on ${TASKS_AT_ONCE} tasks; read a report first.`, isError: true }
          const controller = new AbortController()
          const stop = () => controller.abort(turn.controller.signal.reason ?? new Error('Stopped.'))
          turn.controller.signal.addEventListener('abort', stop, { once: true })
          const task: Task = { id: crypto.randomUUID(), agent: sub.id, text: clip(turn, text.trim()), status: 'running', report: null, error: null, controller, done: Promise.resolve(), reminded: false, delivered: false, steering: [] }
          turn.tasks.push(task)
          trace(turn, { kind: 'task', id: task.id, at: now(), text: task.text, status: 'running', report: null, finishedAt: null, agent: sub.id, task: task.id })
          publish(session, true)
          task.done = run(sub, task).finally(() => turn.controller.signal.removeEventListener('abort', stop))
          if (wait === true) { await task.done; return { text: outcome(task) } }
          return { text: JSON.stringify({ task: task.id, status: 'running', note: `${sub.label} works on it beside you; read what it found with ${sub.report.name}.` }) }
        },
      },
      {
        name: sub.report.name, description: sub.report.description,
        parameters: { type: 'object', properties: { task: { type: 'string', description: 'The task id; its latest task when left out.' }, wait: { type: 'boolean', description: 'Wait until it is done.' } } },
        run: async (_id, input) => {
          const { task: id, wait } = (input ?? {}) as { task?: unknown; wait?: unknown }
          const mine = turn.tasks.filter((item) => item.agent === sub.id)
          const task = typeof id === 'string' && id ? mine.find((item) => item.id === id) : mine.at(-1)
          if (!task) return { text: `${sub.label} has no such task in this turn.`, isError: true }
          if (wait === true) await task.done
          return { text: outcome(task) }
        },
      },
    ])
  }

  /** Tasks still running when the turn ends stop with it; their outcome is in the log before the turn reports. */
  async function stopTasks(turn: Turn) {
    for (const task of turn.tasks) if (task.status === 'running') task.controller.abort(new Error('The turn ended before the task finished.'))
    await Promise.allSettled(turn.tasks.map((task) => task.done))
  }

  /** The turn's agent as the AI queue names it: the app's own words, else its profile id (never the subject's name). */
  const turnSource = (turn: Turn) => turn.submit.source ?? { kind: 'agent', label: `Agent · ${turn.submit.profileId}` }

  async function compact(model: LoopModel, plan: AgentTurnPlan, turnId: string, rpc: ToolProviderClient, summary: string, messages: AgentTurnPlan['conversation']['messages'], signal: AbortSignal) {
    const fold = messages.slice(0, Math.max(0, messages.length - plan.limits.recentMessages))
    if (!fold.length) return null
    const next = await completeText(model, {
      signal,
      system: renderTemplate(plan.templates.compaction, { agent: plan.summaries.agent, keep: plan.summaries.keep }),
      user: renderTemplate(plan.templates.compactionRequest, { summary: summary.trim(), messages: fold.map((message) => message.line).join('\n\n') }),
    })
    if (!next.trim()) throw new Error('The model returned an empty summary; the conversation was left as it was.')
    const through = fold[fold.length - 1].id
    await rpc.call({ op: 'compacted', turnId, summary: next.trim(), through }, signal)
    return { summary: next.trim(), messages: messages.slice(fold.length) }
  }

  async function execute(session: Session, turn: Turn) {
    const { view: state, controller } = turn
    const signal = controller.signal
    let timer: ReturnType<typeof setTimeout> | null = null
    let errorLimit = 2000
    try {
      const contexts = options.contexts?.() ?? null
      if (contexts) {
        const captured = contexts.workspace(turn.submit.workspaceId)
        if (!captured) throw new Error('The workspace is not open.')
        turn.contextRevision = captured.revision
        const profiles = Array.isArray(captured.profiles) ? captured.profiles as unknown[] : null
        if (profiles?.length && !profiles.includes(turn.submit.profileId)) throw new Error('This agent is not available in the workspace.')
      }
      const plan = parseAgentTurnPlan(await turn.rpc.call({ op: 'prepare', turnId: turn.submit.turnId, mode: 'turn' }, signal))
      turn.started = true
      turn.limits = plan.limits
      errorLimit = plan.limits.errorChars
      state.startedAt = now()
      // Stopped only when nothing happens for turnIdleMs: a turn that keeps working (a long look-and-retry loop) runs until it ends or the user stops it.
      const idle = () => {
        if (timer) clearTimeout(timer)
        if (plan.limits.turnIdleMs > 0) timer = setTimeout(() => controller.abort(new Error(IDLE_STOP)), plan.limits.turnIdleMs)
      }
      idle()
      turn.idle = idle
      const model = loopModel(options, { sessionId: session.sessionId, workspaceId: session.workspaceId, turnId: turn.submit.turnId, plan: plan.model, source: turnSource(turn) })
      turn.model = { loop: model, images: plan.model.images }
      state.model = model.label
      const cpt = plan.limits.charactersPerToken
      let { summary, messages } = plan.conversation
      if (messages.reduce((total, message) => total + tokensOf(message.line, cpt), 0) > plan.limits.conversationBudget) {
        state.phase = 'compacting'
        publish(session, true)
        const compacted = await compact(withSource(model, { kind: 'compaction', label: `Compaction · ${turnSource(turn).label}` }), plan, turn.submit.turnId, turn.rpc, summary, messages, signal)
        if (compacted) ({ summary, messages } = compacted)
      }
      let budget = plan.limits.conversationBudget
      const recent: string[] = []
      for (const message of [...messages].reverse()) {
        const size = tokensOf(message.line, cpt)
        if (size > budget && recent.length) break
        recent.unshift(message.line)
        budget -= size
      }
      const conversation = renderTemplate(plan.templates.conversation, { summary: summary.trim(), recent: recent.join('\n\n') })
      // Unchanging words in the system prompt (a model server's cached prefix), the turn's state and conversation in its
      // user message; a session doc written before Request existed keeps the conversation in Instructions.
      const inSystem = !plan.templates.request || /\{\{[#^]?conversation\}\}/.test(plan.templates.instructions)
      const system = renderTemplate(plan.templates.instructions, { agent: plan.agent, tools: plan.tools, conversation: inSystem ? conversation : '' })
      const fresh = plan.templates.request
        ? renderTemplate(plan.templates.request, { state: plan.state, conversation: inSystem ? '' : conversation, request: plan.prompt })
        : plan.prompt
      // The context shown is the model server's count after each answer (plus the tool results since and the answer being
      // written); before the first answer, an estimate of the request.
      let used = 0
      let answering = 0
      const measure = () => { state.contextTokens = used + Math.ceil(answering / cpt) }
      const toolContext: AgentToolContext = {
        turnId: turn.submit.turnId, sessionId: session.sessionId, workspaceId: session.workspaceId, signal, description: () => '',
        record: (entry) => {
          const item: AgentActivity = { ...entry, id: crypto.randomUUID(), at: now() }
          turn.local.push(item)
          if (entry.status === 'running') state.phase = 'working'
          publish(session)
          return item.id
        },
        update: (id, patch) => {
          const item = turn.local.find((candidate) => candidate.id === id)
          if (item) Object.assign(item, patch)
          publish(session)
        },
        runAgent: async (name, input) => {
          if (!options.runAgent) throw new Error('Conductor agents are unavailable.')
          const result = await options.runAgent(name, { sessionId: session.sessionId, message: input.message, ...(input.context ? { context: input.context } : {}) }, signal)
          return { text: result.text, model: result.model }
        },
      }
      const tools = [...remoteTools(turn, plan), ...conductorTools(plan, toolContext), ...subagentTools(session, turn, plan, model, idle)]
      // A continued session: the previous turn's messages as the model last read them, when nothing before them changed (the
      // same instructions, tools and model) and they still fit the conversation budget. The conversation then stays out of
      // the request (the model has the real one), and its server reads on from its cache instead of the whole prompt again.
      const previous = session.continuity
      session.continuity = undefined
      const toolsKey = JSON.stringify(tools.map(({ name, description, parameters }) => ({ name, description, parameters })))
      const continued = previous && !inSystem && plan.templates.request && previous.system === system && previous.tools === toolsKey && previous.model === model.label && previous.tokens <= plan.limits.conversationBudget ? previous : null
      const prompt = continued ? renderTemplate(plan.templates.request, { state: plan.state, conversation: '', request: plan.prompt }) : fresh
      turn.continued = Boolean(continued)
      if (new Set(tools.map((tool) => tool.name)).size !== tools.length) throw new Error('Two of the agent\'s tools have the same name.')
      state.phase = 'thinking'
      publish(session, true)
      /** The agent's model request in progress (its log entry). */
      let answer: Extract<AgentTraceEntry, { kind: 'model' }> | null = null
      /** Stops the live line of the step in progress (watchLive). */
      let stopLive = () => {}
      /** The tool calls that request is writing, by their place in its answer: the chat counts them as they stream. */
      let drafting = new Map<number, DraftScanner>()
      /** A new step began: its first words start a new paragraph of the reply so far. */
      let paragraph = false
      /** Tasks that ended since the agent's last step and whose outcome it has not read: handed over before the next one. */
      const finishedNotes = () => turn.tasks.filter((task) => task.status !== 'running' && !task.delivered).flatMap((task) => {
        const template = plan.subagents?.find((sub) => sub.id === task.agent)?.finished
        if (!template) return []
        task.delivered = true
        return [renderTemplate(template, { task: task.text, report: task.report ?? task.error ?? task.status })]
      })
      /** Notes for the agent before its next request: a subagent still working when it answered. */
      const reminders: string[] = []
      const reply = await runLoop(model, {
        system, prompt, images: plan.images, tools, signal, ...(plan.model.effort ? { reasoning: plan.model.effort } : {}),
        ...(continued ? { history: continued.messages } : {}),
        contextWindow: plan.model.contextWindow, answerTokens: plan.model.maxOutput ?? Math.ceil(plan.limits.responseChars / cpt),
        startTokens: tokensOf(system, cpt) + tokensOf(prompt, cpt) + tokensOf(toolsKey, cpt) + plan.images.length * plan.limits.imageTokens + (continued ? continued.tokens : 0),
        estimate: { charactersPerToken: cpt, imageTokens: plan.limits.imageTokens },
        window: plan.limits.window ? {
          ...plan.limits.window,
          refresh: async () => parseAgentStateRefresh(await turn.rpc.call({ op: 'state', turnId: turn.submit.turnId }, signal)),
        } : undefined,
        onContext: (tokens) => { used = tokens; answering = 0; measure(); publish(session) },
        onStep: () => {
          idle()
          if (state.phase === 'working') state.phase = 'thinking'
          paragraph = state.response.length > 0
          drafting = new Map()
          answer = { kind: 'model', id: crypto.randomUUID(), at: now(), reasoningAt: turn.reasoned, text: '', reasoning: '' }
          trace(turn, answer)
          stopLive()
          stopLive = watchLive(session, model, answer, signal)
          measure()
          publish(session)
        },
        onText: (delta) => {
          idle()
          if (answer) {
            answer.answeringAt ??= now()
            // the step's words stream into its own log entry, so the chat shows them where they belong as they arrive
            answer.text = clip(turn, `${answer.text}${delta}`)
          }
          answering += delta.length
          if (state.response.length >= plan.limits.responseChars) return
          const lead = paragraph && !/\n\s*$/.test(state.response) ? '\n\n' : ''
          paragraph = false
          const piece = `${lead}${delta}`.slice(0, plan.limits.responseChars - state.response.length)
          state.response += piece
          measure()
          publish(session)
        },
        onReasoning: (delta) => {
          idle()
          if (answer) {
            answer.answeringAt ??= now()
            // each step keeps its own thinking (the end when it is very long), so the log shows every step's in full
            answer.reasoning = `${answer.reasoning ?? ''}${delta}`.slice(-plan.limits.traceChars * 4)
          }
          answering += delta.length
          turn.reasoned += delta.length
          // the step holds its own thinking; the turn-wide buffer (read only by logs from before) stays empty
          state.reasoningAt = turn.reasoned
          measure()
          publish(session)
        },
        onToolDraft: (draft) => {
          idle()
          if (!answer) return
          answer.answeringAt ??= now()
          const scanner = drafting.get(draft.index) ?? draftScanner(draft.name)
          drafting.set(draft.index, scanner)
          scanner.rename(draft.name)
          scanner.push(draft.delta)
          if (draft.done) scanner.finish()
          // the step shows the calls it is writing, counted as they stream, so a long call never looks like a hang
          answer.drafts = [...drafting.values()].map((one) => one.view())
          answering += draft.delta.length
          measure()
          publish(session)
        },
        onAnswer: (text) => {
          stopLive()
          if (answer) { answer.text = clip(turn, text); delete answer.drafts }
          publish(session)
        },
        onToolStart: (call) => {
          idle()
          let input: string
          try { input = JSON.stringify(call.arguments ?? {}, null, 2) } catch { input = String(call.arguments) }
          turn.tool = call.id
          trace(turn, { kind: 'tool', id: call.id, at: now(), name: call.name, input: clip(turn, input), output: null, error: false, images: 0, finishedAt: null })
          publish(session)
        },
        onToolEnd: (id, result) => {
          idle()
          if (turn.tool === id) turn.tool = null
          const entry = state.trace.findLast((item) => item.kind === 'tool' && item.id === id && !item.agent)
          if (entry?.kind === 'tool') Object.assign(entry, { output: clip(turn, result.text), error: Boolean(result.isError), images: result.images?.length ?? 0, finishedAt: now() })
          publish(session)
        },
        steering: () => {
          const read = turn.steering.splice(0)
          for (const item of read) {
            const entry = state.trace.find((candidate) => candidate.kind === 'steer' && candidate.id === item.id)
            if (entry?.kind === 'steer') entry.delivered = true
          }
          if (read.length) publish(session)
          const notes = [...reminders.splice(0), ...finishedNotes()]
          return [...read.map((item) => plan.templates.steer ? renderTemplate(plan.templates.steer, { text: item.text }) : item.text), ...notes]
        },
        // An answer while a subagent still works on a task is held back once per task: the agent is told and decides.
        steered: () => {
          for (const task of turn.tasks.filter((item) => item.status === 'running' && !item.reminded)) {
            task.reminded = true
            const waiting = plan.subagents?.find((sub) => sub.id === task.agent)?.waiting
            if (waiting) reminders.push(renderTemplate(waiting, { task: task.text }))
          }
          // a task that ended with an outcome the agent has not read keeps the loop going once, so it gets the report
          const unread = turn.tasks.some((task) => task.status !== 'running' && !task.delivered && plan.subagents?.find((sub) => sub.id === task.agent)?.finished)
          return turn.steering.length > 0 || reminders.length > 0 || unread
        },
      })
      signal.throwIfAborted()
      state.response = (reply.text || state.response).trim().slice(0, plan.limits.responseChars)
      if (!state.response) state.response = activity(turn).map((item) => item.label).join('. ')
      if (!state.response) throw new Error('The model returned no reply, even when asked again: its thinking ended without a word or a tool call (thinking that goes in circles does this, and so does a model that cannot call tools). Try again, or choose another model in Settings › Agents.')
      state.phase = 'complete'
      // the next turn of this session goes on from these messages (a turn that failed or was stopped leaves none: its last
      // exchange may be unfinished, and the app's conversation is the safe start)
      session.continuity = { system, tools: toolsKey, model: model.label, messages: reply.messages, tokens: messageTokens(reply.messages, { charactersPerToken: cpt, imageTokens: plan.limits.imageTokens }) }
    } catch (error) {
      if (signal.aborted) {
        const reason = signal.reason instanceof Error ? signal.reason.message : ''
        state.phase = reason === IDLE_STOP ? 'error' : 'cancelled'
        state.error = state.phase === 'error' ? reason : null
      } else {
        state.phase = 'error'
        state.error = describe(error, errorLimit)
      }
      for (const item of [...turn.remote, ...turn.local]) if (item.status === 'running') item.status = signal.aborted ? 'cancelled' : 'failed'
    } finally {
      await stopTasks(turn)
      if (timer) clearTimeout(timer)
      // stopping a turn stops the agent only: the renders and jobs it started keep running, and the next turn picks them up
      state.running = false
      state.finishedAt = now()
      const phase = state.phase === 'complete' ? 'complete' : state.phase === 'cancelled' ? 'cancelled' : 'error'
      // a turn whose outcome is out takes no more questions or steering
      turns.delete(turn.submit.turnId)
      await report(turn, {
        ran: turn.started, phase, response: state.response, reasoning: state.reasoning, reasoningAt: state.reasoningAt, activity: activity(turn), trace: structuredClone(state.trace), model: state.model,
        startedAt: state.startedAt, finishedAt: state.finishedAt, contextTokens: state.contextTokens,
        error: phase === 'complete' ? null : phase === 'cancelled' ? (turn.started ? 'Stopped before the agent finished.' : 'Cancelled before it ran.') : state.error,
      })
    }
  }

  function begin(session: Session, turn: Turn) {
    session.active = turn
    turn.view.phase = 'queued'
    turn.done = execute(session, turn).finally(() => {
      session.last = turn
      session.active = null
      turns.delete(turn.submit.turnId)
      const next = session.queue.shift()
      if (next) begin(session, next)
      publish(session, true)
    })
  }

  async function finishQueued(turn: Turn, error: string) {
    turns.delete(turn.submit.turnId)
    turn.view.running = false
    turn.view.phase = 'cancelled'
    turn.view.finishedAt = now()
    await report(turn, {
      ran: false, phase: 'cancelled', response: '', reasoning: '', reasoningAt: 0, activity: [], trace: [], model: '', startedAt: turn.queuedAt, finishedAt: turn.view.finishedAt, contextTokens: 0, error,
    })
  }

  function cancelRunning(turn: Turn, reason: string) {
    if (turn.controller.signal.aborted) return
    turn.controller.abort(new Error(reason))
    // The app stops the turn's tool work (its image run) even when no tool call is in flight right now.
    if (turn.started) void turn.rpc.call({ op: 'cancel', turnId: turn.submit.turnId }).catch(() => {})
  }

  const host = {
    /** Queue a turn behind its session's running one. Submitting the same turn id again changes nothing. */
    submit(submit: AgentTurnSubmit): AgentSessionView {
      watchContexts()
      const existing = turns.get(submit.turnId)
      if (existing) {
        if (existing.session.workspaceId !== submit.workspaceId) throw new TurnRequestError(409, 'A turn with this id belongs to another workspace.')
        return view(existing.session)
      }
      const contexts = options.contexts?.() ?? null
      if (contexts && !contexts.workspace(submit.workspaceId)) throw new TurnRequestError(409, 'The workspace is not open.')
      const session = sessionFor(submit)
      const at = now()
      let notice: (waiting: boolean) => void = () => {}
      const rpc = rpcFor(submit.provider, (waiting) => notice(waiting))
      const turn: Turn = {
        submit, rpc, queuedAt: at, controller: new AbortController(), started: false,
        remote: [], local: [], contextRevision: null, limits: null, steering: [], reasoned: 0, model: null, tasks: [], tool: null, idle: () => {}, done: Promise.resolve(),
        view: { id: submit.turnId, ownerId: submit.subjectId, phase: 'queued', running: true, startedAt: at, finishedAt: null, response: '', reasoning: '', reasoningAt: 0, activity: [], trace: [], error: null, model: '', contextTokens: 0 },
      }
      notice = waitNotice(session, turn)
      turns.set(submit.turnId, { session, turn })
      if (session.active) session.queue.push(turn)
      else begin(session, turn)
      publish(session, true)
      return view(session)
    },

    /** Busy sessions (running or waiting) and sessions with a recent turn, of one workspace only. */
    sessions(workspaceId: string): AgentSessionView[] {
      return [...sessions.values()].filter((session) => session.workspaceId === workspaceId && (session.active || session.queue.length)).map(view)
    },

    session(workspaceId: string, sessionId: string): AgentSessionView | null {
      const session = sessions.get(keyOf(workspaceId, sessionId))
      return session ? view(session) : null
    },

    /** Stop the running turn and every waiting one. Resolves once the stopped turns reported their outcome. */
    async cancelSession(workspaceId: string, sessionId: string, reason = 'Stopped.'): Promise<AgentSessionView | null> {
      const session = sessions.get(keyOf(workspaceId, sessionId))
      if (!session) return null
      const waiting = session.queue.splice(0)
      const running = session.active
      if (running) cancelRunning(running, reason)
      await Promise.all(waiting.map((turn) => finishQueued(turn, 'Cancelled before it ran.')))
      publish(session, true)
      await running?.done.catch(() => {})
      return view(session)
    },

    /** Stop one turn: the running one, or take a waiting one out of the queue. */
    async cancelTurn(workspaceId: string, turnId: string): Promise<AgentSessionView | null> {
      const entry = turns.get(turnId)
      if (!entry || entry.session.workspaceId !== workspaceId) return null
      const { session, turn } = entry
      const index = session.queue.indexOf(turn)
      if (index >= 0) {
        session.queue.splice(index, 1)
        await finishQueued(turn, 'Cancelled before it ran.')
      } else {
        cancelRunning(turn, 'Stopped.')
        await turn.done.catch(() => {})
      }
      publish(session, true)
      return view(session)
    },

    /** The app's live tool activity while a tool call runs (an image's id as soon as its run starts). */
    activity(workspaceId: string, turnId: string, list: AgentActivity[]): boolean {
      const entry = turns.get(turnId)
      if (!entry || entry.session.workspaceId !== workspaceId || !Array.isArray(list)) return false
      entry.turn.remote = list
      // the app reporting its tool's progress (an image run, a download) is progress too
      entry.turn.idle()
      if (list.some((item) => item.status === 'running')) entry.turn.view.phase = 'working'
      publish(entry.session)
      return true
    },

    /** A message from the user for a turn that is running or waiting: the model reads it before its next request. */
    steer(workspaceId: string, turnId: string, text: string): boolean {
      const entry = turns.get(turnId)
      if (!entry || entry.session.workspaceId !== workspaceId) throw new TurnRequestError(404, 'This turn is no longer running.')
      const { session, turn } = entry
      if (turn.controller.signal.aborted) throw new TurnRequestError(409, 'This turn is stopping.')
      const clean = text.trim().slice(0, turn.limits?.traceChars ?? STEER_CHARS)
      if (!clean) throw new TurnRequestError(400, 'Write a message for the agent.')
      const id = crypto.randomUUID()
      turn.steering.push({ id, text: clean })
      // a running subagent task (the scout searching) reads it too, so "search for X instead" reaches it before the agent waits it out
      for (const task of turn.tasks) if (task.status === 'running') task.steering.push(clean)
      trace(turn, { kind: 'steer', id, at: now(), text: clean, delivered: false })
      publish(session, true)
      return true
    },

    /**
     * A tool's one-off question to the running turn's model (a rater looking at a picture, an attribution): no tools, its
     * own context, stopped with the turn. It is logged under the tool call that asked (`ask` entry: its label, thinking
     * as it streams, and answer), so the user sees why an image got its score.
     */
    async ask(turnId: string, question: AgentAsk): Promise<string> {
      const entry = turns.get(turnId)
      if (!entry || entry.session.workspaceId !== question.workspaceId) throw new TurnRequestError(404, 'This turn is no longer running.')
      const { session, turn } = entry
      if (!turn.model || turn.controller.signal.aborted) throw new TurnRequestError(409, 'This turn is not running.')
      if (question.images?.length && !turn.model.images) throw new TurnRequestError(400, 'This turn\'s model takes no pictures.')
      const max = (turn.limits?.traceChars ?? STEER_CHARS) * 4
      const log: Extract<AgentTraceEntry, { kind: 'ask' }> = { kind: 'ask', id: crypto.randomUUID(), at: now(), label: question.label ?? 'Question', text: '', reasoning: '', error: false, finishedAt: null, ...(turn.tool ? { parent: turn.tool } : {}) }
      trace(turn, log)
      publish(session)
      try {
        const answer = await completeAnswer(withSource(turn.model.loop, question.source ?? { kind: 'ask', label: `Question · ${turnSource(turn).label}` }), {
          system: question.system, user: question.prompt, images: question.images, signal: turn.controller.signal, ...(question.reasoning ? { reasoning: question.reasoning } : {}),
          onReasoning: (delta) => { turn.idle(); log.reasoning = `${log.reasoning}${delta}`.slice(-max); publish(session) },
        })
        Object.assign(log, { text: clip(turn, answer.text), reasoning: (answer.reasoning || log.reasoning).slice(-max), finishedAt: now() })
        publish(session)
        if (!answer.text) throw new TurnRequestError(502, 'The model returned an empty answer.')
        return answer.text
      } catch (error) {
        if (log.finishedAt === null) Object.assign(log, { error: true, text: clip(turn, error instanceof Error ? error.message : String(error)), finishedAt: now() })
        else log.error = true
        publish(session)
        throw error
      }
    },

    /**
     * A one-off question to a named provider and model with no turn (a picture judge): the same call as `ask`, on a model built
     * from the provider's configuration, through Conductor's own provider routes and queue. Stopped by `signal`. Whether the
     * model takes pictures is the provider's to answer (Conductor does not know it).
     */
    async askModel(question: AgentModelAsk, signal: AbortSignal): Promise<string> {
      const id = crypto.randomUUID()
      let model: LoopModel
      try {
        model = loopModel(options, {
          sessionId: `ask:${id}`, workspaceId: question.workspaceId, turnId: id, source: question.source ?? { kind: 'ask', label: 'Unlabeled · model question' },
          plan: {
            provider: question.provider, model: question.model, contextWindow: 128_000, maxOutput: null, reasoning: Boolean(question.reasoning), images: Boolean(question.images?.length),
            ...(question.reasoning ? { effort: question.reasoning } : {}), ...(question.thinkingTokens ? { thinkingTokens: question.thinkingTokens } : {}),
          },
        })
      } catch (error) {
        throw new TurnRequestError(400, error instanceof Error ? error.message : String(error))
      }
      const answer = await completeAnswer(model, { system: question.system, user: question.prompt, images: question.images, signal, ...(question.reasoning ? { reasoning: question.reasoning } : {}) })
      if (!answer.text) throw new TurnRequestError(502, 'The model returned an empty answer.')
      return answer.text
    },

    /** Fold older messages into the summary now (the context meter's Compact); false when there is nothing to fold. */
    async compact(request: AgentCompactRequest): Promise<boolean> {
      const session = sessions.get(keyOf(request.workspaceId, request.sessionId))
      if (session?.active || session?.queue.length) throw new TurnRequestError(409, 'Wait for the agent to finish before compacting.')
      const rpc = rpcFor(request.provider)
      const id = crypto.randomUUID()
      const controller = new AbortController()
      const plan = parseAgentTurnPlan(await rpc.call({ op: 'prepare', turnId: id, mode: 'compact' }, controller.signal))
      const model = loopModel(options, { sessionId: request.sessionId, workspaceId: request.workspaceId, turnId: id, plan: plan.model, source: { kind: 'compaction', label: request.source ? `Compaction · ${request.source.label}` : 'Compaction' } })
      return Boolean(await compact(model, plan, id, rpc, plan.conversation.summary, plan.conversation.messages, controller.signal))
    },

    /** A workspace locked or sealed: its turns stop and its waiting turns are dropped (reported as not run). */
    cancelWorkspace(workspaceId: string, reason = 'The workspace sealed.'): number {
      let count = 0
      for (const session of [...sessions.values()]) {
        if (session.workspaceId !== workspaceId) continue
        if (session.active || session.queue.length) count++
        void host.cancelSession(workspaceId, session.sessionId, reason).finally(() => { if (!session.active && !session.queue.length) sessions.delete(session.key) })
      }
      return count
    },

    /** Global lock: every turn everywhere stops. */
    cancelAll(reason = 'AIStudio cleared its runtime configuration.') {
      for (const workspaceId of new Set([...sessions.values()].map((session) => session.workspaceId))) host.cancelWorkspace(workspaceId, reason)
    },

    /** Await every running turn (tests and shutdown). */
    async drain() {
      await Promise.all([...sessions.values()].map((session) => session.active?.done.catch(() => {})))
    },

    stop() {
      closing.abort(new Error('Conductor is stopping.'))
      unwatch()
      for (const session of sessions.values()) if (session.timer) clearTimeout(session.timer)
    },
  }
  return host
}

export type TurnHost = ReturnType<typeof createTurnHost>
