/**
 * Conductor's agent-turn contract: Conductor runs AIStudio agent turns (the loop, context assembly,
 * compaction, tool dispatch, per-session queueing, streaming), while workspace content stays in the app.
 * Dependency-free like `jobs.ts`; the desktop app imports these types (type-only).
 *
 * Conductor routes (same bearer auth as every other route):
 *   POST /agents/turns                         AgentTurnSubmit → AgentSessionView (queued behind the session's running turn)
 *   GET  /agents/sessions?workspace=           AgentSessionView[] (busy sessions of that workspace)
 *   POST /agents/sessions/:id/cancel           { workspaceId } → AgentSessionView | null (running turn and every waiting one)
 *   POST /agents/turns/:id/cancel              { workspaceId } → AgentSessionView | null (one turn, running or waiting)
 *   POST /agents/turns/:id/activity            { workspaceId, activity } (the app's live tool activity while a tool call runs)
 *   POST /agents/turns/:id/steer               { workspaceId, text } → { ok } (a message for the running turn, read before its next model request)
 *   POST /agents/turns/:id/ask                 AgentAsk → { text } (a tool's own one-off question to the running turn's model, e.g. a judge
 *                                              looking at a picture; no tools, its own context, cancelled with the turn)
 *   POST /agents/ask                           AgentModelAsk → { text } (a one-off question to a named provider and model, no turn: a picture judge;
 *                                              no tools, its own context, cancelled when the client goes away)
 *   POST /agents/compact                       AgentCompactRequest → { compacted: boolean }
 *
 * Tool provider RPC (Conductor → app, `POST <app>/api/internal/agents`): `authorization: Bearer <capability token>`.
 * The app mints one token per turn, scoped to one workspace and one owner subject (profile + subject id), and
 * revokes it when the turn's outcome is reported. Conductor never receives vault access; every workspace read
 * or write happens in the app under that token.
 *
 * Events (backplane/contract.ts, scope `workspace:<id>`): `agent.turn` { sessionId, turn, queued } on every
 * state change, coalesced while streaming (the turn view carries the reply so far).
 */

export type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue }

/** A picture handed to the model: base64 bytes (no `data:` prefix) and their media type (image/png, image/jpeg, image/webp…). */
export type AgentImage = { data: string; mimeType: string }

/** The app counts a picture at this many tokens of context budget when a plan omits `limits.imageTokens`. */
const DEFAULT_IMAGE_TOKENS = 1024
/** A turn's detailed log keeps this many entries, and each text in it this many characters, when a plan omits `limits.traceEntries`/`traceChars`. */
const DEFAULT_TRACE_ENTRIES = 300
const DEFAULT_TRACE_CHARS = 2000

/** One visible thing the agent did during a turn (mirrors the app's AgentActivity). */
export type AgentActivity = {
  id: string
  kind: string
  label: string
  status: 'running' | 'done' | 'failed' | 'cancelled'
  detail: string | null
  imageId: string | null
  targetId?: string | null
  made?: number
  /** A model-store page the action is about (Weightroom Browse route, `civitai/376130`). */
  link?: string | null
  /** The subagent that did it (`scout`); unset for the agent itself. */
  agent?: string
  /** How far a long action is (a download's bytes): done of total, total null when unknown. */
  progress?: { done: number; total: number | null } | null
  /** A loop iteration this action belongs to (the chat groups them as "Loop 3 / 8"). */
  loop?: { index: number; count: number | null }
  /** A learn attempt this action belongs to: its number, the best score so far and the target. */
  attempt?: { index: number; best: number | null; target: number }
  at: number
}

/**
 * One entry of a turn's detailed log, in order: each model request (`reasoning` is its own thinking, the end kept when
 * long; older logs instead read the turn's `reasoning` from `reasoningAt` up to the next model entry's, both counted from
 * the turn's first reasoning character; `text` what it wrote besides tool calls; `answeringAt` when its first token
 * arrived, absent while the model has not started on it, reading the request or still busy with another one), each tool
 * call with its input and result (shortened), each one-off question a tool asked the turn's model (`ask`: a rating, an
 * attribution, an alignment, with its thinking and answer, nested under the tool call that asked it by `parent`), and each
 * message the user sent the running turn (`delivered` once the model has read it).
 */
/**
 * A tool call the model is still writing (its arguments stream in): its tool, how many characters have come, how many items each
 * list holds so far by its path (`scenes`, `scenes[].shots`) and the newest text value written whole; `done` once the call is whole.
 */
export type AgentToolDraft = { name: string; characters: number; items: Record<string, number>; last: { key: string; text: string } | null; done: boolean }

export type AgentTraceEntry = (
  | { kind: 'model'; id: string; at: number; reasoningAt: number; text: string; reasoning?: string; answeringAt?: number; drafts?: AgentToolDraft[]; live?: { at: number; text: string } }
  | { kind: 'tool'; id: string; at: number; name: string; input: string; output: string | null; error: boolean; images: number; finishedAt: number | null }
  | { kind: 'steer'; id: string; at: number; text: string; delivered: boolean }
  | { kind: 'task'; id: string; at: number; text: string; status: 'running' | 'done' | 'failed' | 'cancelled'; report: string | null; finishedAt: number | null }
  | { kind: 'ask'; id: string; at: number; label: string; text: string; reasoning: string; error: boolean; finishedAt: number | null; parent?: string }
) & {
  /**
   * A subagent's entry (AgentTurnPlan.subagents): its id and the task it works on. Its model entries carry their own
   * `reasoning` instead of offsets into the turn's; a `task` entry is the task itself (what it was asked, how it ended).
   */
  agent?: string
  task?: string
}

export type AgentTurnPhase = 'queued' | 'compacting' | 'thinking' | 'working' | 'complete' | 'cancelled' | 'error'

/** Live state of one turn (mirrors the app's AgentTurn). */
export type AgentTurnView = {
  id: string
  ownerId: string
  phase: AgentTurnPhase
  running: boolean
  startedAt: number
  finishedAt: number | null
  response: string
  reasoning: string
  /** Where `reasoning` starts in the turn's whole reasoning (older reasoning is dropped past the buffer limit). */
  reasoningAt: number
  activity: AgentActivity[]
  trace: AgentTraceEntry[]
  error: string | null
  model: string
  contextTokens: number
}

export type AgentQueuedView = { turnId: string; messageId: string; text: string; createdAt: number }

export type AgentSessionView = {
  sessionId: string
  workspaceId: string
  profileId: string
  subjectId: string
  /** The running turn, or the last one Conductor ran for this session. */
  turn: AgentTurnView | null
  queued: AgentQueuedView[]
}

/** What a model request is for, shown in the AI queue: short plain words naming the feature, never a name or prompt of the user's. */
export type AgentSource = { kind: string; label: string }

function sourceOf(value: unknown): AgentSource | undefined {
  if (!isRecord(value) || typeof value.label !== 'string' || !value.label.trim()) return undefined
  const kind = typeof value.kind === 'string' && value.kind.trim() ? value.kind.trim().slice(0, 40) : 'app'
  return { kind, label: value.label.trim().slice(0, 120) }
}

/** Where Conductor reaches the app's tool provider for one turn. `url` is used only when Conductor has no configured app address (tests). */
export type ToolProviderAccess = { token: string; url?: string }

export type AgentTurnSubmit = {
  /** Stable id: submitting the same id twice keeps the one turn. */
  turnId: string
  workspaceId: string
  /** The agent session ('<profile>:<subject id>'); turns of one session run one at a time, in order. */
  sessionId: string
  profileId: string
  subjectId: string
  /** The saved user message this turn answers, and its text for the waiting list. */
  messageId: string
  text: string
  provider: ToolProviderAccess
  /** The agent as the AI queue names it ("Director (Video Studio)"); unset: "Agent · <profile id>". */
  source?: AgentSource
}

/**
 * A one-off question a tool asks the running turn's model: its own system prompt, message and pictures (only for a
 * model that takes images), and how hard it should think (a structured extraction needs little; unset: the model's own default).
 */
export type AgentAskReasoning = 'low' | 'medium' | 'high'
/** How hard a turn's own requests think: pi-ai's thinking levels, least to most (`off` sends none; the model's `thinkingLevelMap` names each in the provider's words). */
export type AgentEffort = 'off' | 'minimal' | AgentAskReasoning | 'xhigh' | 'max'
export const AGENT_EFFORTS: readonly AgentEffort[] = ['off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max']
/** OpenAI's service tier (Responses API and the ChatGPT sign-in): flex is slower and cheaper, priority faster. */
export type AgentSpeed = 'flex' | 'priority'
export const AGENT_SPEEDS: readonly AgentSpeed[] = ['flex', 'priority']
/** `label` names the question in the turn's log ("Rating image 3"); unset questions are logged as "Question". */
export type AgentAsk = { workspaceId: string; system: string; prompt: string; images?: AgentImage[]; reasoning?: AgentAskReasoning; label?: string; source?: AgentSource }

export function parseAgentAsk(value: unknown): AgentAsk {
  if (!isRecord(value)) throw new Error('A question must be a JSON object.')
  const system = typeof value.system === 'string' ? value.system : ''
  const prompt = text(value.prompt, 'prompt', 200_000)
  if (value.reasoning !== undefined && !['low', 'medium', 'high'].includes(value.reasoning as string)) throw new Error('reasoning is "low", "medium" or "high".')
  const label = typeof value.label === 'string' && value.label.trim() ? value.label.trim().slice(0, 200) : undefined
  return { workspaceId: text(value.workspaceId, 'workspaceId'), system: system.slice(0, 200_000), prompt, images: images(value.images, 'images'), ...(value.reasoning ? { reasoning: value.reasoning as AgentAskReasoning } : {}), ...(label ? { label } : {}), ...(sourceOf(value.source) ? { source: sourceOf(value.source) } : {}) }
}

/**
 * A one-off question to a named model, outside any turn (`POST /agents/ask`): the same call as a tool's question to a turn's
 * model, built from the provider and model given. `thinkingTokens` caps the thinking where the provider declares a cap field.
 */
export type AgentModelAsk = AgentAsk & { provider: string; model: string; thinkingTokens?: number }

export function parseAgentModelAsk(value: unknown): AgentModelAsk {
  const ask = parseAgentAsk(value)
  const input = value as Record<string, unknown>
  const thinking = input.thinkingTokens
  if (thinking !== undefined && (typeof thinking !== 'number' || !Number.isInteger(thinking) || thinking < 1 || thinking > 1_000_000)) throw new Error('thinkingTokens must be a whole number of tokens.')
  return { ...ask, provider: text(input.provider, 'provider', 128), model: text(input.model, 'model', 512), ...(thinking ? { thinkingTokens: thinking as number } : {}) }
}

export type AgentCompactRequest = { workspaceId: string; sessionId: string; provider: ToolProviderAccess; source?: AgentSource }


/**
 * The model a turn runs on, resolved by the app from the workspace's agent settings (never a fallback). `effort` is how
 * hard the turn's own requests (the agent's steps and its subagents') think, sent as the request's reasoning level;
 * absent: the model's default (a local reasoning model's default can run for minutes on one step). `thinkingTokens`: the
 * most tokens any one request of the turn may think, sent where the provider's plugin declares a cap field; absent, or a provider without one: no cap.
 */
export type AgentModelPlan = {
  provider: string; model: string; contextWindow: number; maxOutput: number | null; reasoning: boolean; images: boolean; effort?: AgentEffort
  thinkingTokens?: number
  /** The service tier every request of the turn asks for (`service_tier`); only the OpenAI Responses shapes read it. */
  speed?: AgentSpeed
  /** pi-ai's level → the provider's own value for this model (null: unsupported), from the app's model catalog. */
  thinkingLevelMap?: Record<string, string | null>
}

/** A workspace content tool the app executes; `parameters` is its JSON schema. `agent`: offered only to that subagent, never to the agent itself. */
export type RemoteToolDeclaration = { name: string; description: string; parameters: Record<string, unknown>; agent?: string }

/**
 * A helper the agent hands tasks to during its turn: its own model loop on the turn's model, with its own instructions and
 * the remote tools declared for it, running beside the agent (which keeps working) until it answers. `start` starts a
 * task (or runs it and waits), `report` reads how one is going or what it found; their words come from the app's agent docs.
 */
export type SubagentDeclaration = {
  id: string
  label: string
  instructions: string
  start: { name: string; description: string }
  report: { name: string; description: string }
  /**
   * What the agent is told, once per task, when it answers while the task still runs (`{{task}}`: what it was asked),
   * so it waits for the report instead of losing it; '' tells it nothing.
   */
  waiting?: string
  /** What the subagent is told, once per task, when it stops without writing a report, so it writes one; '' ends the task as it is. */
  unreported?: string
  /**
   * What the agent is told before its next step when a task has ended and it has not read the outcome yet (`{{task}}`:
   * what it was asked, `{{report}}`: its report or why it failed), so a report arrives without asking for it; '' leaves
   * the agent to read it with the report tool.
   */
  finished?: string
}

/** What the app hands Conductor to run one turn: rendered agent words, templates and the conversation; Conductor assembles. */
export type AgentTurnPlan = {
  model: AgentModelPlan
  /** The turn's own message (with attachment descriptions). */
  prompt: string
  /** Pictures attached to the turn's own message, in attachment order (the prompt text already lists them). `[]` when none or the model takes no images. */
  images: AgentImage[]
  /**
   * The agent doc `session` templates: Instructions (the system prompt), Conversation, Request (the turn's user message:
   * the agent's state, the conversation and the request; '' for one written before it existed), Compaction, Compaction request.
   * The system prompt stays the same from turn to turn so a model server reuses its cached prefix (and the tool schemas after it);
   * what changes every turn goes in the user message. The conversation goes wherever Instructions or Request ask for it.
   * Steering wraps a message the user sends the running turn ({{text}}; '' sends the text as it is).
   */
  templates: { instructions: string; conversation: string; request: string; compaction: string; compactionRequest: string; steer: string }
  /** The profile's rendered Instructions (unchanging words) and State (what changes each turn; '' when it has none), and the toolsets' rules. */
  agent: string
  state: string
  tools: string
  /** Values of the compaction prompt (profile doc "Described in summaries as" / "Summaries keep"). */
  summaries: { agent: string; keep: string }
  /** Messages the summary does not cover yet, oldest first, without waiting/pending requests. */
  conversation: { summary: string; messages: { id: string; line: string }[] }
  limits: {
    charactersPerToken: number; conversationBudget: number; recentMessages: number
    responseChars: number; reasoningBufferChars: number; activityEntries: number; errorChars: number
    /** A turn that makes no progress (no model output, no tool result) for this long is stopped; 0 never. Not a cap on a turn that keeps working. */
    turnIdleMs: number
    /** Token estimate the app counts per attached picture, for context budgeting. */
    imageTokens: number
    /** The detailed log's length, and the characters kept of each text in it (tool input and output, model text, steering). */
    traceEntries: number
    traceChars: number
    /**
     * The live window (`policies.agents.window`): after the first request, old assistant thinking is dropped (only the
     * newest is kept), and tool results older than the last `fullResults` exchanges collapse to their `brief` (or the
     * first `briefChars` characters). Exchanges older than the last `keepExchanges` leave the request altogether (the
     * State carries what they did; the user's steering stays), so a loop of any length keeps a bounded request; absent
     * or 0 keeps them all. `nudges` bounds how many times in a row a State refresh's `pending` note keeps the loop going
     * after the model answers without a tool call.
     */
    window: { fullResults: number; briefChars: number; nudges: number; keepExchanges?: number }
  }
  remoteTools: RemoteToolDeclaration[]
  /** Helpers the agent can hand tasks to (none when absent). */
  subagents?: SubagentDeclaration[]
  /** AI-only toolsets Conductor's agent plugins execute, with their descriptions from the workspace's agent docs. */
  conductorToolsets: { id: string; descriptions: Record<string, string> }[]
}

export type AgentTurnOutcome = {
  /** False when the turn never started (cancelled while waiting, or could not be prepared). */
  ran: boolean
  phase: 'complete' | 'cancelled' | 'error'
  response: string
  reasoning: string
  reasoningAt: number
  activity: AgentActivity[]
  trace: AgentTraceEntry[]
  model: string
  startedAt: number
  finishedAt: number
  contextTokens: number
  error: string | null
}

export type ToolProviderRequest =
  | { op: 'prepare'; turnId: string; mode: 'turn' | 'compact' }
  | { op: 'compacted'; turnId: string; summary: string; through: string }
  | { op: 'tool'; turnId: string; toolCallId: string; name: string; arguments: JsonValue }
  | { op: 'state'; turnId: string }
  | { op: 'finish'; turnId: string; outcome: AgentTurnOutcome }
  | { op: 'cancel'; turnId: string }

/** The live window's per-request refresh (`op: 'state'`): the profile's State re-rendered, and a note to keep going on when the model stops with work still pending (a running task, a nudge). */
export type AgentStateRefresh = { state: string; pending: string | null }

export function parseAgentStateRefresh(value: unknown): AgentStateRefresh {
  if (!isRecord(value) || typeof value.state !== 'string') throw new Error('The app returned no State refresh.')
  return { state: value.state, pending: typeof value.pending === 'string' && value.pending ? value.pending : null }
}

/** Pictures a remote (app) tool returns alongside its JSON output (e.g. a tool that shows the model a gallery image). */
export type ToolCallResult = { output: JsonValue; activity: AgentActivity[]; images?: AgentImage[] }

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

function text(value: unknown, field: string, max = 512): string {
  if (typeof value !== 'string' || !value.trim() || value.length > max) throw new Error(`${field} must contain text.`)
  return value
}

function provider(value: unknown): ToolProviderAccess {
  if (!isRecord(value)) throw new Error('provider must be an object.')
  // Signed capability tokens carry their scope (several ids), so they are longer than a plain id.
  const token = text(value.token, 'provider.token', 4096)
  if (value.url === undefined) return { token }
  const url = text(value.url, 'provider.url', 2048)
  if (!/^https?:\/\//.test(url)) throw new Error('provider.url must be an HTTP address.')
  return { token, url }
}

export function parseAgentTurnSubmit(value: unknown): AgentTurnSubmit {
  if (!isRecord(value)) throw new Error('A turn submission must be a JSON object.')
  return {
    turnId: text(value.turnId, 'turnId'), workspaceId: text(value.workspaceId, 'workspaceId'), sessionId: text(value.sessionId, 'sessionId'),
    profileId: text(value.profileId, 'profileId'), subjectId: text(value.subjectId, 'subjectId'), messageId: text(value.messageId, 'messageId'),
    text: typeof value.text === 'string' ? value.text.slice(0, 4000) : '', provider: provider(value.provider),
    ...(sourceOf(value.source) ? { source: sourceOf(value.source) } : {}),
  }
}

export function parseAgentCompactRequest(value: unknown): AgentCompactRequest {
  if (!isRecord(value)) throw new Error('A compaction request must be a JSON object.')
  return { workspaceId: text(value.workspaceId, 'workspaceId'), sessionId: text(value.sessionId, 'sessionId'), provider: provider(value.provider), ...(sourceOf(value.source) ? { source: sourceOf(value.source) } : {}) }
}

function isAgentImage(value: unknown): value is AgentImage {
  return isRecord(value) && typeof value.data === 'string' && !!value.data && typeof value.mimeType === 'string' && value.mimeType.startsWith('image/')
}

/** A well-formed picture list, or throws when `value` is present but not even a list. Used for the plan's own `images`. */
function images(value: unknown, field: string): AgentImage[] {
  if (value === undefined) return []
  if (!Array.isArray(value)) throw new Error(`${field} must be a list of pictures.`)
  return value.map((item, index) => {
    if (!isAgentImage(item)) throw new Error(`${field}[${index}] is not a well-formed picture.`)
    return { data: item.data, mimeType: item.mimeType }
  })
}

/** Keeps only well-formed pictures, dropping malformed entries; used for remote tool results, which should not fail a turn over one bad picture. */
export function filterAgentImages(value: unknown): AgentImage[] {
  if (!Array.isArray(value)) return []
  return value.filter(isAgentImage).map((item) => ({ data: item.data, mimeType: item.mimeType }))
}

/** Structural check of an app plan before the loop trusts it. */
export function parseAgentTurnPlan(value: unknown): AgentTurnPlan {
  if (!isRecord(value) || !isRecord(value.model) || !isRecord(value.templates) || !isRecord(value.limits) || !isRecord(value.conversation) || !isRecord(value.summaries)) throw new Error('The app returned an incomplete turn plan.')
  const model = value.model
  if (typeof model.provider !== 'string' || typeof model.model !== 'string' || !model.provider || !model.model) throw new Error('The turn plan names no model.')
  if (typeof value.prompt !== 'string' || typeof value.agent !== 'string' || typeof value.tools !== 'string') throw new Error('The turn plan is missing its instructions.')
  if (value.state !== undefined && typeof value.state !== 'string') throw new Error('The turn plan state is invalid.')
  for (const key of ['request', 'steer']) if (value.templates[key] !== undefined && typeof value.templates[key] !== 'string') throw new Error(`The turn plan ${key} template is invalid.`)
  for (const key of ['instructions', 'conversation', 'compaction', 'compactionRequest']) if (typeof value.templates[key] !== 'string') throw new Error(`The turn plan is missing the ${key} template.`)
  if (!Array.isArray(value.conversation.messages) || typeof value.conversation.summary !== 'string') throw new Error('The turn plan has no conversation.')
  if (!Array.isArray(value.remoteTools) || !Array.isArray(value.conductorToolsets)) throw new Error('The turn plan has no tool list.')
  if (value.subagents !== undefined && (!Array.isArray(value.subagents) || !value.subagents.every((item) => isRecord(item) && typeof item.id === 'string' && typeof item.instructions === 'string' && isRecord(item.start) && isRecord(item.report)))) throw new Error('The turn plan\'s subagents are malformed.')
  for (const key of ['charactersPerToken', 'conversationBudget', 'recentMessages', 'responseChars', 'reasoningBufferChars', 'activityEntries', 'errorChars', 'turnIdleMs']) {
    if (typeof value.limits[key] !== 'number' || !(value.limits[key] as number >= 0)) throw new Error(`The turn plan limit ${key} is invalid.`)
  }
  for (const key of ['imageTokens', 'traceEntries', 'traceChars']) {
    const limit = value.limits[key]
    if (limit !== undefined && (typeof limit !== 'number' || !(limit >= 0))) throw new Error(`The turn plan limit ${key} is invalid.`)
  }
  const limits = value.limits
  const optional = (key: string, fallback: number) => typeof limits[key] === 'number' ? limits[key] as number : fallback
  const takesImages = model.images === undefined ? false : Boolean(model.images)
  if (model.effort !== undefined && !AGENT_EFFORTS.includes(model.effort as AgentEffort)) throw new Error(`The turn plan's model effort is one of ${AGENT_EFFORTS.join(', ')}.`)
  if (model.speed !== undefined && !AGENT_SPEEDS.includes(model.speed as AgentSpeed)) throw new Error(`The turn plan's model speed is one of ${AGENT_SPEEDS.join(', ')}.`)
  if (model.thinkingLevelMap !== undefined && (!isRecord(model.thinkingLevelMap) || !Object.entries(model.thinkingLevelMap).every(([level, value]) => AGENT_EFFORTS.includes(level as AgentEffort) && (value === null || (typeof value === 'string' && value.length <= 64))))) throw new Error('The turn plan\'s thinking level map is malformed.')
  if (model.thinkingTokens !== undefined && (!Number.isInteger(model.thinkingTokens) || !((model.thinkingTokens as number) > 0))) throw new Error('The turn plan\'s thinking cap is a whole number of tokens.')
  // the live window's sizes come from the app's policies (agents.window); a plan without them is invalid
  const given = limits.window
  if (!isRecord(given) || !['fullResults', 'briefChars', 'nudges'].every((key) => typeof given[key] === 'number' && (given[key] as number) >= 0)) throw new Error('The turn plan\'s window limits (fullResults, briefChars, nudges) are missing or invalid.')
  if (given.keepExchanges !== undefined && (typeof given.keepExchanges !== 'number' || !(given.keepExchanges >= 0))) throw new Error('The turn plan\'s window limit keepExchanges is invalid.')
  const window = given as { fullResults: number; briefChars: number; nudges: number; keepExchanges?: number }
  return {
    ...value, images: takesImages ? images(value.images, 'images') : [], state: value.state ?? '',
    templates: { ...value.templates, request: value.templates.request ?? '', steer: value.templates.steer ?? '' }, subagents: value.subagents ?? [],
    model: { ...model, images: takesImages },
    limits: { ...value.limits, imageTokens: optional('imageTokens', DEFAULT_IMAGE_TOKENS), traceEntries: optional('traceEntries', DEFAULT_TRACE_ENTRIES), traceChars: optional('traceChars', DEFAULT_TRACE_CHARS), window },
  } as unknown as AgentTurnPlan
}
