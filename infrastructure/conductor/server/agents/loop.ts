import { normalizeContext, type Api, type AssistantMessage, type ImageContent, type Message, type TextContent, type Model, type ProviderStreams, type StreamOptions, type Tool, type ToolCall } from '@earendil-works/pi-ai'
// Bun's type checker does not resolve pi-ai's wildcard `./api/*` export types (the runtime does); typed below.
// @ts-ignore: see above
import { openAICompletionsApi as completions } from '@earendil-works/pi-ai/api/openai-completions.lazy'
// @ts-ignore: see above
import { openAIResponsesApi as responses } from '@earendil-works/pi-ai/api/openai-responses.lazy'
// @ts-ignore: see above
import { openAICodexResponsesApi as codexResponses } from '@earendil-works/pi-ai/api/openai-codex-responses.lazy'
// @ts-ignore: see above
import { anthropicMessagesApi as anthropicApi } from '@earendil-works/pi-ai/api/anthropic-messages.lazy'
// @ts-ignore: see above
import { googleGenerativeAIApi as googleApi } from '@earendil-works/pi-ai/api/google-generative-ai.lazy'
import type { AgentEffort, AgentImage, AgentModelPlan, AgentSpeed } from '../../contracts/agents.ts'
import type { ProviderConfig, ProxyConfig } from '../types.ts'
import { repairArguments, toolCallsInReasoning } from './arguments.ts'

/** A message of the loop's request, as pi-ai sends it: kept between a session's turns (turns.ts `continuity`). */
export type LoopMessage = Message

/**
 * The size of messages kept between turns, estimated as the window estimates tool results: text, tool calls and results by
 * characters, pictures by `imageTokens` each (a message's base64 never counts as text).
 */
export function messageTokens(messages: readonly Message[], estimate: { charactersPerToken: number; imageTokens: number }): number {
  let characters = 0
  let images = 0
  for (const message of messages) {
    if (typeof message.content === 'string') { characters += message.content.length; continue }
    for (const part of message.content) {
      if (part.type === 'text') characters += part.text.length
      else if (part.type === 'thinking') characters += part.thinking.length
      else if (part.type === 'image') images += 1
      else if (part.type === 'toolCall') characters += JSON.stringify(part.arguments ?? {}).length + part.name.length
    }
  }
  return Math.ceil(characters / estimate.charactersPerToken) + images * estimate.imageTokens
}

/** Every State an earlier turn attached, shortened to its note: the next turn's own State is the one that counts. */
function retireHistoryStates(messages: Message[]): void {
  for (const message of messages) {
    if (typeof message.content === 'string') continue
    for (const part of message.content) if (part.type === 'text' && part.text.startsWith('\n<state>') && part.text !== RETIRED_STATE) part.text = RETIRED_STATE
  }
}

/**
 * The agent loop of a AIStudio turn: one model request at a time through Conductor's own provider routes
 * (on behalf of the agent session, so it queues in the provider lane and shows in the AI queue), tool
 * calls executed between requests, until the model answers without calling a tool. Streaming text and
 * reasoning deltas are handed to the caller as they arrive.
 */
const STREAMS: Record<string, () => ProviderStreams> = {
  'openai-completions': completions as () => ProviderStreams,
  'openai-responses': responses as () => ProviderStreams,
  'openai-codex-responses': codexResponses as () => ProviderStreams,
  'anthropic-messages': anthropicApi as () => ProviderStreams,
  'google-generative-ai': () => googleStreams((googleApi as () => ProviderStreams)()),
}

/** A provider's streams as the Google wrapper reads them, whichever pi-ai made them (the Flue host keeps its own, older one). */
type StreamsLike = {
  stream(model: { maxTokens?: number }, context: never, options?: StreamOptions): unknown
  streamSimple(model: { maxTokens?: number }, context: never, options?: StreamOptions): unknown
}

/**
 * pi-ai's Google adapter sends an unknown answer limit (0) as `maxOutputTokens: 0`, which Gemini refuses: with no known limit
 * none is sent, as on the other APIs (an ask, or a model its listing does not size).
 */
export function googleStreams<S extends StreamsLike>(streams: S): S {
  function unlimited(model: { maxTokens?: number }, options?: StreamOptions): StreamOptions | undefined {
    if (model.maxTokens || options?.maxTokens) return options
    return {
      ...options,
      onPayload: async (payload: unknown, entry: Model<Api>) => {
        const next = (await options?.onPayload?.(payload, entry) ?? payload) as { config?: Record<string, unknown> }
        const { maxOutputTokens: _, ...config } = next.config ?? {}
        return { ...next, config }
      },
    }
  }
  return {
    ...streams,
    stream: (model: { maxTokens?: number }, context: never, options?: StreamOptions) => streams.stream(model, context, unlimited(model, options)),
    streamSimple: (model: { maxTokens?: number }, context: never, options?: StreamOptions) => streams.streamSimple(model, context, unlimited(model, options)),
  } as S
}

/** `extra`: fields every request of the turn carries (the plan's thinking cap, in the field its provider plugin declares). */
export type LoopModel = { entry: Model<Api>; streams: ProviderStreams; apiKey: () => string; label: string; extra?: Record<string, unknown>; provider: ProviderConfig; serviceTier?: AgentSpeed
  /** Ends the queued or running request with this key (`x-aistudio-request`); Conductor's queue, in this process. */
  cancelRequest?: (key: string) => void }

/** One request's options: the key, the stop signal, its reasoning level and the turn's extra request fields. */
function requestOptions(model: LoopModel, signal: AbortSignal, reasoning?: AgentEffort) {
  const extra = model.extra
  // The request carries its own key and ends in the queue when the signal aborts: a fetch that is aborted does not always
  // close its connection, so the proxy cannot rely on the disconnect alone.
  const cancel = model.cancelRequest
  const key = cancel ? crypto.randomUUID() : null
  if (cancel && key) {
    if (signal.aborted) cancel(key)
    else signal.addEventListener('abort', () => cancel(key), { once: true })
  }
  return {
    ...(key ? { headers: { 'x-aistudio-request': key } } : {}),
    // `off` sends no level: pi-ai then asks the model not to think where it can (its map's `off`)
    apiKey: model.apiKey(), signal, ...(reasoning && reasoning !== 'off' ? { reasoning } : {}), ...(model.serviceTier ? { serviceTier: model.serviceTier } : {}),
    ...(extra ? { onPayload: (payload: unknown) => ({ ...(payload as Record<string, unknown>), ...extra }) } : {}),
  }
}

export type LoopTool = {
  name: string
  description: string
  parameters: Record<string, unknown>
  run(toolCallId: string, input: unknown): Promise<{ text: string; isError?: boolean; images?: AgentImage[] }>
}

/** A copy of `model` whose requests name `source` in the AI queue (short plain words; no names or prompts). */
export function withSource(model: LoopModel, source: { kind: string; label: string }): LoopModel {
  return { ...model, entry: { ...model.entry, headers: { ...model.entry.headers, 'x-aistudio-source-kind': encodeURIComponent(source.kind), 'x-aistudio-source-label': encodeURIComponent(source.label) } } }
}

/** The model a turn uses, routed through this Conductor. Throws a readable reason; never substitutes another model. */
export function loopModel(options: { selfUrl: () => string; token: string; config: () => ProxyConfig | null; thinkingCapField?: (provider: ProviderConfig) => string | null; cancelRequest?: (key: string) => void }, input: { sessionId: string; workspaceId: string; turnId: string; plan: AgentModelPlan; source?: { kind: string; label: string } }): LoopModel {
  const config = options.config()
  if (!config) throw new Error('Conductor has no settings yet.')
  const provider = config.providers.find((item) => item.id === input.plan.provider)
  if (!provider) throw new Error(`Unknown provider "${input.plan.provider}".`)
  if (!provider.enabled) throw new Error(`${provider.label} is turned off. Enable it in Settings › AI Providers.`)
  const streams = STREAMS[provider.api]
  if (!streams) throw new Error(`${provider.label} uses an API agents cannot call.`)
  const codex = provider.api === 'openai-codex-responses'
  // Google and Anthropic clients send their key in a non-bearer header (`x-goog-api-key` / `x-api-key`); the relay replaces
  // it with the provider's own credential, so they get a placeholder key and authenticate to Conductor with `x-aistudio-proxy-token`.
  const google = provider.api === 'google-generative-ai'
  const anthropic = provider.api === 'anthropic-messages'
  // Anthropic Messages requires a positive `max_tokens` (and room above any thinking budget); use a bounded fallback when the server reports none.
  const maxTokens = input.plan.maxOutput ?? (anthropic ? Math.min(32768, Math.max(4096, Math.floor(input.plan.contextWindow / 4))) : 0)
  const entry: Model<Api> = {
    id: input.plan.model, name: input.plan.model, api: provider.api, provider: `turn-${input.turnId}`,
    baseUrl: `${options.selfUrl()}/s/${encodeURIComponent(input.sessionId)}/p/${encodeURIComponent(provider.id)}/v1`,
    reasoning: input.plan.reasoning, input: input.plan.images ? ['text', 'image'] : ['text'], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    ...(input.plan.thinkingLevelMap ? { thinkingLevelMap: input.plan.thinkingLevelMap } : {}),
    contextWindow: input.plan.contextWindow, maxTokens,
    // pi-ai detects a provider's dialect from its URL, which is Conductor's own here: only OpenAI takes the `developer` role
    // (DeepSeek and the rest refuse it), so the instructions go as `system` everywhere else
    ...(provider.api === 'openai-completions' ? { compat: { supportsDeveloperRole: /(^|\.)openai\.com(\/|$|:)/.test(provider.baseUrl.replace(/^https?:\/\//, '')) } } : {}),
    // The Codex client reads the account from its bearer, so it carries the provider token and authenticates here separately;
    // Google and Anthropic clients send no bearer at all, so they do too.
    headers: { 'x-aistudio-workspace': input.workspaceId, 'x-aistudio-agent-turn': input.turnId, ...(codex || google || anthropic ? { 'x-aistudio-proxy-token': options.token } : {}) },
  }
  const apiKey = () => codex ? options.config()?.providers.find((item) => item.id === provider.id)?.apiKey ?? '' : google || anthropic ? 'relay' : options.token
  const capField = input.plan.thinkingTokens ? options.thinkingCapField?.(provider) ?? null : null
  const model: LoopModel = { entry, streams: streams(), apiKey, label: `${provider.id} / ${input.plan.model}`, provider, ...(options.cancelRequest ? { cancelRequest: options.cancelRequest } : {}), ...(capField ? { extra: { [capField]: input.plan.thinkingTokens } } : {}), ...(input.plan.speed ? { serviceTier: input.plan.speed } : {}) }
  return withSource(model, input.source ?? { kind: 'unlabeled', label: 'Unlabeled · agent model' })
}

function failure(message: AssistantMessage): Error {
  return new Error(message.errorMessage ?? 'The model request failed.')
}

/**
 * One request, no tools: the answer and the thinking behind it (a tool's own question to the turn's model, with
 * pictures: a rating, an attribution). The thinking streams to `onReasoning` as it arrives, so the turn's log shows it live.
 */
export async function completeAnswer(model: LoopModel, input: {
  system: string; user: string; images?: AgentImage[]; signal: AbortSignal; reasoning?: 'low' | 'medium' | 'high'
  onReasoning?(delta: string): void
  onText?(delta: string): void
}): Promise<{ text: string; reasoning: string }> {
  const content = input.images?.length
    ? [{ type: 'text' as const, text: input.user }, ...input.images.map((image): ImageContent => ({ type: 'image', data: image.data, mimeType: image.mimeType }))]
    : input.user
  const context = normalizeContext({ systemPrompt: input.system, messages: [{ role: 'user', content, timestamp: Date.now() }] })
  // a reasoning level goes to the server as reasoning_effort (or Anthropic thinking budget); unset is the model's default
  const stream = model.streams.streamSimple(model.entry, context, requestOptions(model, input.signal, input.reasoning))
  for await (const event of stream) {
    if (input.signal.aborted) break
    if (event.type === 'thinking_delta') input.onReasoning?.(event.delta)
    else if (event.type === 'text_delta') input.onText?.(event.delta)
  }
  const message = await stream.result()
  input.signal.throwIfAborted()
  if (message.stopReason === 'error' || message.stopReason === 'aborted') throw failure(message)
  return {
    text: message.content.flatMap((part) => part.type === 'text' ? [part.text] : []).join('').trim(),
    reasoning: message.content.flatMap((part) => part.type === 'thinking' ? [part.thinking] : []).join('\n').trim(),
  }
}

/** One request, no tools, plain text back (compaction summaries). */
export async function completeText(model: LoopModel, input: { system: string; user: string; images?: AgentImage[]; signal: AbortSignal; reasoning?: 'low' | 'medium' | 'high' }): Promise<string> {
  return (await completeAnswer(model, input)).text
}

const DROPPED_IMAGE = '(This picture was taken out to make room in the context; view the image again to see it.)'

/** How often one turn asks again after an answer with neither words nor a call (thinking that ran out or went in circles). */
const EMPTY_RETRIES = 2
const EMPTY_AGAIN = 'Your last answer said nothing and made no call: its thinking ran out going in circles. Think briefly this time, then act: make the call you need now, or answer in words.'

/** Thinking caught in a loop: one line (its numbering aside, 24 characters or more) four times in its last 3000 characters. */
export function thinkingLoops(reasoning: string): boolean {
  const counts = new Map<string, number>()
  for (const raw of reasoning.slice(-3000).split('\n')) {
    const line = raw.replace(/^\s*(?:\d+[.):]|[-*•])\s*/, '').trim()
    if (line.length < 24) continue
    const count = (counts.get(line) ?? 0) + 1
    if (count >= 4) return true
    counts.set(line, count)
  }
  return false
}

/** Replaces the oldest tool-result picture still shown with a note, in place; false when none is left. */
export function dropOldestImage(messages: Message[]): boolean {
  for (const message of messages) {
    if (message.role !== 'toolResult') continue
    const index = message.content.findIndex((part) => part.type === 'image')
    if (index < 0) continue
    message.content = message.content.map((part, at): TextContent | ImageContent => at === index ? { type: 'text', text: DROPPED_IMAGE } : part)
    return true
  }
  return false
}

/**
 * The live window (plan.limits.window): a refreshed State is added before every request after the first, at the end of the
 * newest message (the tool result just in, never a user message of its own: `attachState`), and the request is trimmed in batches — older assistant thinking dropped, tool results from before the last `fullResults`
 * tool-calling exchanges collapsed to their `brief` (a top-level string in the tool's JSON output) or the first
 * `briefChars` characters of their text, earlier States shortened, exchanges older than `keepExchanges` removed —
 * so between batches the request only grows and a model server's prompt cache covers all but the newest part.
 */
export type WindowOptions = {
  fullResults: number
  briefChars: number
  /** Tool-calling exchanges kept in the request; older ones leave it (dropOldExchanges). Absent or 0: all stay. */
  keepExchanges?: number
  /** How many times in a row a State refresh's `pending` note may keep the loop going after an answer with no tool call. */
  nudges: number
  /** Provider RPC `{ op: 'state' }`: the profile's State re-rendered, and a note to act on while work is still pending. */
  refresh(): Promise<{ state: string; pending: string | null }>
}

/** Drops the thinking of every assistant step but the newest, in place; returns the characters removed (for the context estimate). */
export function dropOldThinking(messages: Message[]): number {
  const assistants = messages.filter((message): message is AssistantMessage => message.role === 'assistant')
  const newest = assistants.at(-1)
  let removed = 0
  for (const message of assistants) {
    if (message === newest) continue
    for (const part of message.content) if (part.type === 'thinking') removed += part.thinking.length
    message.content = message.content.filter((part) => part.type !== 'thinking')
  }
  return removed
}

function briefOf(text: string, max: number): string {
  try {
    const parsed = JSON.parse(text) as unknown
    if (parsed && typeof parsed === 'object' && typeof (parsed as Record<string, unknown>).brief === 'string') return (parsed as Record<string, string>).brief
  } catch { /* not the tool's JSON output */ }
  return text.length > max ? `${text.slice(0, Math.max(0, max - 1))}…` : text
}

/** Where each tool-calling exchange starts: the index of every assistant step that made at least one call. */
const exchangeStarts = (messages: Message[]) => messages.reduce<number[]>((at, message, index) => message.role === 'assistant' && message.content.some((part) => part.type === 'toolCall') ? [...at, index] : at, [])

/**
 * Tool results before the last `fullResults` tool-calling exchanges (an assistant step that made at least one call)
 * collapse to their brief, in place; returns the characters removed (for the context estimate). Collapsed results are
 * added to `collapsed`, so a caller can tell how many exchanges still carry their whole results. Parts in `untouched`
 * (the States riding at the end of results) stay as they are: they retire on their own (`retireStates`).
 */
export function collapseOldResults(messages: Message[], window: Pick<WindowOptions, 'fullResults' | 'briefChars'>, collapsed?: WeakSet<Message>, untouched?: ReadonlySet<TextContent>): number {
  const exchanges = exchangeStarts(messages)
  if (exchanges.length <= window.fullResults) return 0
  const boundary = exchanges[exchanges.length - window.fullResults]
  let removed = 0
  for (let index = 0; index < boundary; index++) {
    const message = messages[index]
    if (message.role !== 'toolResult') continue
    collapsed?.add(message)
    message.content = message.content.map((part): TextContent | ImageContent => {
      if (part.type !== 'text' || untouched?.has(part)) return part
      const brief = briefOf(part.text, window.briefChars)
      removed += Math.max(0, part.text.length - brief.length)
      return { type: 'text', text: brief }
    })
  }
  return removed
}

/** Exchanges whose results are still whole (not collapsed yet). */
function wholeExchanges(messages: Message[], collapsed: WeakSet<Message>): number {
  return exchangeStarts(messages).filter((index) => { const next = messages[index + 1]; return !next || next.role !== 'toolResult' || !collapsed.has(next) }).length
}

const RETIRED_STATE = '\n(An earlier State; the newest one is further down.)'

/** Earlier State refreshes shrink to a one-line note, in place; returns the characters removed (for the context estimate). */
function retireStates(messages: Message[], states: ReadonlySet<TextContent>): number {
  let removed = 0
  for (const message of messages) {
    if (typeof message.content === 'string') continue
    for (const part of message.content) {
      if (part.type !== 'text' || !states.has(part) || part.text === RETIRED_STATE) continue
      removed += Math.max(0, part.text.length - RETIRED_STATE.length)
      part.text = RETIRED_STATE
    }
  }
  return removed
}

/**
 * A refreshed State goes at the end of the newest message: the tool result the model just got (or the user's steering, or a
 * nudge), never a user message of its own. A model reads a user message after its tool call as the user speaking again, and
 * with only a State in it took the request it had just answered for a new one: "another" made another image every step,
 * for good ("The user just said 'another' again").
 */
function attachState(messages: Message[], part: TextContent): void {
  const last = messages.at(-1)
  if (last?.role === 'toolResult') last.content = [...last.content, part]
  else if (last?.role === 'user') last.content = [...(typeof last.content === 'string' ? [{ type: 'text' as const, text: last.content }] : last.content), part]
  else messages.push({ role: 'user', content: [part], timestamp: Date.now() })
}

const omittedNote = (count: number) => `(${count} earlier ${count === 1 ? 'step' : 'steps'} of this request ${count === 1 ? 'was' : 'were'} left out to keep the request small; the State says what they did and where the work stands.)`

/**
 * Exchanges older than the last `keep` (an assistant step, the tool results it got and any note that followed) leave the
 * request, so a loop of any length sends a bounded request; the State refreshed before every request carries what they
 * did. The request itself (the first message) and the messages in `kept` (the user's steering) stay in order; one note
 * after the request counts the steps left out (`omitted` holds it between calls). Returns what was removed, for the
 * context estimate.
 */
export function dropOldExchanges(messages: Message[], keep: number, kept: ReadonlySet<Message>, omitted: { count: number; note: Message | null }): { characters: number; images: number } {
  const removed = { characters: 0, images: 0 }
  if (keep <= 0) return removed
  const exchanges = messages.reduce<number[]>((at, message, index) => message.role === 'assistant' && message.content.some((part) => part.type === 'toolCall') ? [...at, index] : at, [])
  if (exchanges.length <= keep) return removed
  const boundary = exchanges[exchanges.length - keep]
  const stay: Message[] = []
  for (const message of messages.slice(1, boundary)) {
    if (message === omitted.note) continue
    if (kept.has(message)) { stay.push(message); continue }
    if (message.role === 'assistant') omitted.count++
    const parts = typeof message.content === 'string' ? [{ type: 'text' as const, text: message.content }] : message.content
    for (const part of parts) {
      if (part.type === 'image') removed.images++
      else removed.characters += JSON.stringify(part).length
    }
  }
  omitted.note = { role: 'user', content: omittedNote(omitted.count), timestamp: Date.now() }
  messages.splice(0, messages.length, messages[0], omitted.note, ...stay, ...messages.slice(boundary))
  return removed
}

export class ContextFullError extends Error {
  constructor(readonly tokens: number, readonly window: number) {
    super(`The context is full (${tokens} of ${window} tokens). Start fresh or compact the conversation to continue.`)
    this.name = 'ContextFullError'
  }
}

/**
 * Runs the loop until the model answers without calling a tool (and no steering waits), the signal aborts or the context
 * window is full; there is no step limit. Steering (messages the user sends the running turn) is read before each model
 * request and goes in as a user message; one that arrives while the model writes its final answer keeps the loop going. Context is the model server's own count (the last answer's prompt plus output tokens) plus an
 * estimate of the tool results since; before the first answer, `startTokens`. Pictures stay until the next request would
 * not fit, then the oldest tool-result pictures make room (the request's own attachments never leave). Returns the
 * final answer's text.
 */
export async function runLoop(model: LoopModel, input: {
  system: string
  prompt: string
  images?: AgentImage[]
  tools: LoopTool[]
  signal: AbortSignal
  /** The model's context window and the room its answer needs. */
  contextWindow: number
  answerTokens: number
  /** The estimated size of the first request (system, prompt and attached pictures). */
  startTokens: number
  /** Estimates for what tool results add before the model counts them. */
  estimate: { charactersPerToken: number; imageTokens: number }
  /** The context in use as it changes: measured after each answer, estimated as tool results arrive. */
  onContext?(tokens: number): void
  onText(delta: string): void
  onReasoning(delta: string): void
  onStep?(): void
  /** Steering waiting to be read: returns the user messages to add (and marks them read). */
  steering?(): string[]
  /** Whether steering is waiting, without reading it. */
  steered?(): boolean
  /** The live window: refreshed State before every request after the first, in place of a growing chat (absent: no window). */
  window?: WindowOptions
  /**
   * A continued session: the previous turn's messages as they stood when it ended (turns.ts `continuity`). The request goes
   * on from them, so the model keeps the real conversation and its server reads on from its cache; their States are
   * shortened and their thinking dropped first. Trimmed in place like the rest of the request.
   */
  history?: Message[]
  /** How hard each request thinks (sent as its reasoning level); absent: the model's default. */
  reasoning?: AgentEffort
  /** A model request finished: what it wrote besides tool calls. */
  onAnswer?(text: string): void
  /** A tool call the model is writing: its arguments as they stream (`index` the call's place in the answer), `done` once whole. */
  onToolDraft?(draft: { index: number; name: string; delta: string; done: boolean }): void
  onToolStart?(call: { id: string; name: string; arguments: unknown }): void
  onToolEnd?(id: string, result: { text: string; isError?: boolean; images?: AgentImage[] }): void
}): Promise<{ text: string; messages: Message[] }> {
  const tools: Tool[] = input.tools.map((tool) => ({ name: tool.name, description: tool.description, parameters: tool.parameters as unknown as Tool['parameters'] }))
  const byName = new Map(input.tools.map((tool) => [tool.name, tool]))
  const imageBlocks = (images: AgentImage[]): ImageContent[] => images.map((image) => ({ type: 'image', data: image.data, mimeType: image.mimeType }))
  const content = input.images?.length ? [{ type: 'text' as const, text: input.prompt }, ...imageBlocks(input.images)] : input.prompt
  const history = input.history ?? []
  if (history.length) { retireHistoryStates(history); dropOldThinking(history) }
  const messages: Message[] = [...history, { role: 'user', content, timestamp: Date.now() }]
  let used = input.startTokens
  input.onContext?.(used)
  let windowStarted = false
  /** The State refreshes sent so far (the text each rides in): kept in place (the request only grows), shortened in the next batch trim. */
  const states = new Set<TextContent>()
  let nudgesLeft = input.window?.nudges ?? 0
  let emptyLeft = EMPTY_RETRIES
  const askAgain = () => {
    messages.push({ role: 'user', content: EMPTY_AGAIN, timestamp: Date.now() })
    used += Math.ceil(EMPTY_AGAIN.length / input.estimate.charactersPerToken)
    input.onContext?.(used)
  }
  let pendingNote: string | null = null
  /** The user's steering (and subagent notes): kept when old exchanges leave the request. */
  const steered = new Set<Message>()
  const omitted = { count: 0, note: null as Message | null }
  const collapsed = new WeakSet<Message>()
  for (;;) {
    input.signal.throwIfAborted()
    const steering = input.steering?.() ?? []
    if (steering.length) {
      const text = steering.join('\n\n')
      const message: Message = { role: 'user', content: text, timestamp: Date.now() }
      messages.push(message)
      steered.add(message)
      used += Math.ceil(text.length / input.estimate.charactersPerToken)
      input.onContext?.(used)
    }
    if (input.window && windowStarted) {
      // Between trims the request only grows (each step's State is added after the last, earlier ones stay), so a model
      // server resumes from the end of the previous request and reads just what is new; anything changed earlier would have
      // it re-read everything after the change on every step (a switched model's whole guide each time). Trims come in
      // batches, each re-read once: old thinking goes, results before the last `fullResults` exchanges collapse to their
      // brief, earlier States to a one-line note, and exchanges older than `keepExchanges` leave. What leaves comes off the
      // estimate, so a long loop is never stopped as full by text it no longer sends.
      let characters = 0
      let images = 0
      if (wholeExchanges(messages, collapsed) > input.window.fullResults * 2) {
        characters += dropOldThinking(messages) + collapseOldResults(messages, input.window, collapsed, states) + retireStates(messages, states)
      }
      const keep = input.window.keepExchanges ?? 0
      if (keep && exchangeStarts(messages).length > keep + Math.max(1, Math.ceil(keep / 2))) {
        const removed = dropOldExchanges(messages, keep, steered, omitted)
        characters += removed.characters
        images += removed.images
      }
      if (characters || images) {
        used = Math.max(0, used - Math.ceil(characters / input.estimate.charactersPerToken) - images * input.estimate.imageTokens)
        input.onContext?.(used)
      }
      const refreshed = await input.window.refresh()
      pendingNote = refreshed.pending
      if (refreshed.state.trim()) {
        const part: TextContent = { type: 'text', text: `\n<state>${refreshed.state}</state>` }
        states.add(part)
        attachState(messages, part)
        used += Math.ceil(part.text.length / input.estimate.charactersPerToken)
        input.onContext?.(used)
      }
    }
    windowStarted = true
    input.onStep?.()
    while (used + input.answerTokens > input.contextWindow) {
      if (!dropOldestImage(messages)) throw new ContextFullError(used, input.contextWindow)
      used -= input.estimate.imageTokens
      input.onContext?.(used)
    }
    const context = normalizeContext({ systemPrompt: input.system, messages, ...(tools.length ? { tools } : {}) })
    // a step of its own, so thinking caught in a loop is cut short without ending the turn
    const step = new AbortController()
    const endStep = () => step.abort(input.signal.reason)
    input.signal.addEventListener('abort', endStep, { once: true })
    let thinking = ''
    let checkedAt = 0
    let looped = false
    const stream = model.streams.streamSimple(model.entry, context, requestOptions(model, step.signal, input.reasoning))
    for await (const event of stream) {
      if (input.signal.aborted || looped) break
      if (event.type === 'text_delta') input.onText(event.delta)
      else if (event.type === 'thinking_delta') {
        input.onReasoning(event.delta)
        thinking += event.delta
        if (thinking.length - checkedAt >= 1000) {
          checkedAt = thinking.length
          if (thinkingLoops(thinking)) { looped = true; step.abort() }
        }
      } else if (event.type === 'toolcall_start' || event.type === 'toolcall_delta' || event.type === 'toolcall_end') {
        const part = event.type === 'toolcall_end' ? event.toolCall : event.partial.content[event.contentIndex]
        const name = part && part.type === 'toolCall' ? part.name ?? '' : ''
        input.onToolDraft?.({ index: event.contentIndex, name, delta: event.type === 'toolcall_delta' ? event.delta : '', done: event.type === 'toolcall_end' })
      }
    }
    const message = await stream.result()
    input.signal.removeEventListener('abort', endStep)
    input.signal.throwIfAborted()
    if (looped) {
      // the answer so far is only that loop: it is left out, and the model is asked again to act
      if (emptyLeft-- > 0) { askAgain(); continue }
      return { text: '', messages }
    }
    if (message.stopReason === 'error' || message.stopReason === 'aborted') throw failure(message)
    messages.push(message)
    // the server's count of this request and its answer; a server that reports no usage keeps the running estimate
    const counted = message.usage?.totalTokens ?? 0
    used = counted > 0 ? counted : used + Math.ceil(JSON.stringify(message.content).length / input.estimate.charactersPerToken)
    input.onContext?.(used)
    let calls = message.content.filter((part): part is ToolCall => part.type === 'toolCall')
    if (!calls.length) {
      // a call written in the reasoning instead of made: made now, and kept on the message so its result pairs with it
      const reasoning = message.content.flatMap((part) => part.type === 'thinking' ? [part.thinking] : []).join('\n')
      calls = toolCallsInReasoning(reasoning, (name) => byName.has(name)).map((call) => ({ type: 'toolCall' as const, id: `reasoned-${crypto.randomUUID()}`, name: call.name, arguments: call.arguments as ToolCall['arguments'] }))
      message.content.push(...calls)
    }
    const text = message.content.flatMap((part) => part.type === 'text' ? [part.text] : []).join('').trim()
    input.onAnswer?.(text)
    if (!calls.length) {
      if (input.steered?.()) continue
      if (!text && emptyLeft-- > 0) {
        // neither words nor a call (its thinking ran out): left out, and the model is asked again to act
        messages.pop()
        askAgain()
        continue
      }
      if (input.window && pendingNote && nudgesLeft > 0) {
        nudgesLeft--
        const note = pendingNote
        pendingNote = null
        messages.push({ role: 'user', content: note, timestamp: Date.now() })
        used += Math.ceil(note.length / input.estimate.charactersPerToken)
        input.onContext?.(used)
        continue
      }
      return { text, messages }
    }
    nudgesLeft = input.window?.nudges ?? 0
    emptyLeft = EMPTY_RETRIES
    for (const call of calls) {
      const tool = byName.get(call.name)
      const args = tool ? repairArguments(call.arguments, tool.parameters) : call.arguments
      input.onToolStart?.({ id: call.id, name: call.name, arguments: args })
      let result: { text: string; isError?: boolean; images?: AgentImage[] }
      if (!tool) result = { text: `There is no tool named "${call.name}".`, isError: true }
      else {
        try { result = await tool.run(call.id, args) } catch (error) {
          input.signal.throwIfAborted()
          result = { text: error instanceof Error ? error.message : String(error), isError: true }
        }
      }
      input.signal.throwIfAborted()
      input.onToolEnd?.(call.id, result)
      // pi-ai's openai-completions adapter moves tool-result images into a follow-up user message for chat-completions models; responses APIs handle their own.
      const resultContent = [{ type: 'text' as const, text: result.text }, ...imageBlocks(result.images ?? [])]
      messages.push({ role: 'toolResult', toolCallId: call.id, toolName: call.name, content: resultContent, isError: Boolean(result.isError), timestamp: Date.now() })
      used += Math.ceil(result.text.length / input.estimate.charactersPerToken) + (result.images?.length ?? 0) * input.estimate.imageTokens
      input.onContext?.(used)
    }
  }
}
