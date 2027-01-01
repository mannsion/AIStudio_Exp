import { HttpError } from '../../http/mod.ts'
import type { AssistantConfig } from './config.ts'

/** The OpenAI-compatible chat-completions shapes we use (DeepSeek and others follow the same wire format). */
export type ToolSchema = {
  type: 'function'
  function: { name: string; description: string; parameters: Record<string, unknown> }
}

export type ChatMessage =
  | { role: 'system'; content: string }
  | { role: 'user'; content: string }
  | { role: 'assistant'; content: string | null; tool_calls?: ToolCall[] }
  | { role: 'tool'; tool_call_id: string; content: string }

export type ToolCall = { id: string; type: 'function'; function: { name: string; arguments: string } }

export type ChatCompletion = {
  choices: Array<{
    message: { role: 'assistant'; content: string | null; tool_calls?: ToolCall[] }
    finish_reason: string
  }>
}

export type AssistantClient = {
  chat(messages: ChatMessage[], tools: ToolSchema[], signal?: AbortSignal): Promise<ChatCompletion>
}

const RETRYABLE_STATUS = new Set([408, 425, 429, 500, 502, 503, 504])
const MAX_RETRIES = 3
const MAX_BACKOFF_MS = 10_000

function backoffDelay(attempt: number): number {
  const base = Math.min(MAX_BACKOFF_MS, 250 * 2 ** attempt)
  return Math.floor(base / 2 + Math.random() * (base / 2))
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

type ResponsesItem = { type?: string; role?: string; content?: Array<{ type?: string; text?: string; refusal?: string }>; call_id?: string; name?: string; arguments?: string }

/** The chat transcript as Responses API input: the system prompt becomes `instructions`; tool calls and results become `function_call` / `function_call_output` items. */
function responsesInput(messages: ChatMessage[]): { instructions: string; input: unknown[] } {
  const instructions: string[] = []
  const input: unknown[] = []
  messages.forEach((message, index) => {
    if (message.role === 'system') instructions.push(message.content)
    else if (message.role === 'user') input.push({ role: 'user', content: [{ type: 'input_text', text: message.content }] })
    else if (message.role === 'tool') input.push({ type: 'function_call_output', call_id: message.tool_call_id, output: message.content })
    else {
      if (message.content) {
        input.push({ type: 'message', role: 'assistant', status: 'completed', id: `msg_${index}`, content: [{ type: 'output_text', text: message.content, annotations: [] }] })
      }
      for (const call of message.tool_calls ?? []) input.push({ type: 'function_call', call_id: call.id, name: call.function.name, arguments: call.function.arguments })
    }
  })
  return { instructions: instructions.join('\n\n'), input }
}

/** The ChatGPT account id inside a Codex access token (`https://api.openai.com/auth`.`chatgpt_account_id`). */
function accountIdOf(token: string): string {
  try {
    const payload = JSON.parse(atob(token.split('.')[1].replace(/-/g, '+').replace(/_/g, '/')))
    const id = payload?.['https://api.openai.com/auth']?.chatgpt_account_id
    if (typeof id === 'string' && id) return id
  } catch { /* fall through */ }
  throw new Error('The ChatGPT sign-in token carries no account id; sign in again.')
}

/** Reads a Codex server-sent-event stream into the one chat completion it describes (text and tool calls); an error event throws. */
function completionOfStream(text: string): ChatCompletion {
  const items: ResponsesItem[] = []
  let completed: ResponsesItem[] | null = null
  let incomplete = false
  for (const block of text.split(/\r?\n\r?\n/)) {
    const data = block.split(/\r?\n/).filter((line) => line.startsWith('data:')).map((line) => line.slice(5).trimStart()).join('\n')
    if (!data || data === '[DONE]') continue
    let event: { type?: string; item?: ResponsesItem; message?: string; response?: { output?: ResponsesItem[]; error?: { message?: string } } }
    try {
      event = JSON.parse(data)
    } catch {
      continue
    }
    if (event.type === 'response.output_item.done' && event.item) items.push(event.item)
    else if (event.type === 'response.completed' || event.type === 'response.incomplete') {
      completed = event.response?.output ?? null
      incomplete = event.type === 'response.incomplete'
    } else if (event.type === 'error' || event.type === 'response.failed') {
      throw new Error(event.message ?? event.response?.error?.message ?? 'The Codex API reported an error.')
    }
  }
  const output = items.length > 0 ? items : completed ?? []
  const content = output.filter((item) => item.type === 'message').flatMap((item) => item.content ?? []).map((part) => part.text ?? part.refusal ?? '').join('')
  const tool_calls: ToolCall[] = output.filter((item) => item.type === 'function_call' && item.call_id && item.name)
    .map((item) => ({ id: item.call_id!, type: 'function', function: { name: item.name!, arguments: item.arguments || '{}' } }))
  return {
    choices: [{
      message: { role: 'assistant', content: content || null, ...(tool_calls.length > 0 ? { tool_calls } : {}) },
      finish_reason: tool_calls.length > 0 ? 'tool_calls' : incomplete ? 'length' : 'stop',
    }],
  }
}

/**
 * A minimal OpenAI-compatible chat-completions client with tool calling, bound to one base URL's
 * origin: the API key is attached only to requests whose origin equals the configured base URL,
 * never sent elsewhere. Retries on 429/5xx with backoff. Takes a `fetch` implementation so tests
 * run against a local fixture server with no real network.
 */
export function createAssistantClient(config: AssistantConfig, fetchImpl: typeof fetch = fetch, timeoutMs = 60_000): AssistantClient {
  const base = new URL(config.baseUrl.endsWith('/') ? config.baseUrl : `${config.baseUrl}/`)
  const codex = config.wire === 'codex'
  const url = new URL(codex ? 'codex/responses' : 'chat/completions', base)

  async function chat(messages: ChatMessage[], tools: ToolSchema[], signal?: AbortSignal): Promise<ChatCompletion> {
    const headers = new Headers({ 'content-type': 'application/json' })
    if (config.apiKey && url.origin === base.origin) headers.set('authorization', `Bearer ${config.apiKey}`)
    let payload: Record<string, unknown>
    if (codex) {
      // the ChatGPT account's Codex Responses API, as pi-ai's `openai-codex-responses` speaks it (SSE, no stored responses)
      headers.set('chatgpt-account-id', config.accountId ?? accountIdOf(config.apiKey))
      headers.set('openai-beta', 'responses=experimental')
      headers.set('originator', 'weightroom')
      headers.set('accept', 'text/event-stream')
      const { instructions, input } = responsesInput(messages)
      payload = {
        model: config.model, store: false, stream: true, instructions: instructions || 'You are a helpful assistant.', input,
        text: { verbosity: 'low' }, tool_choice: 'auto', parallel_tool_calls: true,
        ...(tools.length > 0 ? { tools: tools.map((tool) => ({ type: 'function', name: tool.function.name, description: tool.function.description, parameters: tool.function.parameters, strict: null })) } : {}),
      }
    } else {
      payload = { model: config.model, messages, tools: tools.length > 0 ? tools : undefined, tool_choice: tools.length > 0 ? 'auto' : undefined }
    }
    const body = JSON.stringify(payload)

    let lastError: unknown
    for (let attempt = 0; attempt <= MAX_RETRIES; attempt++) {
      const timeout = AbortSignal.timeout(timeoutMs)
      const combined = signal ? AbortSignal.any([signal, timeout]) : timeout
      try {
        const response = await fetchImpl(url.toString(), { method: 'POST', headers, body, signal: combined })
        if (RETRYABLE_STATUS.has(response.status) && attempt < MAX_RETRIES) {
          await response.body?.cancel().catch(() => {})
          await sleep(backoffDelay(attempt))
          continue
        }
        if (!response.ok) {
          const text = await response.text().catch(() => '')
          throw new HttpError(response.status, url.toString(), text.slice(0, 500))
        }
        return codex ? completionOfStream(await response.text()) : (await response.json()) as ChatCompletion
      } catch (error) {
        lastError = error
        if (signal?.aborted) throw error
        if (attempt < MAX_RETRIES && error instanceof TypeError) {
          await sleep(backoffDelay(attempt))
          continue
        }
        throw error
      }
    }
    throw lastError
  }

  return { chat }
}
