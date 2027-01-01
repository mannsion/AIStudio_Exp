import type {
  AgentActivity, AgentAskReasoning, AgentSource, AgentCompactRequest, AgentImage, AgentModelAsk, AgentSessionView, AgentTurnSubmit,
} from '../../../../../infrastructure/conductor/contracts/agents'
import { aiProxyConfig } from '../ai-proxy/client'
import type { LocalServiceConfig } from '../services/local-service'

/**
 * The app's side of Conductor's agent-turn routes (infrastructure/conductor/contracts/agents.ts): submit,
 * stop, live session state, compaction, live tool activity and steering a running turn. Conductor runs the turns; the app owns the
 * conversation in the workspace and the workspace tools behind its tool provider endpoint.
 */
export type AgentTurnClient = {
  submit(input: AgentTurnSubmit): Promise<AgentSessionView>
  sessions(workspaceId: string): Promise<AgentSessionView[]>
  cancelSession(workspaceId: string, sessionId: string): Promise<AgentSessionView | null>
  cancelTurn(workspaceId: string, turnId: string): Promise<AgentSessionView | null>
  compact(input: AgentCompactRequest): Promise<boolean>
  activity(workspaceId: string, turnId: string, activity: AgentActivity[]): Promise<void>
  steer(workspaceId: string, turnId: string, text: string): Promise<void>
  /** A tool's one-off question to the running turn's model (with pictures for a model that takes them). */
  ask(workspaceId: string, turnId: string, question: { system: string; prompt: string; images?: AgentImage[]; reasoning?: AgentAskReasoning; label?: string; source?: AgentSource }): Promise<string>
  /** A one-off question to a named provider and model with no turn (the picture judge); stopped by `signal`. */
  askModel(input: AgentModelAsk, signal?: AbortSignal): Promise<string>
}

export class AgentTurnRequestError extends Error {
  constructor(readonly status: number, message: string) {
    super(message)
    this.name = 'AgentTurnRequestError'
  }
}

export function createAgentTurnClient(config: () => LocalServiceConfig = aiProxyConfig, timeoutMs = 30_000): AgentTurnClient {
  async function call<T>(path: string, init: { method?: string; body?: unknown; timeoutMs?: number; signal?: AbortSignal } = {}): Promise<T> {
    const { baseUrl, token } = config()
    if (!token) throw new AgentTurnRequestError(503, 'Conductor has not been started yet.')
    let response: Response
    try {
      response = await fetch(`${baseUrl}${path}`, {
        method: init.method ?? 'GET', signal: init.signal ? AbortSignal.any([init.signal, AbortSignal.timeout(init.timeoutMs ?? timeoutMs)]) : AbortSignal.timeout(init.timeoutMs ?? timeoutMs),
        headers: { authorization: `Bearer ${token}`, ...(init.body === undefined ? {} : { 'content-type': 'application/json' }) },
        body: init.body === undefined ? undefined : JSON.stringify(init.body),
      })
    } catch (error) {
      if (init.signal?.aborted) throw error
      throw new AgentTurnRequestError(503, 'Conductor is not reachable, so the agent cannot run. Check Settings › Setup and services.')
    }
    const body = await response.json().catch(() => null) as { error?: { message?: string } } | null
    if (!response.ok) throw new AgentTurnRequestError(response.status, body?.error?.message ?? `Conductor refused the agent request (${response.status}).`)
    return body as T
  }
  const workspace = (id: string) => encodeURIComponent(id)
  return {
    submit: (input) => call('/agents/turns', { method: 'POST', body: input }),
    sessions: (workspaceId) => call(`/agents/sessions?workspace=${workspace(workspaceId)}`),
    // Stopping waits for the stopped turn to report its outcome, which an image run's cancel can delay.
    cancelSession: (workspaceId, sessionId) => call(`/agents/sessions/${encodeURIComponent(sessionId)}/cancel`, { method: 'POST', body: { workspaceId }, timeoutMs: timeoutMs * 4 }),
    cancelTurn: (workspaceId, turnId) => call(`/agents/turns/${encodeURIComponent(turnId)}/cancel`, { method: 'POST', body: { workspaceId }, timeoutMs: timeoutMs * 4 }),
    compact: async (input) => (await call<{ compacted: boolean }>('/agents/compact', { method: 'POST', body: input, timeoutMs: timeoutMs * 20 })).compacted,
    activity: async (workspaceId, turnId, activity) => { await call(`/agents/turns/${encodeURIComponent(turnId)}/activity`, { method: 'POST', body: { workspaceId, activity } }) },
    // A local model can take minutes to look at a picture and answer.
    ask: async (workspaceId, turnId, question) => (await call<{ text: string }>(`/agents/turns/${encodeURIComponent(turnId)}/ask`, { method: 'POST', body: { workspaceId, ...question }, timeoutMs: timeoutMs * 20 })).text,
    askModel: async (input, signal) => (await call<{ text: string }>('/agents/ask', { method: 'POST', body: input, timeoutMs: timeoutMs * 20, signal })).text,
    steer: async (workspaceId, turnId, text) => { await call(`/agents/turns/${encodeURIComponent(turnId)}/steer`, { method: 'POST', body: { workspaceId, text } }) },
  }
}
