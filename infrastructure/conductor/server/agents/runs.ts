import type { JsonValue } from '@flue/runtime'
import type { BrowserServiceConfig, ProxyConfig } from '../types.ts'

/**
 * What one proxy-side agent run hands its Flue agent and toolsets. The host
 * (./host.ts) builds it and registers it under the run id; the agent component
 * (e.g. ./research.ts) looks it up while it renders and lets each of the run's
 * toolsets register its tools, each wrapped in `once`.
 */
export type ToolResult = { output: JsonValue }

export type RunContext = {
  runId: string
  agent: string
  /** The app session the run works for; its model calls queue under it. */
  sessionId: string
  signal: AbortSignal
  /** null when the app has no browser service set up. */
  browser: BrowserServiceConfig | null
  policy: ProxyConfig['policy']
  toolAvailability: ProxyConfig['toolsets']
  /** What the run is doing, shown with it in the AI queue (null clears it). */
  setActivity(text: string | null): void
  /** Runs once when the run ends (done, failed or cancelled), e.g. to close a browser session. */
  onFinish(cleanup: () => Promise<void> | void): void
  /** Results by tool call id: Flue may run a call's handler again, the work happens once. */
  calls: Map<string, ToolResult>
  toolCalls: number
}

/**
 * A group of tools any proxy-side agent can be given (ProxyAgentConfig.toolsets,
 * from Settings › Agents › Proxy agent). `register` runs inside the agent's
 * render and declares its tools with useTool; `instructions` join the agent's own.
 */
export type ProxyToolset = {
  id: string
  /** Whether it can work in this run at all (e.g. the browser needs the browser service). */
  available?: (context: RunContext) => boolean
  instructions: (context: RunContext) => string
  register: (context: RunContext) => void
}

export type ActiveRun = RunContext & { toolsets: ProxyToolset[] }

/** Runs in progress, by run id (the Flue agent instance id). */
export const activeRuns = new Map<string, ActiveRun>()


/** Do a tool call's work once per call id, within the run's tool budget. */
export async function once(context: RunContext, toolCallId: string, run: () => Promise<ToolResult>): Promise<ToolResult> {
  context.signal.throwIfAborted()
  const recorded = context.calls.get(toolCallId)
  if (recorded) return recorded
  if (++context.toolCalls > context.policy.agents.toolCallsPerRun) return { output: { ok: false, error: context.policy.agents.toolBudgetMessage.replaceAll('{{limit}}', String(context.policy.agents.toolCallsPerRun)) } }
  const result = await run()
  context.calls.set(toolCallId, result)
  return result
}
