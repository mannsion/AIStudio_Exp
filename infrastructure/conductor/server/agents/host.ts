import { init, setProvider } from '@flue/runtime'
import { start, type Flue } from '@flue/runtime/node'
import { createProvider, type Api, type Model, type ProviderStreams } from '@earendil-works/pi-ai'
// Bun's type checker does not resolve pi-ai's wildcard `./api/*` export types (the runtime does); typed below.
// @ts-ignore: see above
import { openAICompletionsApi as completions } from '@earendil-works/pi-ai/api/openai-completions.lazy'
// @ts-ignore: see above
import { openAIResponsesApi as responses } from '@earendil-works/pi-ai/api/openai-responses.lazy'
// @ts-ignore: see above
import { openAICodexResponsesApi as codexResponses } from '@earendil-works/pi-ai/api/openai-codex-responses.lazy'
// @ts-ignore: see above
import { anthropicMessagesApi as anthropic } from '@earendil-works/pi-ai/api/anthropic-messages.lazy'
// @ts-ignore: see above
import { googleGenerativeAIApi as google } from '@earendil-works/pi-ai/api/google-generative-ai.lazy'
import type { AgentHost } from '../queue.ts'
import type { AgentRunRequest, AgentRunResult, ProxyAgentRun, ProxyConfig } from '../types.ts'
import { ConductorAgent, agentInstructions } from './conductor-agent.ts'
import { googleStreams } from './loop.ts'
import { activeRuns, type RunContext } from './runs.ts'
import { PROXY_TOOLSETS } from './toolsets/index.ts'

/**
 * Proxy-side agents: Flue agents that run inside the AI proxy, so their tools
 * can do server-side work (research, provider features) for the app's agents.
 * A run's model calls go back through this proxy's own HTTP routes on behalf
 * of the caller's session, so they queue in the same lanes and show in the AI
 * queue as that session's requests (origin: agent). Runs live in memory.
 */
const openAICompletionsApi = completions as () => ProviderStreams
const openAIResponsesApi = responses as () => ProviderStreams
const openAICodexResponsesApi = codexResponses as () => ProviderStreams
const anthropicMessagesApi = anthropic as () => ProviderStreams
const googleGenerativeAIApi = () => googleStreams((google as () => ProviderStreams)())

export class AgentRunError extends Error {
  constructor(readonly status: number, message: string) {
    super(message)
    this.name = 'AgentRunError'
  }
}

export function createAgentHost(options: { selfUrl: () => string; token: string; config: () => ProxyConfig | null }): AgentHost & { stop(): Promise<void> } {
  const runs = new Map<string, ProxyAgentRun & { controller: AbortController }>()
  const listeners = new Set<() => void>()
  let runtime: Promise<Flue> | null = null
  const changed = () => { for (const listener of listeners) listener() }

  function ensureRuntime(): Promise<Flue> {
    runtime ??= start({ agents: [ConductorAgent], providers: [] }).catch((error) => {
      runtime = null
      throw error
    })
    return runtime
  }

  function prune() {
    const finished = [...runs.values()].filter((run) => run.state !== 'running').sort((a, b) => (b.finishedAt ?? 0) - (a.finishedAt ?? 0))
    for (const run of finished.slice(options.config()?.policy.agents.maxFinished ?? finished.length)) runs.delete(run.id)
  }

  return {
    async run(name: string, request: AgentRunRequest, signal: AbortSignal): Promise<AgentRunResult> {
      const config = options.config()
      if (!config) throw new AgentRunError(503, 'The AI proxy has no settings yet.')
      const settings = config.agents[name]
      if (!settings || !config.policy.agents.definitions[name]) throw new AgentRunError(404, `No Conductor agent named "${name}".`)
      const model = request.model ?? settings?.model ?? null
      if (!model) throw new AgentRunError(400, `Choose a model for the ${name} agent.`)
      const provider = config.providers.find((item) => item.id === model.provider)
      if (!provider) throw new AgentRunError(404, `Unknown provider "${model.provider}".`)
      if (!provider.enabled) throw new AgentRunError(403, `${provider.label} is turned off.`)

      const runId = crypto.randomUUID()
      const record = {
        id: runId, agent: name, sessionId: request.sessionId, model: `${model.provider}/${model.model}`, state: 'running' as ProxyAgentRun['state'],
        activity: null as string | null, startedAt: Date.now(), finishedAt: null as number | null, error: null as string | null, controller: new AbortController(),
      }
      runs.set(runId, record)
      changed()
      const finishers: (() => Promise<void> | void)[] = []
      const context: RunContext = {
        runId, agent: name, sessionId: request.sessionId, signal: record.controller.signal, browser: config.browser,
        policy: config.policy, toolAvailability: config.toolsets,
        setActivity: (text) => {
          if (record.state !== 'running' || record.activity === text) return
          record.activity = text
          changed()
        },
        onFinish: (cleanup) => { finishers.push(cleanup) },
        calls: new Map(), toolCalls: 0,
      }
      const wanted = new Set(settings?.toolsets ?? [])
      const toolsets = [...wanted].filter((id) => config.toolsets[id]).map((id) => PROXY_TOOLSETS[id])
        .filter((toolset) => toolset && (toolset.available?.(context) ?? true))
      activeRuns.set(runId, Object.assign(context, { toolsets }))
      const abort = () => record.controller.abort(new Error('Cancelled.'))
      signal.addEventListener('abort', abort, { once: true })
      try {
        await ensureRuntime()
        // One provider per run: its requests carry the run id, so the queue shows them as this agent's.
        const providerId = `run-${runId}`
        const codex = provider.api === 'openai-codex-responses'
        // Google and Anthropic clients send non-bearer credential headers, which the relay replaces: a placeholder, never the token
        const googleApi = provider.api === 'google-generative-ai'
        const anthropicApi = provider.api === 'anthropic-messages'
        const contextWindow = request.model?.contextWindow ?? config.policy.agents.fallbackContextWindow
        const maxTokens = request.model?.maxOutput ?? (anthropicApi ? Math.min(32768, Math.max(4096, Math.floor(contextWindow / 4))) : 0)
        const entryModel: Model<Api> = {
          id: model.model, name: model.model, api: provider.api, provider: providerId,
          baseUrl: `${options.selfUrl()}/s/${encodeURIComponent(request.sessionId)}/p/${encodeURIComponent(provider.id)}/v1`,
          reasoning: false, input: ['text'], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
          contextWindow, maxTokens,
          // The Codex client (ChatGPT sign-in) reads the account from its bearer, so it gets the provider's own
          // token and authenticates here with x-aistudio-proxy-token; the relay replaces the bearer upstream anyway.
          headers: { 'x-aistudio-agent-run': runId, 'x-aistudio-agent': name, ...(codex || googleApi || anthropicApi ? { 'x-aistudio-proxy-token': options.token } : {}) },
        }
        setProvider(createProvider<Api>({
          id: providerId,
          auth: { apiKey: { name: 'AI proxy', resolve: async () => ({ auth: { apiKey: codex ? options.config()?.providers.find((item) => item.id === provider.id)?.apiKey ?? '' : googleApi || anthropicApi ? 'relay' : options.token } }) } },
          models: [entryModel],
          api: { 'openai-completions': openAICompletionsApi(), 'openai-responses': openAIResponsesApi(), 'openai-codex-responses': openAICodexResponsesApi(), 'anthropic-messages': anthropicMessagesApi(), 'google-generative-ai': googleGenerativeAIApi() },
        }))
        const handle = init(ConductorAgent, { id: runId, uid: null })
        const onCancel = () => { void handle.abort().catch(() => {}) }
        record.controller.signal.addEventListener('abort', onCancel, { once: true })
        ConductorAgent.durability = { maxAttempts: config.policy.agents.maxAttempts, timeoutMs: config.policy.agents.timeoutMs }
        const receipt = await handle.dispatch({
          message: request.message, idempotencyKey: runId,
          initialData: { model: `${providerId}/${model.model}`, instructions: agentInstructions(request.context, toolsets, context), compaction: config.policy.agents.compaction },
        })
        const reply = await handle.read(receipt, { signal: record.controller.signal })
        record.controller.signal.throwIfAborted()
        const text = reply.text.trim()
        if (!text) throw new Error('The model returned no answer.')
        record.state = 'done'
        return { runId, text, model: record.model }
      } catch (error) {
        record.state = record.controller.signal.aborted ? 'cancelled' : 'failed'
        record.error = record.controller.signal.aborted ? null : error instanceof Error ? error.message : String(error)
        if (record.controller.signal.aborted) throw new AgentRunError(409, 'The run was cancelled.')
        throw error
      } finally {
        signal.removeEventListener('abort', abort)
        activeRuns.delete(runId)
        for (const cleanup of finishers) await Promise.resolve().then(cleanup).catch(() => {})
        record.activity = null
        record.finishedAt = Date.now()
        prune()
        changed()
      }
    },
    list(): ProxyAgentRun[] {
      return [...runs.values()].map(({ controller: _controller, ...run }) => ({ ...run }))
        .sort((a, b) => (a.state === 'running' ? 0 : 1) - (b.state === 'running' ? 0 : 1) || b.startedAt - a.startedAt)
    },
    cancelSession(sessionId: string): number {
      let cancelled = 0
      for (const run of runs.values()) {
        if (run.sessionId !== sessionId || run.state !== 'running') continue
        run.controller.abort(new Error('Cancelled.'))
        cancelled++
      }
      return cancelled
    },
    onChange(listener: () => void) {
      listeners.add(listener)
      return () => { listeners.delete(listener) }
    },
    /** Stop the agents' Flue runtime (tests and shutdown); the next run starts it again. */
    async stop() {
      const current = runtime
      runtime = null
      if (current) await (await current).stop()
    },
  }
}
