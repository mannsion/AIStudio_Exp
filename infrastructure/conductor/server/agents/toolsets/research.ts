import { PLUGIN_CONTRACT_VERSION, type AgentPlugin } from '../../../contracts/plugins.ts'
import type { JsonValue } from '../../../contracts/agents.ts'

/**
 * Research as an AI-only toolset of AIStudio agent turns: `ask_research` hands a question to the configured
 * research agent (server/agents/host.ts) on its own model, under the turn's session and cancellation, so its
 * model calls queue in the same lanes. Its words (description, rules) come from the workspace's agent docs
 * (`toolsets/research`) with the turn plan; the code owns only the executable and the input schema.
 */
const MAX_QUESTION = 8000
const MAX_BACKGROUND = 16000

export const researchAgentPlugin: AgentPlugin = {
  contractVersion: PLUGIN_CONTRACT_VERSION, id: 'aistudio-research', version: '1.0.0', kind: 'agent',
  capabilities: {
    toolsets: [{
      id: 'research',
      tools: [{
        name: 'ask_research',
        parameters: {
          type: 'object', additionalProperties: false, required: ['question'],
          properties: { question: { type: 'string', minLength: 1, maxLength: MAX_QUESTION }, background: { type: 'string', maxLength: MAX_BACKGROUND } },
        },
        async run(context, input): Promise<JsonValue> {
          const data = (input && typeof input === 'object' && !Array.isArray(input) ? input : {}) as { question?: unknown; background?: unknown }
          if (typeof data.question !== 'string' || !data.question.trim()) return { ok: false, error: 'question must contain text.' }
          const question = data.question.slice(0, MAX_QUESTION)
          const activity = context.record({ kind: 'research', label: 'Asked the research agent', status: 'running', detail: question.slice(0, 200), imageId: null })
          try {
            const result = await context.runAgent('research', { message: question, ...(typeof data.background === 'string' && data.background ? { context: data.background.slice(0, MAX_BACKGROUND) } : {}) })
            context.update(activity, { status: 'done' })
            return { answer: result.text, model: result.model }
          } catch (error) {
            context.update(activity, { status: context.signal.aborted ? 'cancelled' : 'failed', detail: error instanceof Error ? error.message : String(error) })
            context.signal.throwIfAborted()
            return { ok: false, error: error instanceof Error ? error.message : String(error) }
          }
        },
      }],
    }],
  },
}
