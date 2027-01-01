import type { AgentMemory, AgentMessage } from './types'
import type { AppPolicies } from '../policies/schema'

/** Rough token count for English prompt text (about four characters per token). */
export function estimateTokens(text: string, policy: AppPolicies['agents']): number {
  return Math.ceil(text.length / policy.charactersPerToken)
}

/** Conversation kept verbatim before older messages are compacted into the summary: most of the model's context (it runs locally, so length costs nothing but its own window). */
export function conversationBudget(contextWindow: number, policy: AppPolicies['agents']): number {
  return Math.round(Math.max(policy.conversationMinTokens, contextWindow * policy.conversationContextFraction))
}

/** The messages the summary does not cover yet, oldest first. */
export function unsummarized(messages: AgentMessage[], memory: AgentMemory): AgentMessage[] {
  if (!memory.through) return messages
  const index = messages.findIndex((message) => message.id === memory.through)
  return index >= 0 ? messages.slice(index + 1) : messages
}

export function messageLine(message: AgentMessage): string {
  const attached = message.attachments?.length
    ? ` [attached ${message.attachments.map((item) => `scratch image ${item.imageId} (session ${item.sessionId})`).join(', ')}]`
    : ''
  return `${message.role === 'user' && message.from ? message.from : message.role}: ${message.content}${attached}${message.status === 'failed' ? ' (this request failed and was not carried out)' : ''}`
}

export function emptyMemory(): AgentMemory {
  return { summary: '', through: null, compactedAt: null }
}
