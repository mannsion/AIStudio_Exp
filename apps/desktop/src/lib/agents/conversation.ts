import * as v from 'valibot'
import type { AgentConversation, AgentMemory, AgentMessage, AgentTraceEntry, AgentTurnRecord } from './types'
import { agentIdSchema } from './validation'
import { emptyMemory } from './context'

/**
 * How an agent document's conversation changes, as pure functions. Stores
 * (hero-store, image session-store) apply them inside their write queue and
 * save the result, so every document follows the same rules.
 */

export function appendMessages<T extends AgentConversation>(doc: T, messages: AgentMessage[], limit: number, full: string): T {
  const known = new Set(doc.messages.map((message) => message.id))
  const added = messages.filter((message) => !known.has(message.id))
  if (doc.messages.length + added.length > limit) throw new Error(full)
  return { ...doc, messages: [...doc.messages, ...added] }
}

/**
 * Record how a request ended: its status, error and what the agent did. With `traceBudget`, the conversation's saved
 * turn logs are kept within it (trimSavedTraces), the finished request's own log first to stay whole.
 */
export function finishMessage<T extends AgentConversation>(doc: T, messageId: string, outcome: { status: 'done' | 'failed'; error: string | null; turn?: AgentTurnRecord }, traceBudget?: number): T {
  if (!doc.messages.some((message) => message.id === messageId)) return doc
  const finished = { ...doc, messages: doc.messages.map((message) => message.id === messageId ? { ...message, ...outcome } : message) }
  return traceBudget === undefined ? finished : trimSavedTraces(finished, traceBudget, messageId)
}

/** Characters a saved turn log takes: its entries and the turn-level reasoning older logs kept. */
const savedTraceSize = (turn: AgentTurnRecord | undefined) => turn ? (turn.trace ? JSON.stringify(turn.trace).length : 0) + (turn.reasoning?.length ?? 0) : 0

/** Texts a lightened log keeps of each entry: enough for its one-line summary; the thinking goes. */
const LIGHT_CHARS = 400
const clip = (text: string) => text.length > LIGHT_CHARS ? `${text.slice(0, LIGHT_CHARS - 1)}…` : text

function lighten(entry: AgentTraceEntry): AgentTraceEntry {
  switch (entry.kind) {
    case 'model': return { ...entry, text: clip(entry.text), ...(entry.reasoning !== undefined ? { reasoning: '' } : {}) }
    case 'tool': return { ...entry, input: clip(entry.input), output: entry.output === null ? null : clip(entry.output) }
    case 'ask': return { ...entry, text: clip(entry.text), reasoning: '' }
    case 'task': return { ...entry, report: entry.report === null ? null : clip(entry.report) }
    default: return entry
  }
}

/**
 * Keeps a conversation's saved turn logs within `budget` characters, so a long loop never makes its document too big to
 * save. The newest turns stay whole; from the oldest on, a turn's log first gives up its thinking and long texts, then —
 * if that is not enough — the log itself (its actions, reply and outcome stay). `keep` (the turn just finished) is the last
 * to give anything up.
 */
export function trimSavedTraces<T extends AgentConversation>(doc: T, budget: number, keep: string | null = null): T {
  let total = doc.messages.reduce((sum, message) => sum + savedTraceSize(message.turn), 0)
  if (total <= budget) return doc
  const messages = [...doc.messages]
  const order = [...messages.keys()].sort((a, b) => Number(messages[a].id === keep) - Number(messages[b].id === keep))
  const pass = (change: (turn: AgentTurnRecord) => AgentTurnRecord) => {
    for (const index of order) {
      if (total <= budget) return
      const turn = messages[index].turn
      if (!turn || savedTraceSize(turn) === 0) continue
      const next = change(turn)
      total -= savedTraceSize(turn) - savedTraceSize(next)
      messages[index] = { ...messages[index], turn: next }
    }
  }
  pass(({ reasoning: _r, reasoningAt: _a, ...turn }) => ({ ...turn, ...(turn.trace ? { trace: turn.trace.map(lighten) } : {}) }))
  pass(({ reasoning: _r, reasoningAt: _a, trace: _t, ...turn }) => turn)
  return { ...doc, messages }
}

/** Change a message's status (a queued request starting, or cancelled before it ran). */
export function updateMessage<T extends AgentConversation>(doc: T, messageId: string, patch: Partial<Pick<AgentMessage, 'status' | 'error' | 'runId'>>): T {
  if (!doc.messages.some((message) => message.id === messageId)) return doc
  return { ...doc, messages: doc.messages.map((message) => message.id === messageId ? { ...message, ...patch } : message) }
}

/** Pending or queued user messages with no live session behind them can never be answered; null when nothing changes. */
export function failPendingMessages<T extends AgentConversation>(doc: T, reason: string): T | null {
  // Requests from before statuses were recorded count as failed when no reply carries their run id.
  const answered = new Set(doc.messages.filter((message) => message.role === 'assistant').map((message) => message.runId))
  const unanswered = (message: AgentMessage) => message.role === 'user' &&
    (message.status === 'pending' || message.status === 'queued' || (message.status === undefined && !answered.has(message.runId)))
  if (!doc.messages.some(unanswered)) return null
  return {
    ...doc,
    messages: doc.messages.map((message) => unanswered(message)
      ? { ...message, status: 'failed' as const, error: message.status === 'pending' || message.status === 'queued' ? reason : 'The agent never answered this request.' }
      : message.role === 'user' && message.status === undefined ? { ...message, status: 'done' as const } : message),
  }
}

/** Replace the summarized memory; `through` must name a stored message. */
export function setMemory<T extends AgentConversation>(doc: T, memory: AgentMemory): T {
  if (memory.through && !doc.messages.some((message) => message.id === memory.through)) throw new Error('The summary must end at a stored message.')
  return { ...doc, memory }
}

/** Only requests that never ran can be deleted; the conversation that happened stays. */
export function deleteFailedMessage<T extends AgentConversation>(doc: T, messageId: string): T {
  v.parse(agentIdSchema, messageId)
  const target = doc.messages.find((message) => message.id === messageId)
  if (!target) return doc
  if (target.role !== 'user' || target.status !== 'failed') throw new Error('Only requests that did not run can be deleted.')
  const index = doc.messages.findIndex((message) => message.id === messageId)
  const memory = doc.memory.through === messageId ? { ...doc.memory, through: doc.messages[index - 1]?.id ?? null } : doc.memory
  return { ...doc, memory, messages: doc.messages.filter((message) => message.id !== messageId) }
}

/** A retry preserves the original until its validated replacement can be saved in the same transaction. */
export function retryFailedMessage<T extends AgentConversation>(doc: T, messageId: string, replacement: AgentMessage, limit: number, full: string): T {
  const target = doc.messages.find((message) => message.id === messageId)
  if (!target || target.role !== 'user' || target.status !== 'failed') throw new Error('Only requests that did not run can be retried.')
  return appendMessages(deleteFailedMessage(doc, messageId), [replacement], limit, full)
}

/** A fresh start: the conversation and its summary are cleared except the message asking for it. */
export function clearConversation<T extends AgentConversation>(doc: T, keepMessageId: string | null): T {
  return { ...doc, messages: doc.messages.filter((message) => message.id === keepMessageId), memory: emptyMemory() }
}
