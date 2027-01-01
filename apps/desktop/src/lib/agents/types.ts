/**
 * Shared shapes for AIStudio's conversational agents (the hero designer and the
 * image scratchpad). Each feature keeps its conversation inside its own
 * document (hero.json, session.json) using these types; src/server/agents/
 * runs the turns and src/components/agent-chat/ renders them.
 */

import type { SettingsJson } from '../settings-engine/types'

/** Serialized plugin-owned attachment. Its registered contract owns fields, identity and validation. */
export type AgentAttachment = { kind: string } & Record<string, SettingsJson>

export type AgentMessage = {
  id: string
  role: 'user' | 'assistant'
  content: string
  createdAt: number
  runId?: string
  /**
   * User messages: queued while another turn of the session runs, pending while
   * the agent works on it, failed when it never ran (or was cancelled first).
   */
  status?: 'queued' | 'pending' | 'done' | 'failed'
  error?: string | null
  /** User messages: what the agent did for this request, saved when the turn ends. */
  turn?: AgentTurnRecord
  /** User messages: what the user attached; the agent reads their metadata, not the pixels. */
  attachments?: AgentAttachment[]
  /** User messages: the agent profile id that sent the request (another agent delegating); absent when the user wrote it. */
  from?: string
}

/** One visible thing the agent did during a turn. */
export type AgentActivity = {
  id: string
  /** Feature-defined action ('generate', 'edit', 'prompt', …); the chat maps it to an icon. */
  kind: string
  label: string
  status: 'running' | 'done' | 'failed' | 'cancelled'
  detail: string | null
  /** The image the action produced or points at (a hero step or a scratch image). */
  imageId: string | null
  /** Another document the action created or changed, e.g. the hero a save created. */
  targetId?: string | null
  /** How many results an action of several (a batch) finished, so a stopped one still counts as work done. */
  made?: number
  /** A model-store page the action is about (a Weightroom Browse route: `civitai/376130`, or `civitai?target=…` for a search). */
  link?: string | null
  /** The subagent that did it (the image agent's model scout: `scout`); unset for the agent itself. */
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
 * One entry of a turn's detailed log (the chat's turn log), in order: a model request (`reasoning` is its own thinking;
 * logs saved before steps kept their own read it from the turn's whole reasoning, `reasoningAt` to the next model
 * entry's; `text` what it wrote besides tool calls; `answeringAt` when its first token arrived, absent while the model
 * has not started on it), a tool call with its input and result (shortened), a one-off question a tool asked the turn's
 * model (`ask`: a rating, an attribution; `parent` is the tool call that asked), or a message the user sent the running turn.
 */
/**
 * A tool call the model is still writing (its arguments stream in): its tool, how many characters have come, how many items each
 * list holds so far by its path (`scenes`, `scenes[].shots`) and the newest text value written whole; `done` once the call is whole.
 * Mirrors Conductor's `AgentToolDraft`.
 */
export type AgentToolDraft = { name: string; characters: number; items: Record<string, number>; last: { key: string; text: string } | null; done: boolean }

export type AgentTraceEntry = (
  | { kind: 'model'; id: string; at: number; reasoningAt: number; text: string; reasoning?: string; answeringAt?: number; drafts?: AgentToolDraft[]; live?: { at: number; text: string } }
  | { kind: 'tool'; id: string; at: number; name: string; input: string; output: string | null; error: boolean; images: number; finishedAt: number | null }
  | { kind: 'steer'; id: string; at: number; text: string; delivered: boolean }
  | { kind: 'task'; id: string; at: number; text: string; status: 'running' | 'done' | 'failed' | 'cancelled'; report: string | null; finishedAt: number | null }
  | { kind: 'ask'; id: string; at: number; label: string; text: string; reasoning: string; error: boolean; finishedAt: number | null; parent?: string }
) & {
  /** A subagent's entry (the image agent's model scout): its id and its task; its model entries carry their own reasoning. */
  agent?: string
  task?: string
}

export type AgentTurnRecord = {
  phase: 'complete' | 'cancelled' | 'error'
  activity: AgentActivity[]
  model: string
  startedAt: number
  finishedAt: number
  contextTokens: number
  /** The model's reasoning for this request, when it reported any (may be shortened). */
  reasoning?: string
  /** Where the saved reasoning starts in the turn's whole reasoning (it keeps the end when shortened). */
  reasoningAt?: number
  /** The turn's detailed log; absent on turns saved before it existed. */
  trace?: AgentTraceEntry[]
}

/** Older conversation the agent summarized (compaction); messages after `through` are kept verbatim. */
export type AgentMemory = {
  summary: string
  /** Id of the last message the summary covers; null when nothing is summarized. */
  through: string | null
  compactedAt: number | null
}

/** A document that holds an agent conversation. */
export type AgentConversation = { id: string; messages: AgentMessage[]; memory: AgentMemory }

/** Estimated size of what the agent reads each turn, against the model's context window. */
export type AgentContextInfo = {
  contextWindow: number
  /** Rules, the document's state and history. */
  instructionTokens: number
  summaryTokens: number
  conversationTokens: number
  /** Conversation size that triggers compaction before the next turn. */
  conversationBudget: number
  /** Messages compaction would fold into the summary. */
  compactable: number
}

/** Live state of one agent turn; the UI refetches it on `agent.turn` events while it runs. */
export type AgentTurn = {
  id: string
  /** The hero or image session the conversation belongs to. */
  ownerId: string
  phase: 'queued' | 'compacting' | 'thinking' | 'working' | 'complete' | 'cancelled' | 'error'
  running: boolean
  startedAt: number
  finishedAt: number | null
  /** Streamed reply text. */
  response: string
  /** Streamed model reasoning ("thinking"), when the model reports it. */
  reasoning: string
  /** Where `reasoning` starts in the turn's whole reasoning (the buffer drops the oldest). */
  reasoningAt: number
  activity: AgentActivity[]
  /** The turn's detailed log so far. */
  trace: AgentTraceEntry[]
  error: string | null
  /** provider / model that ran the turn. */
  model: string
  /** Estimated tokens the turn read: instructions, message and tool results. */
  contextTokens: number
}

/** Which model an agent will use, or why it cannot run yet. */
export type AgentModelStatus =
  | {
    ok: true; provider: string; model: string; contextWindow: number; images: boolean; session?: boolean
    /** whether it takes a think level and a speed, and what a turn sends (the think level falls back to the policy's) */
    thinks?: boolean; speeds?: boolean; effort?: import('./tuning').AgentEffort | null; speed?: import('./tuning').AgentSpeed | null
    /** what was set (the agent's or the session's), before it is fitted to the model */
    chosen?: import('./tuning').AgentTuning
  }
  | { ok: false; error: string }
