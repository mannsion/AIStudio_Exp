import * as v from 'valibot'
import type { AppCatalog } from '../../lib/catalog/schema'
import type { AppPolicies } from '../../lib/policies/schema'
import type { AgentActivity } from '../../lib/agents/types'
import type { ImageJob } from '../../lib/image-runs/types'
import type { AgentAskReasoning, AgentImage, AgentSource } from '../../../../../infrastructure/conductor/contracts/agents'

/**
 * Helpers every toolset shares. The tool provider (./provider.ts) builds one
 * context per turn when Conductor prepares it; each toolset declares its tools
 * into the context (`useConfiguredTool`), Conductor offers them to the model
 * with their JSON schemas and calls them back over the tool provider RPC.
 */
export type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue }
export type AgentToolResult = { output: JsonValue; terminate?: boolean; images?: AgentImage[] }

/** One workspace tool: its model-facing name and description, valibot input and handler. */
export type AgentTool<TSchema extends v.GenericSchema = any> = {
  name: string
  description: string
  input: TSchema
  run: (call: { data: v.InferOutput<TSchema>; toolCallId: string }) => Promise<AgentToolResult>
  /** Other names a model may give a parameter (`{ words: ['text', 'dialogue'] }`); case, spacing and `_` or `-` never matter. */
  aliases?: Readonly<Record<string, readonly string[]>>
  /**
   * Fills in what a call left out when the tool can tell what it meant (the shot a drive is on), before the call is checked:
   * the arguments to check and a sentence for each value supplied, which the result carries (`tool-arguments.ts`). Null: nothing to add.
   */
  infer?: (args: Record<string, unknown>) => Promise<{ args: Record<string, unknown>; notes: string[] } | null>
  /** Offered only to this subagent of the turn (a toolset's `subagents`), never to the agent itself. */
  agent?: string
  /** Always offered: `/tools` and a profile's `sessionOverrides` can never turn this tool off for the session. */
  locked?: boolean
}

/** A typing helper: the handler's `data` is typed from the input schema. */
export function defineTool<TSchema extends v.GenericSchema>(tool: AgentTool<TSchema>): AgentTool<TSchema> {
  return tool
}

export type AgentToolContext = {
  /** The agent session ('<profile>:<subject id>'), also the AI proxy session. */
  sessionId: string
  /** The hero or image session the conversation belongs to. */
  ownerId: string
  /** The user message this turn answers, and its text. */
  messageId: string
  request: string
  /** provider / model running the turn. */
  model: string
  catalog: AppCatalog
  policies: AppPolicies
  signal: AbortSignal
  calls: Map<string, AgentToolResult>
  toolCalls: number
  /** Estimated tokens of tool results the model read this turn. */
  resultTokens: number
  /** Images started this turn. */
  runs: number
  /**
   * Stops tool work a tool call left running past its return (a batch image the agent never came back for) and records
   * that on its activity; the turn runs each when it finishes, before saving its outcome.
   */
  unfinished: Set<() => void>
  record: (activity: Omit<AgentActivity, 'id' | 'at'>) => string
  update: (id: string, patch: Partial<AgentActivity>) => void
  /** The tools this turn offers, by name (filled by the toolsets' `register`). */
  tools: Map<string, AgentTool>
  /** The toolsets the agent has this turn (a toolset's rules can mention another's tools, e.g. research). */
  toolsets: string[]
  /**
   * Ask the turn's own model a one-off question in its own context (no tools, no conversation), with pictures when it
   * takes them: a rater looking at an image. `label` names it in the turn's log, where its thinking and answer show
   * under the tool call that asked. Absent outside a running turn.
   */
  ask?: (question: { system: string; prompt: string; images?: AgentImage[]; reasoning?: AgentAskReasoning; label?: string; source?: AgentSource }) => Promise<string>
}


/** Idempotent per tool call (recovery may replay a call), stopped by cancellation. No per-turn limit: the model is local. */
export async function once(context: AgentToolContext, toolCallId: string, run: () => Promise<AgentToolResult>): Promise<AgentToolResult> {
  context.signal.throwIfAborted()
  const recorded = context.calls.get(toolCallId)
  if (recorded) return recorded
  context.toolCalls++
  const result = await run()
  context.calls.set(toolCallId, result)
  context.resultTokens += Math.ceil(JSON.stringify(result.output).length / context.policies.agents.charactersPerToken)
  return result
}

/** Image runs of one turn, one after another (a model may call image tools in parallel; the owner runs one image at a time). */
const runQueues = new WeakMap<AgentToolContext, Promise<unknown>>()

/**
 * Start one image run and wait for it: the turn blocks until the image exists,
 * and stopping the turn stops the run. Runs a turn asks for at once wait their
 * turn. `imageId` is the finished image, null when it did not finish.
 */
export function runImage(context: AgentToolContext, input: Parameters<typeof runImageNow>[1]): ReturnType<typeof runImageNow> {
  const queued = (runQueues.get(context) ?? Promise.resolve()).catch(() => {}).then(() => runImageNow(context, input))
  runQueues.set(context, queued)
  return queued
}

async function runImageNow(context: AgentToolContext, input: {
  kind: 'generate' | 'edit'
  label: string
  start: () => Promise<{ job: ImageJob; finished: Promise<ImageJob> }>
  cancel: () => Promise<unknown>
  /** What the model reads when the image is done. */
  note: string
  /** Part of a batch: progress goes on the batch's one activity instead of its own. */
  batch?: { activity: string }
}): Promise<{ result: AgentToolResult; imageId: string | null }> {
  context.runs++
  const own = !input.batch
  const activity = input.batch?.activity ?? context.record({ kind: input.kind, label: input.label, status: 'running', detail: null, imageId: null })
  let started: { job: ImageJob; finished: Promise<ImageJob> }
  try {
    started = await input.start()
  } catch (error) {
    const message = errorText(error)
    if (own) context.update(activity, { status: 'failed', detail: message })
    return { result: { output: { ok: false, error: message } }, imageId: null }
  }
  context.update(activity, { imageId: started.job.outputId })
  const onAbort = () => { void input.cancel() }
  context.signal.addEventListener('abort', onAbort, { once: true })
  try {
    const result = await started.finished
    if (result.phase === 'complete') {
      if (own) context.update(activity, { status: 'done' })
      return { result: { output: { ok: true, image: started.job.outputId, note: input.note } }, imageId: started.job.outputId }
    }
    if (own) context.update(activity, { status: result.phase === 'cancelled' ? 'cancelled' : 'failed', detail: result.error })
    context.signal.throwIfAborted()
    return { result: { output: { ok: false, error: result.error ?? 'The run did not finish.' } }, imageId: null }
  } finally {
    context.signal.removeEventListener('abort', onAbort)
  }
}

/** An error as the agent reads it: a validation failure names each field it is about ("label: Invalid length …"). */
export function errorText(error: unknown): string {
  if (error instanceof v.ValiError) return error.issues.map((issue: v.BaseIssue<unknown>) => `${issue.path?.map((item) => String(item.key)).join('.') || 'value'}: ${issue.message}`).join('; ')
  return error instanceof Error ? error.message : String(error)
}

export function excerpt(text: string, length: number) {
  const flat = text.replace(/\s+/g, ' ').trim()
  // the ellipsis counts toward the length, so an excerpt always fits a field limited to it
  return flat.length > length ? `${flat.slice(0, Math.max(0, length - 1))}…` : flat
}

/** Handler implementations stay in code; the captured catalog controls which tools are offered. */
export function useConfiguredTool(context: AgentToolContext, toolsetId: string, tool: AgentTool) {
  const toolset = context.catalog.toolsets.find((entry) => entry.id === toolsetId)
  if (toolset?.tools[tool.name] !== true) return
  if (context.tools.has(tool.name)) throw new Error(`Two toolsets declare the tool ${tool.name}.`)
  context.tools.set(tool.name, tool)
}
