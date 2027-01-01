import { resources } from '~/lib/events/resources'
import { useRememberedJson } from '~/store/app-store'
import { Resizer } from '~/components/dock/resizer'
import { useQuery, useQueryClient, type UseQueryResult } from '@tanstack/react-query'
import {
  ArrowUp, ChevronDown, Maximize2, CircleSlash, Clock, FoldVertical, LoaderCircle, Navigation, RotateCcw, ScrollText, SquarePen, Sparkles, Square, Trash2, X,
  type LucideIcon,
} from 'lucide-react'
import {
  forwardRef, memo, type DragEvent, type ReactNode, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState,
} from 'react'
import { Button } from '~/components/ui/button'
import { ModelPicker, ProviderSelect } from '~/components/model-picker'
import { effectiveProviderSettings } from '~/lib/providers'
import { EffortSelect, ModelFacts, SpeedSelect, useModelTuning } from '~/components/agents/tuning-fields'
import { EFFORT_LABELS, SPEED_LABELS, type AgentEffort, type AgentSpeed } from '~/lib/agents/tuning'
import { Modal, ModalForm } from '~/components/ui/modal'
import { FormField } from '~/components/forms/field'
import { appSettingsQuery } from '~/lib/app-settings'
import { Textarea } from '~/components/ui/textarea'
import type {
  AgentAttachment, AgentContextInfo, AgentMemory, AgentMessage, AgentModelStatus, AgentTurn, AgentTurnRecord,
} from '~/lib/agents/types'
import type { ImageJob } from '~/lib/image-runs/types'
import { cn } from '~/lib/utils'
import { usePolicies } from '~/lib/policies/context'
import { useCatalog } from '~/lib/catalog/context'
import { getProfile } from '~/lib/agents/catalog'
import { liveDetail, savedDetail, TurnLog, type ToolResultView, type ToolSummary } from './turn-log'
import { ReplyText } from './reply-text'
import { NowLine } from './live-status'
import { OpenStateProvider, useRememberedOpenStore } from './open-state'
import { AGENT_ATTACHMENT_MIME, decodeAgentAttachmentDrag, isAgentAttachmentDrag, pictureAttachment, type DraggedAttachment } from './drag-payload'
import { usePictureDrop } from '~/components/pictures/drag'
import { isPictureDrag } from '~/lib/pictures/drag'
import { ErrorLine } from '~/components/ui/alert'
import { errorMessage } from '~/lib/format'

/**
 * The conversation panel every AIStudio agent uses (hero designer, image
 * scratchpad): model status, context meter with compaction, the message log
 * with each request's turn inline as a compact timeline (turn-log.tsx: one line
 * per step, thinking and details folded, images shown; live while it runs;
 * failures with retry/delete), and the composer, which steers a running turn.
 * Features pass their data and actions; nothing here knows about heroes or sessions.
 */
export type AgentChatProps = {
  /** The hero or session; the log re-pins to the bottom when it changes. */
  ownerId: string
  /** How replies are labelled, e.g. "Hero agent". */
  assistantName: string
  messages: AgentMessage[]
  memory: AgentMemory
  turn: AgentTurn | null
  running: boolean
  /** An action is in flight (disables buttons). */
  busy: boolean
  agentError?: Error | null
  /** The owner's live image run, shown under the activity that started it. */
  job?: ImageJob | null
  /** Signature of external work progress while this agent waits for it. */
  workProgress?: string
  onSend: (text: string) => Promise<boolean | undefined>
  onStop: () => void
  onRetry: (message: AgentMessage) => void
  onDelete: (messageId: string) => void
  /** Take a waiting request out of the queue. */
  onCancelQueued: (messageId: string, steered?: boolean) => void
  model: UseQueryResult<AgentModelStatus>
  /** Context meter: how to load the estimate and compact the conversation. */
  context: { queryKey: unknown[]; load: () => Promise<AgentContextInfo>; compact: () => Promise<AgentContextInfo>; onCompacted: () => Promise<unknown> }
  activityIcons: Record<string, LucideIcon>
  onShowImage?: (imageId: string) => void
  /** An image's address, for the pictures in the turn log. */
  imageUrl?: (imageId: string) => string | null
  /** Sends a message to the running turn (the composer steers while a turn runs). */
  onSteer?: (turnId: string, text: string) => Promise<void>
  /** Opens a model-store page an action is about (the Model Library at that page). */
  onOpenLink?: (route: string) => void
  /** How the agent's subagents are named in the turn log (`scout` → "Model scout"). */
  subagents?: Record<string, string>
  /** Views of the feature's tool results in the turn log, by tool name. */
  toolViews?: Record<string, ToolResultView>
  /** The feature's one-line account of its tool calls in the turn log, by tool name. */
  toolSummaries?: Record<string, ToolSummary>
  /** Read the live turn again: nothing has changed for a stall window (a live update may have been lost). */
  onStale?: () => void
  /** How a user message shows its attachments. */
  renderAttachments?: (attachments: AgentAttachment[]) => ReactNode
  intro: { icon: LucideIcon; title: string; text: string; suggestions: string[] }
  placeholder: string
  /** Small print under the text box. */
  hint: string
  /** Above the text box (e.g. attached image chips). */
  composerTop?: ReactNode
  /** Left of the send button (e.g. an attach button). */
  composerTools?: ReactNode
  /** Text to put in the composer (e.g. from a gallery action); applied whenever it changes. */
  draft?: { text: string; at: number } | null
  /** Under the model chip (e.g. the image engine in use). */
  status?: ReactNode
  /** Slash commands: a message that starts with /<name> (or an alias, or a prefix of only one name) runs it instead of
   * sending, with the rest of the text (after the first space) passed as `args`. */
  commands?: { name: string; description: string; aliases?: string[] }[]
  onCommand?: (name: string, args: string) => void
  /** Pictures (one or a selection) dropped onto the composer from anywhere, as attachments: the plugin's own, else `{ kind: 'picture', source, ref }`. OS files and pasted images are never taken. */
  onAttachDrag?: (items: DraggedAttachment[]) => void
  /** The agent's model sees pictures (else dropped images reach it as their details). */
  imagesSeen?: boolean
  /** Starts a new chat (images stay); omitted while the agent is busy. */
  onNewChat?: () => void
  /** Opens how the agent is built (/agent) from the header's "Built from" button; omitted when the panel has no /agent. */
  onBuiltFrom?: () => void
  /** Sets this session's own model (null: the Settings › Agents choice again) from the header's model picker. */
  onChooseModel?: (choice: { provider: string; model: string; effort?: AgentEffort; speed?: AgentSpeed } | null) => Promise<void>
}

/** Imperative handle for the composer, used to put text into it (a suggestion, a draft, or text a refused send already cleared). */
export type ComposerHandle = { setText: (text: string) => void }

export type Command = { name: string; description: string; aliases?: string[] }

/** Everything a command answers to: its name, then its aliases, in the order shown. */
function commandWords(command: Command) {
  return [command.name, ...(command.aliases ?? [])]
}

/** The commands a composer text asks for, while it is still just "/" + one word with no space: every command for
 * bare "/", prefix matches first (by any of their words) then substring matches, de-duplicated and kept in that
 * order. `matched` is the part of the best-matching word that lined up with what was typed, for highlighting. */
export function matchingCommands(text: string, commands: Command[]): { command: Command; word: string; matched: string }[] {
  const typed = /^\/(\S*)$/.exec(text.trim())
  if (!typed) return []
  const query = typed[1].toLowerCase()
  if (!query) return commands.map((command) => ({ command, word: command.name, matched: '' }))
  const prefix: { command: Command; word: string; matched: string }[] = []
  const substring: { command: Command; word: string; matched: string }[] = []
  for (const command of commands) {
    const best = commandWords(command).find((word) => word.toLowerCase().startsWith(query)) ?? commandWords(command).find((word) => word.toLowerCase().includes(query))
    if (!best) continue
    const bucket = best.toLowerCase().startsWith(query) ? prefix : substring
    bucket.push({ command, word: best, matched: query })
  }
  return [...prefix, ...substring]
}

/** The command whose name or an alias is exactly `word` (case-insensitive). */
export function findCommand(commands: Command[], word: string) {
  const lower = word.toLowerCase()
  return commands.find((command) => commandWords(command).some((candidate) => candidate.toLowerCase() === lower))
}

function tokens(value: number) {
  return value >= 1000 ? `${(value / 1000).toFixed(value >= 100000 ? 0 : 1)}k` : String(value)
}

/** The header's top row, the same in every panel: the agent's name, its model, "Built from" (how the agent is built: /agent) and New chat. */
const ModelChip = memo(function ModelChip({ name, model, running, onNewChat, onBuiltFrom, onChooseModel }: { name: string; model: UseQueryResult<AgentModelStatus>; running: boolean; onNewChat?: () => void; onBuiltFrom?: () => void; onChooseModel?: AgentChatProps['onChooseModel'] }) {
  const ok = model.data?.ok
  const [open, setOpen] = useState(false)
  const effort = model.data?.ok ? model.data.effort : null
  const text = model.isPending ? 'Checking the agent model…' : model.data?.ok
    ? [model.data.provider, model.data.model, effort ? `${EFFORT_LABELS[effort].toLowerCase()} think` : '', model.data.speed ? SPEED_LABELS[model.data.speed].toLowerCase() : ''].filter(Boolean).join(' · ')
    : model.data?.error ?? 'Agent model unavailable'
  const own = model.data?.ok && model.data.session
  return <>
  <div className="flex items-center gap-2 border-b border-border px-3 py-2 text-small">
    <span className={cn('size-2 shrink-0 rounded-full', model.isPending ? 'bg-muted-foreground/40' : ok ? 'bg-emerald-500' : 'bg-amber-500')} />
    <span className="max-w-[40%] shrink-0 truncate font-medium">{name}</span>
    <span className="flex min-w-0 flex-1 items-center gap-1 text-muted-foreground" title={model.data && !model.data.ok ? model.data.error : own ? 'This session’s own model' : undefined}>
      <span className="min-w-0 truncate">{text}</span>
      {own ? <span className="shrink-0 rounded bg-primary/15 px-1 text-[10px] text-primary">session</span> : null}
    </span>
    {onChooseModel ? <Button size="icon-sm" variant="ghost" className="-my-1 size-6 shrink-0" aria-label="Change this session's model" title="Change this session's model" onClick={() => setOpen(true)}><Maximize2 className="size-3.5" /></Button> : null}
    {!ok && !model.isPending ? <button type="button" className="shrink-0 text-muted-foreground underline-offset-2 hover:underline" onClick={() => void model.refetch()}>Retry</button> : null}
    {onBuiltFrom ? <Button size="xs" variant="ghost" className="h-6 shrink-0 px-1.5" title="How this agent is built: its model, instructions, tools and this session's changes" onClick={onBuiltFrom}>Built from</Button> : null}
    {onNewChat ? <Button size="icon-sm" variant="ghost" className="-my-1 -mr-1 size-6 shrink-0" aria-label="New chat" title={running ? 'The agent is working' : 'Start a new chat (images stay)'} disabled={running} onClick={onNewChat}><SquarePen className="size-3.5" /></Button> : null}
  </div>
  {open && onChooseModel ? <SessionModelDialog model={model.data} own={Boolean(own)} onChoose={onChooseModel} onClose={() => setOpen(false)} /> : null}
  </>
}, (prev, next) => prev.name === next.name && prev.running === next.running && prev.onNewChat === next.onNewChat && prev.onBuiltFrom === next.onBuiltFrom && prev.onChooseModel === next.onChooseModel
  && prev.model.data === next.model.data && prev.model.isPending === next.model.isPending && prev.model.refetch === next.model.refetch)

/** The session model dialog: a provider that is on and one of its models for this session only, or back to the Settings › Agents choice. */
function SessionModelDialog({ model, own, onChoose, onClose }: { model: AgentModelStatus | undefined; own: boolean; onChoose: NonNullable<AgentChatProps['onChooseModel']>; onClose: () => void }) {
  const settings = useQuery(appSettingsQuery).data
  const [provider, setProvider] = useState(model?.ok ? model.provider : '')
  const [modelId, setModelId] = useState(model?.ok ? model.model : '')
  const [effort, setEffort] = useState<AgentEffort | undefined>(model?.ok ? model.chosen?.effort : undefined)
  const [speed, setSpeed] = useState<AgentSpeed | undefined>(model?.ok ? model.chosen?.speed : undefined)
  const tuning = useModelTuning(provider, modelId.trim())
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const save = async (choice: { provider: string; model: string; effort?: AgentEffort; speed?: AgentSpeed } | null) => {
    setSaving(true); setError(null)
    try { await onChoose(choice); onClose() } catch (cause) { setError(errorMessage(cause)) } finally { setSaving(false) }
  }
  return <Modal open onOpenChange={(value) => { if (!value) onClose() }} title="Session model" width="sm"
    description={own ? 'This session runs on its own model.' : 'Uses the model from Settings › Agents. A choice here applies to this session only.'}>
    <ModalForm submitLabel="Use this model" busy={saving} disabled={!provider || !modelId.trim()} error={error} onCancel={onClose}
      onSubmit={(event) => { event.preventDefault(); void save({ provider, model: modelId.trim(), ...(tuning?.thinks && effort ? { effort } : {}), ...(speed && tuning?.speeds.includes(speed) ? { speed } : {}) }) }}
      extra={own ? <Button type="button" variant="ghost" disabled={saving} onClick={() => void save(null)}>Use default</Button> : undefined}>
      <FormField label="Provider">
        <ProviderSelect value={provider} enabled={(id) => Boolean(effectiveProviderSettings(id, settings)?.enabled)} disabled={saving} onChange={(id) => { setProvider(id); setModelId('') }} />
      </FormField>
      <FormField label="Model">
        <ModelPicker provider={provider} model={modelId} disabled={saving} onChange={setModelId} />
      </FormField>
      {tuning ? <ModelFacts info={tuning} /> : null}
      {tuning?.thinks ? <FormField label="Think"><EffortSelect info={tuning} value={effort} disabled={saving} onChange={setEffort} /></FormField> : null}
      {tuning?.speeds.length ? <FormField label="Speed"><SpeedSelect info={tuning} value={speed} disabled={saving} onChange={setSpeed} /></FormField> : null}
    </ModalForm>
  </Modal>
}

/** Estimated context use: rules and state, summary and conversation, against the model's window. */
const ContextMeter = memo(function ContextMeter({ context, turnTokens, running }: { context: AgentChatProps['context']; turnTokens: number; running: boolean }) {
  const policies = usePolicies()
  const queryClient = useQueryClient()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // The context size depends on the agent's documents (its instructions) besides the conversation in the key.
  const info = useQuery({ queryKey: context.queryKey, queryFn: context.load, staleTime: policies.requests.agentContextCacheMs, meta: { reads: resources.effectiveSettings('agents/') } })
  if (!info.data) return null
  const data = info.data
  const total = Math.max(turnTokens, data.instructionTokens + data.summaryTokens + data.conversationTokens)
  const share = (value: number) => `${Math.min(100, (value / data.contextWindow) * 100)}%`
  const nearBudget = data.conversationTokens > data.conversationBudget * policies.agents.contextWarningFraction
  async function compact() {
    setBusy(true); setError(null)
    try {
      queryClient.setQueryData(context.queryKey, await context.compact())
      await context.onCompacted()
    } catch (cause) {
      setError(errorMessage(cause))
    } finally { setBusy(false) }
  }
  return <div className="border-b border-border px-3 py-2">
    <div className="flex items-center gap-2 text-[10px] text-muted-foreground">
      <span className="tabular-nums" title={`Estimated at about ${policies.agents.charactersPerToken} characters per token`}>Context ≈ {tokens(total)} / {tokens(data.contextWindow)} tokens{turnTokens ? ' (this turn)' : ''}</span>
      <span className={cn('ml-auto tabular-nums', nearBudget && 'text-amber-600 dark:text-amber-400')} title="Older messages are summarized automatically before a turn once the conversation passes this size">chat {tokens(data.conversationTokens)} / {tokens(data.conversationBudget)}</span>
      <Button size="xs" variant="ghost" className="-my-1 h-5 px-1.5 text-[10px]" disabled={busy || running || data.compactable === 0} onClick={() => void compact()} title={data.compactable ? `Summarize ${data.compactable} older messages now` : 'The newest messages are always kept as they are'}>
        {busy ? <LoaderCircle className="size-3 animate-spin" /> : <FoldVertical className="size-3" />}Compact
      </Button>
    </div>
    <div className="mt-1.5 flex h-1 overflow-hidden rounded-full bg-muted" aria-hidden>
      <div className="h-full bg-muted-foreground/50" style={{ width: share(data.instructionTokens) }} title="Rules, state and history" />
      <div className="h-full bg-primary/50" style={{ width: share(data.summaryTokens) }} title="Summary" />
      <div className="h-full bg-primary" style={{ width: share(data.conversationTokens + Math.max(0, turnTokens - (data.instructionTokens + data.summaryTokens + data.conversationTokens))) }} title="Conversation" />
    </div>
    <ErrorLine variant="inline" message={error} className="mt-1" />
  </div>
})

function MemoryNote({ summary, compactedAt }: { summary: string; compactedAt: number | null }) {
  const [open, setOpen] = useState(false)
  return <div className="rounded-lg border border-dashed border-border bg-muted/30 p-2.5 text-small">
    <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="flex w-full items-center gap-2 text-left text-muted-foreground">
      <ScrollText className="size-3.5 shrink-0 text-primary" />
      <span className="flex-1">Earlier conversation summarized{compactedAt ? ` · ${new Date(compactedAt).toLocaleString()}` : ''}</span>
      <ChevronDown className={cn('size-3.5 transition-transform', open && 'rotate-180')} />
    </button>
    {open ? <p className="mt-2 whitespace-pre-wrap leading-relaxed">{summary}</p> : null}
  </div>
}

type RowProps = Pick<AgentChatProps, 'activityIcons' | 'onShowImage' | 'imageUrl' | 'job' | 'onOpenLink' | 'subagents' | 'toolViews' | 'toolSummaries' | 'onStale' | 'workProgress'>

/** What the agent did for an earlier request, from the record saved on the message: its timeline, folded to one line until opened. */
function SavedTurn({ logId, record, failed, onStale: _onStale, ...log }: RowProps & { logId: string; record: AgentTurnRecord; failed: boolean }) {
  // one detail per saved record, so the log's timeline is built once, not on every render of the chat
  const detail = useMemo(() => savedDetail(record, '', null), [record])
  return <div className="mt-2.5 space-y-1.5">
    <TurnLog logId={logId} detail={detail} {...log} job={null} />
    {!failed && record.phase === 'cancelled' ? <p className="text-[11px] text-muted-foreground">Stopped partway; the finished steps happened.</p> : null}
  </div>
}

/** The running (or just finished) turn: its timeline as it happens, a notice when it stalls, and the reply as it streams. */
function TurnBlock({ turn, persisted, failedShown = false, agentError, onStale, ...log }: RowProps & { turn: AgentTurn; persisted: boolean; failedShown?: boolean; agentError?: Error | null }) {
  const detail = useMemo(() => liveDetail(turn), [turn])
  return <div className="mt-2.5 space-y-2">
    <TurnLog logId={turn.id} detail={detail} {...log} />
    {/* the timeline shows every running step live; this line only speaks up when nothing has moved for a while */}
    <NowLine turn={turn} job={log.job} subagents={log.subagents} workProgress={log.workProgress} onStale={onStale} shownElsewhere={['image', 'action', 'tool', 'thinking', 'writing', 'waiting']} />
    {/* while it runs, each step's words show in its own line; once it ends, the reply shows here until it is saved as the agent's message */}
    {turn.response && !persisted && !turn.running ? <ReplyText text={turn.response} className="text-ui" /> : null}
    {turn.phase === 'cancelled' ? <p role="status" className="text-[11px] text-muted-foreground">Stopped. Anything already finished stays.</p> : null}
    <ErrorLine variant="banner" message={!persisted && !failedShown ? turn.error : null} />
    <ErrorLine variant="inline" message={agentError ? `Progress unavailable: ${agentError.message}` : null} />
  </div>
}

type MessageRowProps = RowProps & {
  message: AgentMessage
  assistantName: string
  busy: boolean
  running: boolean
  liveTurn: AgentTurn | null
  persistedReply: boolean
  agentError?: Error | null
  renderAttachments?: AgentChatProps['renderAttachments']
  onRetry: (message: AgentMessage) => void
  onDelete: (messageId: string) => void
  onCancelQueued: (messageId: string, steered?: boolean) => void
  /** Set while a turn runs: a waiting request goes to the running turn as steering instead (and leaves the queue). */
  onSteerQueued?: (message: AgentMessage) => Promise<void>
}

/** One message and its saved or live turn. Memoized by message id so a composer keystroke or an unrelated live
 * update (job progress, another message's turn) does not re-render every row in a long conversation. */
/** How the composer's controls address the agent: a one-word name ("Bit") is a name, anything else a role ("the image agent"). */
const addressed = (name: string) => /^\p{Lu}\p{Ll}+$/u.test(name) ? name : `the ${name.toLowerCase()}`

const MessageRow = memo(function MessageRow({ message, assistantName, busy, running, liveTurn, persistedReply, agentError, renderAttachments, onRetry, onDelete, onCancelQueued, onSteerQueued, ...row }: MessageRowProps) {
  const catalog = useCatalog()
  // an agent's name, else the sender's id as words ("make-it" → "Make it")
  const fromName = message.from ? getProfile(message.from, catalog)?.name ?? message.from.charAt(0).toUpperCase() + message.from.slice(1).replace(/-/g, ' ') : ''
  const failed = message.role === 'user' && message.status === 'failed'
  const waiting = message.role === 'user' && message.status === 'queued'
  const live = message.role === 'user' && liveTurn && message.runId === liveTurn.id && (liveTurn.running || !message.turn)
  const [steerError, setSteerError] = useState<string | null>(null)
  return <article className={cn('text-ui', message.role === 'user' ? cn('ml-6 rounded-lg border p-3', failed ? 'border-destructive/50 bg-destructive/10' : waiting ? 'border-dashed border-border bg-muted/30' : 'border-border bg-muted/60') : 'pr-2')}>
    <div className="mb-1.5 flex items-center gap-1.5 text-[10px] font-medium tracking-wide uppercase">
      {message.role === 'assistant' ? <Sparkles className="size-3 text-primary" /> : null}
      <span className={failed ? 'text-destructive' : 'text-muted-foreground'}>{message.role === 'user' ? (message.from ? fromName : 'You') : assistantName}</span>
      {failed ? <span className="ml-auto flex items-center gap-1 rounded bg-destructive/15 px-1.5 py-0.5 text-destructive normal-case tracking-normal"><CircleSlash className="size-3" />{message.turn?.phase === 'cancelled' ? 'Stopped' : message.turn ? 'Failed' : "Didn't run"}</span> : null}
      {waiting ? <span className="ml-auto flex items-center gap-1 normal-case tracking-normal">
        {onSteerQueued ? <button type="button" title="Send it to the running turn instead: the agent reads it before its next step" disabled={busy} onClick={() => { setSteerError(null); onSteerQueued(message).catch((error) => setSteerError(errorMessage(error))) }} className="flex items-center gap-1 rounded border border-primary/40 bg-primary/10 px-1.5 py-0.5 text-primary hover:bg-primary/15"><Navigation className="size-3" />Steer instead</button> : null}
        <span className="flex items-center gap-1 rounded bg-muted px-1.5 py-0.5 text-muted-foreground"><Clock className="size-3" />Waiting<button type="button" aria-label="Take this request out of the queue" title="Take out of the queue" disabled={busy} onClick={() => onCancelQueued(message.id)} className="-mr-0.5 ml-0.5 rounded hover:text-foreground"><X className="size-3" /></button></span>
      </span> : null}
    </div>
    {message.role === 'assistant' ? <ReplyText text={message.content} className={cn(failed && 'text-foreground/80')} />
      : <p className={cn('whitespace-pre-wrap break-words leading-relaxed', failed && 'text-foreground/80')}>{message.content}</p>}
    <ErrorLine variant="inline" message={steerError} className="mt-1" />
    {message.attachments?.length && renderAttachments ? <div className="mt-2">{renderAttachments(message.attachments)}</div> : null}
    {failed ? <div className="mt-2.5 space-y-2 border-t border-destructive/20 pt-2.5">
      <ErrorLine variant="inline" message={message.error} />
      <div className="flex gap-1.5">
        <Button size="xs" variant="outline" disabled={running || busy} onClick={() => onRetry(message)}><RotateCcw className="size-3" />Retry</Button>
        <Button size="xs" variant="ghost" className="text-destructive hover:bg-destructive/10 hover:text-destructive" disabled={busy} onClick={() => onDelete(message.id)}><Trash2 className="size-3" />Delete</Button>
      </div>
    </div> : null}
    {live ? <TurnBlock turn={liveTurn!} persisted={persistedReply} failedShown={failed} agentError={agentError} {...row} />
      : message.role === 'user' && message.turn && (message.turn.activity.length || message.turn.trace?.length || !failed) ? <SavedTurn logId={message.runId ?? message.id} record={message.turn} failed={failed} {...row} /> : null}
  </article>
}, (prev, next) => prev.message === next.message && prev.assistantName === next.assistantName && prev.busy === next.busy && prev.running === next.running
  && prev.liveTurn === next.liveTurn && prev.persistedReply === next.persistedReply && prev.agentError === next.agentError
  && prev.renderAttachments === next.renderAttachments && prev.onRetry === next.onRetry && prev.onDelete === next.onDelete && prev.onCancelQueued === next.onCancelQueued && prev.onSteerQueued === next.onSteerQueued
  && prev.activityIcons === next.activityIcons && prev.onShowImage === next.onShowImage && prev.imageUrl === next.imageUrl && prev.job === next.job
  && prev.onOpenLink === next.onOpenLink && prev.subagents === next.subagents && prev.toolViews === next.toolViews && prev.toolSummaries === next.toolSummaries && prev.onStale === next.onStale && prev.workProgress === next.workProgress)

type ComposerProps = {
  assistantName: string
  running: boolean
  busy: boolean
  placeholder: string
  hint: string
  maxLength: number
  commands: Command[]
  onCommand?: (name: string, args: string) => void
  onSend: (text: string) => Promise<boolean | undefined>
  /** Set while a turn runs: Alt+Enter (or the steer button) steers it, the agent reading the message before its next step; Enter queues a new request. */
  onSteer?: (text: string) => Promise<void>
  onStop: () => void
  composerTop?: ReactNode
  composerTools?: ReactNode
  draft?: { text: string; at: number } | null
  onAttachDrag?: (items: DraggedAttachment[]) => void
  imagesSeen?: boolean
}

/** The text box: owns its own text state so typing never re-renders the message list above it, and a live update of the turn never re-renders it. */
/** The composer's height, dragged at its top edge (null: it grows with its text); one remembered value for every panel. */
const COMPOSER_KEY = 'agent.composer.height'
const COMPOSER_MIN = 96
const COMPOSER_MAX = 900
const parseHeight = (raw: unknown): number | null => typeof raw === 'number' && Number.isFinite(raw) ? Math.min(COMPOSER_MAX, Math.max(COMPOSER_MIN, raw)) : null

export const Composer = memo(forwardRef<ComposerHandle, ComposerProps>(function Composer(props, ref) {
  const [height, setHeight] = useRememberedJson<number | null>(COMPOSER_KEY, null, parseHeight)
  const box = useRef<HTMLDivElement>(null)
  const live = useRef<number | null>(height)
  useEffect(() => { live.current = height }, [height])
  // dragging the top edge up makes the box taller; only the DOM moves until the drag ends
  const onResize = useCallback((delta: number) => {
    const element = box.current
    if (!element) return
    live.current = Math.min(COMPOSER_MAX, Math.max(COMPOSER_MIN, (live.current ?? element.getBoundingClientRect().height) - delta))
    element.style.height = `${live.current}px`
  }, [])
  const onResized = useCallback(() => { if (live.current !== null) setHeight(Math.round(live.current)) }, [setHeight])
  const [text, setTextState] = useState('')
  const [active, setActive] = useState(0)
  const [dismissed, setDismissed] = useState(false)
  // new text resets the command menu in the same update: an effect would add a second, low-priority update after every
  // keystroke, which React 19 counts as a nested update (fast typing then hits its limit and loses a keystroke)
  const setText = useCallback((value: string) => { setTextState(value); setActive(0); setDismissed(false) }, [])
  // pictures dragged in from anywhere; drags from sources that still carry only the old attachment type are read as before
  const [legacyOver, setLegacyOver] = useState(false)
  const onAttachDrag = props.onAttachDrag
  const pictureDrop = usePictureDrop({ accept: () => Boolean(onAttachDrag), onDrop: (items) => onAttachDrag?.(items.map(pictureAttachment)) })
  const dragOver = pictureDrop.over || legacyOver
  const input = useRef<HTMLTextAreaElement>(null)
  const listboxId = 'composer-commands'
  useImperativeHandle(ref, () => ({ setText }), [setText])
  useEffect(() => {
    if (!props.draft) return
    setText(props.draft.text)
    requestAnimationFrame(() => { input.current?.focus(); input.current?.setSelectionRange(props.draft!.text.length, props.draft!.text.length) })
  }, [props.draft, setText])

  const suggested = dismissed ? [] : matchingCommands(text, props.commands)
  function runCommand(name: string, args = '') {
    setText('')
    props.onCommand?.(name, args)
  }

  function handleDragOver(event: DragEvent<HTMLElement>) {
    if (onAttachDrag && isAgentAttachmentDrag(event) && !isPictureDrag(event)) { event.preventDefault(); event.dataTransfer.dropEffect = 'copy'; setLegacyOver(true); return }
    pictureDrop.props.onDragOver(event)
  }

  function handleDrop(event: DragEvent<HTMLElement>) {
    if (onAttachDrag && isAgentAttachmentDrag(event) && !isPictureDrag(event)) {
      event.preventDefault()
      setLegacyOver(false)
      const dragged = decodeAgentAttachmentDrag(event.dataTransfer.getData(AGENT_ATTACHMENT_MIME))
      if (dragged.length) onAttachDrag(dragged)
      return
    }
    pictureDrop.props.onDrop(event)
  }

  // Sending while the agent works queues the request behind the running turn.
  const [steerError, setSteerError] = useState<string | null>(null)
  async function send(value = text, steer = false) {
    const message = value.trim()
    // A slash word that names a command (exactly, or the only one it's a prefix of) runs it instead of sending; the
    // rest of the text (after the first space) becomes its `args`. Commands not registered here (e.g. /rate) are left
    // to fall through and send as ordinary text.
    const slash = /^\/(\S+)(?:\s+([\s\S]*))?$/.exec(message)
    if (slash) {
      const [, word, rest = ''] = slash
      const exact = findCommand(props.commands, word)
      const matches = matchingCommands(`/${word}`, props.commands)
      const chosen = exact ?? (matches.length === 1 && message !== '/' ? matches[0].command : null)
      if (chosen) { runCommand(chosen.name, rest.trim()); return }
      if ((matches.length && message === `/${word}`) || message === '/') return
    }
    if (!message) return
    if (props.onSteer && steer) {
      // steering a running turn: the message goes to the agent before its next step, in this turn's log
      setText(''); setSteerError(null)
      try { await props.onSteer(message) } catch (error) { setText(message); setSteerError(errorMessage(error)) }
      return
    }
    if (props.busy) return
    // The text clears at once; onSend puts it back (via setText) when the send is refused.
    setText('')
    if (await props.onSend(message) === false) setText(message)
  }

  const hint = `${props.hint}${props.commands.length ? ' · / for commands' : ''}`
  const dropLabel = props.imagesSeen ? 'Drop to attach pictures' : 'Drop to attach picture details'

  return <div
    className="inset-3d shrink-0 bg-card"
    onDragEnter={pictureDrop.props.onDragEnter}
    onDragOver={handleDragOver}
    onDragLeave={(event) => { if (event.currentTarget === event.target) setLegacyOver(false); pictureDrop.props.onDragLeave(event) }}
    onDrop={handleDrop}
  >
    <Resizer orientation="y" onDelta={onResize} onEnd={onResized} className="absolute inset-x-0 top-0 z-20 h-1.5 -translate-y-1/2" />
    {dragOver ? <div className="pointer-events-none absolute inset-1 z-10 flex items-center justify-center rounded-lg border-2 border-dashed border-primary bg-primary/5 text-small font-medium text-primary">{dropLabel}</div> : null}
    <ErrorLine variant="inline" message={steerError} className="mb-2" />
    {props.composerTop}
    {/* the command menu floats above the composer like the app's other menus */}
    {suggested.length
      ? <div className="absolute right-3 bottom-full left-3 z-20 mb-1 overflow-hidden rounded-md border border-border bg-popover text-small text-popover-foreground shadow-lg">
          <ul id={listboxId} role="listbox" aria-label="Commands" className="p-1">
            {suggested.map(({ command, word, matched }, index) => <li key={command.name} id={`${listboxId}-${command.name}`} role="option" aria-selected={index === active}>
              <button type="button" tabIndex={-1} onMouseEnter={() => setActive(index)} onMouseDown={(event) => event.preventDefault()} onClick={() => runCommand(command.name)}
                className={cn('flex w-full items-baseline gap-2 rounded-sm px-2 py-1.5 text-left', index === active ? 'bg-accent text-accent-foreground' : 'hover:bg-accent/50')}>
                <span className="shrink-0 font-mono"><span className="text-muted-foreground">/</span>{matched ? <><span className="font-semibold text-primary">{word.slice(0, matched.length)}</span>{word.slice(matched.length)}</> : word}</span>
                {/* the command's other names (the one typed is shown first) */}
                {[command.name, ...(command.aliases ?? [])].filter((name) => name !== word).map((name) => <span key={name} className="shrink-0 font-mono text-[10px] text-muted-foreground">/{name}</span>)}
                <span className="min-w-0 flex-1 truncate text-muted-foreground">{command.description}</span>
              </button>
            </li>)}
          </ul>
          <p className="border-t border-border px-2.5 py-1 text-[10px] text-muted-foreground">↑↓ choose · Enter runs · Tab completes · Esc closes</p>
        </div>
      : /^\/\S*$/.test(text.trim()) && text.trim() !== '/' ? <p className="mb-2 px-1 text-[10px] text-muted-foreground">No commands</p> : null}
    <div ref={box} style={height ? { height } : undefined} className="flex flex-col">
      <Textarea ref={input} aria-label={`Message ${addressed(props.assistantName)}`} value={text} maxLength={props.maxLength} rows={3} placeholder={props.running ? (props.onSteer ? 'Steer it (Alt+Enter) or queue a new request (Enter)…' : 'Working… a new request waits its turn') : props.placeholder}
        role={suggested.length ? 'combobox' : undefined} aria-expanded={suggested.length > 0} aria-controls={suggested.length ? listboxId : undefined}
        aria-activedescendant={suggested.length ? `${listboxId}-${suggested[active]?.command.name}` : undefined}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={(event) => {
          if (event.nativeEvent.isComposing) return
          if (suggested.length) {
            if (event.key === 'ArrowDown') { event.preventDefault(); setActive((index) => (index + 1) % suggested.length); return }
            if (event.key === 'ArrowUp') { event.preventDefault(); setActive((index) => (index - 1 + suggested.length) % suggested.length); return }
            if (event.key === 'Tab') { event.preventDefault(); runCommand(suggested[active].command.name); return }
            if (event.key === 'Escape') { event.preventDefault(); setDismissed(true); return }
          }
          if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault()
            if (suggested.length) { runCommand(suggested[active].command.name); return }
            void send(text, event.altKey)
          }
        }}
        className={cn('resize-none rounded-none border-0 bg-transparent px-3 pt-3 text-ui leading-relaxed shadow-none focus-visible:ring-0', height ? 'min-h-0 flex-1' : 'min-h-16 max-h-48')} />
      <div className="flex h-10 shrink-0 items-center gap-2 border-t border-border/60 bg-muted/60 dark:bg-black/20 px-3">
        {props.composerTools}
        {/* one line that never wraps (the whole of it on hover); while the agent works the placeholder and the buttons say it */}
        {props.running ? <span className="flex-1" /> : <span className="min-w-0 flex-1 truncate text-[10px] text-muted-foreground" title={hint}>{hint}</span>}
        {props.running ? <Button size="sm" variant="outline" className="shrink-0" aria-label={`Stop ${addressed(props.assistantName)}`} title="Stops this turn and every request waiting (finished images stay)" disabled={props.busy} onClick={props.onStop}><Square className="size-3 fill-current" />Stop</Button> : null}
        {props.onSteer ? <Button size="sm" variant="outline" className="shrink-0" aria-label={`Steer ${addressed(props.assistantName)}`} title="Alt+Enter: the agent reads it before its next step" disabled={!text.trim()} onClick={() => void send(text, true)}><Navigation className="size-3" />Steer</Button> : null}
        <Button size="icon-sm" className="shrink-0" aria-label={props.running ? `Queue for ${addressed(props.assistantName)}` : `Send to ${addressed(props.assistantName)}`} title={props.running ? 'Enter: queued, it runs after this turn' : 'Enter: send'} disabled={(props.busy && !suggested.length) || !text.trim()} onClick={() => void send()}><ArrowUp className="size-4" /></Button>
      </div>
    </div>
  </div>
}))

export const AgentChat = forwardRef<ComposerHandle, AgentChatProps>(function AgentChat(props, ref) {
  const policies = usePolicies()
  const { ownerId, messages, memory, turn, running, busy } = props
  const end = useRef<HTMLDivElement>(null)
  const scroll = useRef<HTMLDivElement>(null)
  const follow = useRef(true)
  const composer = useRef<ComposerHandle>(null)
  useImperativeHandle(ref, () => ({ setText: (value: string) => composer.current?.setText(value) }), [])
  // a waiting request sent to the running turn instead: it is steered first, then taken out of the queue
  const runningTurnId = turn?.running ? turn.id : null
  const steerQueued = useCallback(async (message: AgentMessage) => {
    await props.onSteer!(runningTurnId!, message.content)
    // the running turn has it now: the waiting copy leaves the conversation (the steer shows in the turn's log)
    props.onCancelQueued(message.id, true)
  }, [runningTurnId, props.onSteer, props.onCancelQueued])
  const steerRunning = useCallback((text: string) => props.onSteer!(runningTurnId!, text), [runningTurnId, props.onSteer])
  const row: RowProps = { activityIcons: props.activityIcons, onShowImage: props.onShowImage, imageUrl: props.imageUrl, job: props.job, onOpenLink: props.onOpenLink, subagents: props.subagents, toolViews: props.toolViews, toolSummaries: props.toolSummaries, onStale: props.onStale, workProgress: props.workProgress }
  const openState = useRememberedOpenStore()
  useEffect(() => { follow.current = true }, [ownerId])
  // follows the newest step as it grows (its thinking or answer), not every live update
  const tail = turn?.trace?.at(-1)
  const tailSize = !tail ? 0 : tail.kind === 'model' ? (tail.reasoning?.length ?? 0) + tail.text.length : tail.kind === 'ask' ? tail.reasoning.length + tail.text.length : tail.kind === 'tool' ? (tail.output?.length ?? 0) : 0
  useEffect(() => { if (follow.current) end.current?.scrollIntoView({ block: 'nearest' }) },
    [messages.length, turn?.response, turn?.activity.length, turn?.trace?.length, turn?.reasoning.length, tail?.id, tailSize, turn?.phase, props.job?.progress?.value])
  const persistedReply = Boolean(turn && messages.some((message) => message.role === 'assistant' && message.runId === turn.id))
  const turnShown = Boolean(turn && messages.some((message) => message.runId === turn.id))
  const Intro = props.intro.icon
  const commands = props.commands ?? []

  return <OpenStateProvider value={openState}><div className="flex h-full min-h-0 flex-col">
    <div className="inset-3d shrink-0">
      <ModelChip name={props.assistantName} model={props.model} running={running} onNewChat={props.onNewChat} onBuiltFrom={props.onBuiltFrom} onChooseModel={props.onChooseModel} />
      {props.status}
      <ContextMeter context={props.context} turnTokens={turn?.running ? Math.ceil(turn.contextTokens / 512) * 512 : 0} running={running} />
    </div>
    <div className="inset-3d flex min-h-0 flex-1 flex-col"><div ref={scroll} onScroll={() => { if (scroll.current) follow.current = scroll.current.scrollHeight - scroll.current.scrollTop - scroll.current.clientHeight < policies.ui.scroll.conversationFollowPx }} className="min-h-0 flex-1 overflow-y-auto px-4 py-4">
      {!messages.length && !turn
        ? <div className="flex min-h-48 flex-col items-start justify-center gap-3">
            <div className="rounded-xl border border-primary/20 bg-primary/5 p-2.5"><Intro className="size-5 text-primary" /></div>
            <div><h3 className="font-sans text-ui font-medium">{props.intro.title}</h3><p className="mt-2 text-ui leading-relaxed whitespace-pre-line text-muted-foreground">{props.intro.text}</p></div>
            <div className="flex flex-wrap gap-1.5">{props.intro.suggestions.map((suggestion) => <button key={suggestion} type="button" onClick={() => composer.current?.setText(suggestion)} className="rounded-full border border-border px-2.5 py-1 text-small text-muted-foreground hover:border-primary/50 hover:text-primary">{suggestion}</button>)}</div>
          </div>
        : null}
      <div className="space-y-5">
        {memory.summary ? <MemoryNote summary={memory.summary} compactedAt={memory.compactedAt} /> : null}
        {/* Only the row the live turn belongs to gets it and the running image: every streamed word or progress step is a new
            object, and handing it to every row would re-render the whole conversation each time. */}
        {messages.map((message) => {
          const owns = Boolean(turn && message.runId === turn.id)
          return <MessageRow key={message.id} message={message} assistantName={props.assistantName} busy={busy} running={running}
            liveTurn={owns ? turn : null} persistedReply={persistedReply} agentError={owns ? props.agentError : null} renderAttachments={props.renderAttachments}
            onRetry={props.onRetry} onDelete={props.onDelete} onCancelQueued={props.onCancelQueued} onSteerQueued={runningTurnId && props.onSteer && message.status === 'queued' ? steerQueued : undefined} {...row} job={owns ? props.job : null} />
        })}
        {turn && !turnShown ? <TurnBlock turn={turn} persisted={persistedReply} agentError={props.agentError} {...row} /> : null}
      </div>
      <div ref={end} />
    </div></div>
    <Composer ref={composer} assistantName={props.assistantName} running={running} busy={busy} placeholder={props.placeholder} hint={props.hint}
      maxLength={policies.validation.longTextChars} commands={commands} onCommand={props.onCommand} onSend={props.onSend} onStop={props.onStop}
      onSteer={runningTurnId && props.onSteer ? steerRunning : undefined}
      composerTop={props.composerTop} composerTools={props.composerTools} draft={props.draft}
      onAttachDrag={props.onAttachDrag} imagesSeen={props.imagesSeen} />
  </div></OpenStateProvider>
})
