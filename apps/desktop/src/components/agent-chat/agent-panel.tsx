import { useQuery, useQueryClient, type QueryClient } from '@tanstack/react-query'
import type { LucideIcon } from 'lucide-react'
import { type ComponentType, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Paperclip } from 'lucide-react'
import { Button } from '~/components/ui/button'
import {
  agentConversationQuery, agentLiveStateQuery, agentModelQuery, cancelQueuedAgentMessage, compactAgentConversation, deleteAgentMessage,
  getAgentContext, resetAgentConversation, retryAgentMessage, sendAgentMessage, steerAgentTurn, stopAgentSession,
} from '~/lib/agents/api'
import { getProfile } from '~/lib/agents/catalog'
import { LOST_TURN_GRACE_MS } from '~/lib/agents/lost-turns'
import { useCatalog } from '~/lib/catalog/context'
import { usePolicies } from '~/lib/policies/context'
import type { AppPolicies } from '~/lib/policies/schema'
import type { AgentActivity, AgentAttachment, AgentMessage } from '~/lib/agents/types'
import { AgentChat, type ComposerHandle } from './agent-chat'
import { withPictureChips } from './picture-chips'
import type { ToolResultView, ToolSummary } from './turn-log'
import { agentAttachmentKey, agentAttachmentPayload } from '~/plugins/registry/attachments'
import { errorMessage } from '~/lib/format'
import { saveAgentOverrides } from '~/lib/agents/self-api'
import { ErrorLine, InfoLine } from '~/components/ui/alert'
import { LoadingLine } from '~/components/ui/empty-state'

/**
 * The agent panel every screen uses: give it a profile's UI config and the
 * subject it works on, and it shows that session's conversation, live turn,
 * waiting requests and context, and sends, queues, stops and retries. What the
 * agent can do is decided by the profile (lib/agents/catalog.ts and
 * Settings › Agents), not by the screen.
 */
export type AttachedItem = AgentAttachment & { label: string }

/**
 * A slash command a feature offers in its agent panel: typing /<name> (or an
 * alias, or the only command starting with what was typed), optionally
 * followed by arguments ("/rule add fix the hands"), and Enter runs it
 * instead of sending. Typing `/` lists them in a dropdown (before any
 * arguments are typed). A command opens a `Dialog` (e.g. /config opening
 * settings), has a `run(args)` action (e.g. /reset), or both: `run` decides
 * per call, returning `'dialog'` to fall through to the `Dialog` (e.g.
 * `/memory` opens its dialog, `/memory clear` clears instead) or
 * `{ prefill }` to put text in the composer instead of running anything
 * (e.g. `/learn <skill>`). `Status` shows its current state above the
 * conversation and runs it when clicked (Dialog commands only).
 */
export type AgentPanelCommand = {
  name: string
  description: string
  /** Other words that also run this command, e.g. `clear`/`new` for `reset`. */
  aliases?: string[]
  Dialog?: ComponentType<{ profileId: string; open: boolean; onOpenChange: (open: boolean) => void }>
  Status?: ComponentType<{ profileId: string; onOpen: () => void }>
  run?: (args: string) => void | Promise<void> | 'dialog' | { prefill: string }
}

export type AgentPanelConfig = {
  profileId: string
  activityIcons: Record<string, LucideIcon>
  /** Preview image for a finished activity, or null for none. */
  onShowImage?: (imageId: string, subjectId: string) => void
  /** An image's address, for the pictures in the turn dialog. */
  imageUrl?: (imageId: string, subjectId: string) => string | null
  /** Opens a model-store page an action is about (the Model Library at that page). */
  onOpenLink?: (route: string) => void
  /** How the agent's subagents are named (`scout` → "Model scout"). */
  subagents?: Record<string, string>
  /** Views of the feature's tool results in the turn log, by tool name. */
  toolViews?: Record<string, ToolResultView>
  /** The feature's one-line account of its tool calls in the turn log, by tool name ("Generated “fox in snow”"). */
  toolSummaries?: Record<string, ToolSummary>
  intro: { icon: LucideIcon; title: string; text: string; suggestions: string[] }
  placeholder: string
  hint: string
  /** Lets the user attach images to a request (the components come from the feature that owns them). */
  attachments?: {
    Picker: ComponentType<{ open: boolean; onOpenChange: (open: boolean) => void; max: number; onPick: (items: AttachedItem[]) => void }>
    Chips: ComponentType<{ items: (AgentAttachment & { label?: string })[]; onRemove?: (key: string) => void; imagesSeen?: boolean }>
    label?: string
  }
  /** Shown above the conversation (e.g. a status card); the feature owns what it reads. */
  banner?: ComponentType<{ subjectId: string }>
  /** Words put in front of every request as it is sent and saved (H3Test: "[Video 2] ", the video it is about). */
  messagePrefix?: (subjectId: string) => string
  /** Inline card shown above the composer, e.g. a manual `learn` task's feedback card while it waits on the user. */
  ComposerBanner?: ComponentType<{ subjectId: string }>
  /** Runs once for each activity that finishes while the panel is open (e.g. show where a saved hero went). */
  onActivityDone?: (activity: AgentActivity, subjectId: string, queryClient: QueryClient, policies: AppPolicies) => void
  /** Slash commands the composer offers, besides the built-in `/reset`. */
  commands?: AgentPanelCommand[]
  /** The feature's hard stop: Stop ends the turn and everything the subject is doing (its stages, runs and engine jobs), not only the turn. */
  onStop?: (subjectId: string) => Promise<void>
}

/** Adds `items` to `current` up to `max`, skipping anything already attached (by {@link agentAttachmentKey}). Pure so it is testable without the panel's state. */
export function addAttachmentsUpTo<T extends AgentAttachment>(current: T[], items: T[], max: number): T[] {
  const next = [...current], keys = new Set(current.map(agentAttachmentKey))
  for (const item of items) {
    const key = agentAttachmentKey(item)
    if (!keys.has(key) && next.length < max) { keys.add(key); next.push(item) }
  }
  return next
}

/** Every panel's built-in `/reset` (aliases `clear`, `new`): starts a new chat, images stay in the gallery. */
function resetCommand(profileId: string, subjectId: string, busy: boolean, onReset: () => Promise<void>, onError: (message: string) => void): AgentPanelCommand {
  return {
    name: 'reset', description: 'Start a new chat (images stay)', aliases: ['clear', 'new'],
    run: async () => {
      if (busy) { onError('The agent is working; stop it before starting a new chat.'); return }
      await resetAgentConversation({ data: { profileId, subjectId } }).then(onReset, (cause) => onError(errorMessage(cause)))
    },
  }
}

/** Runs a command's dispatch for one piece of typed input: `run(args)` (falling through to its `Dialog` on
 * `'dialog'`, or prefilling the composer on `{ prefill }`), else opens its `Dialog` directly. */
function dispatchCommand(found: AgentPanelCommand, args: string, openDialog: () => void, prefill: (text: string) => void, onError: (message: string) => void) {
  if (!found.run) { if (found.Dialog) openDialog(); return }
  const result = found.run(args)
  if (!result) return
  // a command that saves something (`/rule add`, `/memory clear`) reports a failure where the panel shows errors
  if (typeof (result as Promise<unknown>).then === 'function') { (result as Promise<void>).catch((cause) => onError(errorMessage(cause))); return }
  if (result === 'dialog') { if (found.Dialog) openDialog(); return }
  if (typeof result === 'object' && 'prefill' in result) prefill(result.prefill)
}

/**
 * The session's live state for the screens around the panel (lock buttons while it works, send from elsewhere).
 * The conversation (messages, memory) is fetched once and refreshed on demand; while a turn runs, the live
 * turn/queue/job come from the lightweight {@link agentLiveStateQuery} (refetched on `agent.turn` events) instead of
 * re-reading the whole document on every change. When it reports nothing busy any more, the conversation is refetched once to
 * pick up the saved reply.
 */
export function useAgentSession(profileId: string, subjectId: string) {
  const queryClient = useQueryClient()
  const conversation = useQuery(agentConversationQuery(profileId, subjectId))
  const live = useQuery(agentLiveStateQuery(profileId, subjectId))
  const refresh = useCallback(() => Promise.all([
    queryClient.invalidateQueries({ queryKey: ['agent-conversation', profileId, subjectId] }),
    queryClient.invalidateQueries({ queryKey: ['agent-live', profileId, subjectId] }),
  ]), [profileId, queryClient, subjectId])

  // The live state going from busy to idle means the turn just finished (or emptied) elsewhere: pick up the saved reply.
  const wasBusy = useRef(false)
  useEffect(() => {
    const busyNow = Boolean(live.data)
    if (wasBusy.current && !busyNow) void queryClient.invalidateQueries({ queryKey: ['agent-conversation', profileId, subjectId] })
    wasBusy.current = busyNow
  }, [live.data, profileId, queryClient, subjectId])

  // A request still shown as waiting or running while nothing runs it: the server settles it once Conductor has no turn
  // for it (lost-turns.ts), so the conversation is read again until it does, never left looking underway.
  const stranded = !live.data && !conversation.data?.turn?.running && !conversation.data?.queued.length
    && Boolean(conversation.data?.messages.some((message) => message.role === 'user' && (message.status === 'pending' || message.status === 'queued')))
  useEffect(() => {
    if (!stranded) return
    const timer = setInterval(() => void queryClient.invalidateQueries({ queryKey: ['agent-conversation', profileId, subjectId] }), LOST_TURN_GRACE_MS)
    return () => clearInterval(timer)
  }, [stranded, profileId, queryClient, subjectId])

  const base = conversation.data
  const data = base ?{ ...base, turn: live.data ? live.data.turn : base.turn, queued: live.data ? live.data.queued : base.queued, job: live.data ? live.data.job : base.job } : base
  const view = { data, isError: conversation.isError, error: conversation.error }
  const send = useCallback(async (message: string, attachments: AgentAttachment[] = []) => {
    await sendAgentMessage({ data: { profileId, subjectId, message, ...(attachments.length ? { attachments: attachments.map(agentAttachmentPayload) } : {}) } })
    await refresh()
  }, [profileId, queryClient, refresh, subjectId])
  return {
    view,
    running: Boolean(data?.turn?.running),
    /** Running or with requests waiting. */
    busy: Boolean(data?.turn?.running || data?.queued.length),
    send,
    refresh,
  }
}

/**
 * Whether the agent works on a subject (a running turn or waiting requests), for screens that lock or refresh around it.
 * Unlike `useAgentSession` it re-renders only when that answer changes, never on each live update of the turn.
 */
export function useAgentBusy(profileId: string, subjectId: string): boolean {
  const live = useQuery({ ...agentLiveStateQuery(profileId, subjectId), select: (data) => data === null ? null : Boolean(data.turn?.running || data.queued.length) })
  const saved = useQuery({ ...agentConversationQuery(profileId, subjectId), select: (data) => Boolean(data?.turn?.running || data?.queued.length) })
  return live.data ?? saved.data ?? false
}

export function AgentPanel({ config, subjectId, draft, workProgress }: { config: AgentPanelConfig; subjectId: string; draft?: { text: string; at: number } | null; workProgress?: string }) {
  const catalog = useCatalog()
  const policies = usePolicies()
  const queryClient = useQueryClient()
  const composerRef = useRef<ComposerHandle>(null)
  const session = useAgentSession(config.profileId, subjectId)
  const model = useQuery(agentModelQuery(config.profileId, policies, subjectId))
  // this session's own model (null: back to the Settings › Agents choice); the next request runs on it
  const chooseModel = useCallback(async (choice: Parameters<NonNullable<import('./agent-chat').AgentChatProps['onChooseModel']>>[0]) => {
    await saveAgentOverrides({ data: { profileId: config.profileId, subjectId, model: choice } })
    await queryClient.invalidateQueries({ queryKey: ['agent-model', config.profileId, subjectId] })
  }, [config.profileId, subjectId, queryClient])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [picking, setPicking] = useState(false)
  const [attached, setAttached] = useState<AttachedItem[]>([])
  const [command, setCommand] = useState<string | null>(null)
  useEffect(() => { setAttached([]); setError(null) }, [subjectId])
  const view = session.view.data
  const profile = getProfile(config.profileId, catalog)

  // Each finished activity is announced once, also when it arrives with a later update.
  const announced = useRef(new Set<string>())
  useEffect(() => {
    if (!config.onActivityDone) return
    for (const item of view?.turn?.activity ?? []) {
      if (item.status !== 'done' || announced.current.has(item.id)) continue
      announced.current.add(item.id)
      config.onActivityDone(item, subjectId, queryClient, policies)
    }
  }, [view?.turn?.activity, config, subjectId, queryClient, policies])

  async function act<T>(operation: () => Promise<T>): Promise<T | undefined> {
    setBusy(true)
    setError(null)
    try {
      const result = await operation()
      await session.refresh()
      return result
    } catch (cause) {
      setError(errorMessage(cause))
      return undefined
    } finally {
      setBusy(false)
    }
  }

  // Everything the chat gets keeps its identity across live updates (callbacks read the latest values through a ref), so a
  // streamed word redraws the live turn only: not the composer, the status chips, the closed dialogs or older messages.
  const latest = useRef({ act, view, subjectId, attached, session })
  latest.current = { act, view, subjectId, attached, session }
  const onRetry = useCallback((message: AgentMessage) => { const { act, subjectId } = latest.current; void act(() => retryAgentMessage({ data: { profileId: config.profileId, subjectId, messageId: message.id } })) }, [config.profileId])
  const onDelete = useCallback((messageId: string) => { const { act, subjectId } = latest.current; void act(() => deleteAgentMessage({ data: { profileId: config.profileId, subjectId, messageId } })) }, [config.profileId])
  const onCancelQueued = useCallback((messageId: string, steered = false) => {
    const { act, view } = latest.current
    if (view?.queued.some((item) => item.messageId === messageId)) void act(() => cancelQueuedAgentMessage({ data: { sessionId: view.sessionId, messageId, steered } }))
  }, [])
  const onStop = useCallback(() => {
    const { act, view, subjectId } = latest.current
    // the feature's hard stop and the turn's together: neither waits on the other
    if (view) void act(() => Promise.all([stopAgentSession({ data: { sessionId: view.sessionId } }), config.onStop?.(subjectId)]))
  }, [config.onStop])
  const onSteer = useCallback(async (turnId: string, text: string) => { const { view } = latest.current; if (view) await steerAgentTurn({ data: { sessionId: view.sessionId, turnId, text } }) }, [])
  const onStale = useCallback(() => { void latest.current.session.refresh() }, [])
  const onShowImage = useMemo(() => config.onShowImage ? (imageId: string) => config.onShowImage!(imageId, latest.current.subjectId) : undefined, [config.onShowImage])
  const imageUrl = useMemo(() => config.imageUrl ? (imageId: string) => config.imageUrl!(imageId, latest.current.subjectId) : undefined, [config.imageUrl])
  // the feature's own chips, plus the shared `picture` kind's (a picture dragged in from anywhere)
  const OwnChips = config.attachments?.Chips
  const Chips = useMemo(() => config.attachments ? withPictureChips(OwnChips) : undefined, [config.attachments, OwnChips])
  const imagesSeen = model.data?.ok ? model.data.images : false
  const renderAttachments = useMemo(() => Chips ? (items: AgentAttachment[]) => <Chips items={items} imagesSeen={imagesSeen} /> : undefined, [Chips, imagesSeen])
  const Picker = config.attachments?.Picker
  const max = config.attachments ? policies.agents.attachments : 0
  const addAttachments = useCallback((items: AttachedItem[]) => setAttached((current) => addAttachmentsUpTo(current, items, max)), [max])
  const sessionBusy = session.busy
  const builtin = useMemo(() => resetCommand(config.profileId, subjectId, sessionBusy, async () => {
    setAttached([]); composerRef.current?.setText(''); await latest.current.session.refresh()
  }, setError), [config.profileId, subjectId, sessionBusy])
  const commands = useMemo(() => [builtin, ...(config.commands ?? [])], [builtin, config.commands])
  const commandList = useMemo(() => commands.map(({ name, description, aliases }) => ({ name, description, aliases })), [commands])
  // "Built from" in the header opens the panel's /agent (every panel has one: standardAgentCommands)
  const openBuiltFrom = useCallback(() => setCommand('agent'), [])
  const builtFrom = useMemo(() => commands.some((item) => item.name === 'agent' && item.Dialog) ? openBuiltFrom : undefined, [commands, openBuiltFrom])
  const latestCommands = useRef(commands)
  latestCommands.current = commands
  const onCommand = useCallback((name: string, args: string) => {
    const found = latestCommands.current.find((item) => item.name === name || item.aliases?.includes(name))
    if (!found) return
    dispatchCommand(found, args, () => setCommand(found.name), (text) => composerRef.current?.setText(text), setError)
  }, [])
  const onNewChat = useCallback(() => { void builtin.run!('') }, [builtin])
  const status = useMemo(() => commands.some((item) => item.Status) ? commands.map((item) => item.Status ? <item.Status key={item.name} profileId={config.profileId} onOpen={() => setCommand(item.name)} /> : null) : null, [commands, config.profileId])
  const messageCount = view?.messages.length ?? 0
  const through = view?.memory.through ?? ''
  const context = useMemo(() => ({
    queryKey: ['agent-context', config.profileId, subjectId, messageCount, through],
    load: () => getAgentContext({ data: { profileId: config.profileId, subjectId } }),
    compact: () => compactAgentConversation({ data: { profileId: config.profileId, subjectId } }),
    onCompacted: () => latest.current.session.refresh(),
  }), [config.profileId, subjectId, messageCount, through])
  const onSend = useCallback(async (text: string) => {
    // The request shows at once as pending and the composer clears; the server's answer replaces it, a refusal removes it.
    const { subjectId, attached: sent, session } = latest.current
    const typed = text
    text = `${config.messagePrefix?.(subjectId) ?? ''}${text}`
    const key = ['agent-conversation', config.profileId, subjectId]
    const pending = { id: `pending-${crypto.randomUUID()}`, role: 'user' as const, content: text, createdAt: Date.now(), status: 'pending' as const, ...(sent.length ? { attachments: sent.map(agentAttachmentPayload) } : {}) }
    queryClient.setQueryData<typeof view>(key, (current) => current && { ...current, messages: [...current.messages, pending] })
    setAttached([])
    setError(null)
    void sendAgentMessage({ data: { profileId: config.profileId, subjectId, message: text, ...(sent.length ? { attachments: sent.map(agentAttachmentPayload) } : {}) } })
      .catch((cause) => {
        queryClient.setQueryData<typeof view>(key, (current) => current && { ...current, messages: current.messages.filter((message) => message.id !== pending.id) })
        setAttached(sent)
        setError(errorMessage(cause))
        // The composer already cleared optimistically; put the text back now that the send failed.
        composerRef.current?.setText(typed)
      })
      .finally(() => { void session.refresh() })
    return true
  }, [config, queryClient])
  const composerTop = useMemo(() => config.ComposerBanner || (Chips && attached.length) ? <div className="mb-2 space-y-1">
    {config.ComposerBanner ? <config.ComposerBanner subjectId={subjectId} /> : null}
    {Chips && attached.length ? <div className="flex flex-wrap items-center gap-2"><Chips items={attached} onRemove={(key) => setAttached((current) => current.filter((item) => agentAttachmentKey(item) !== key))} imagesSeen={imagesSeen} /><span className="text-[10px] text-muted-foreground">{attached.length}/{max}</span></div> : null}
  </div> : null, [config.ComposerBanner, Chips, attached, imagesSeen, max, subjectId])
  const attachLabel = config.attachments?.label ?? 'Attach items'
  const composerTools = useMemo(() => Picker ? <Button size="icon-sm" variant="ghost" aria-label={attachLabel} title={attachLabel} disabled={attached.length >= max} onClick={() => setPicking(true)}><Paperclip className="size-4" /></Button> : null, [Picker, attachLabel, attached.length, max])

  if (!view) {
    return <div className="p-5">{session.view.isError ? <ErrorLine variant="inline" message={errorMessage(session.view.error)} /> : view === null ? <InfoLine className="p-0">This conversation no longer exists.</InfoLine> : <LoadingLine what="the conversation" />}</div>
  }

  return <div className="flex h-full min-h-0 flex-col">
    <ErrorLine variant="banner" message={error} onClear={() => setError(null)} className="m-2 shrink-0" />
    {config.banner ? <div className="shrink-0"><config.banner subjectId={subjectId} /></div> : null}
    <div className="min-h-0 flex-1">
      <AgentChat
        ref={composerRef}
        ownerId={view.sessionId}
        assistantName={profile?.name ?? 'Agent'}
        messages={view.messages}
        memory={view.memory}
        turn={view.turn}
        running={Boolean(view.turn?.running)}
        busy={busy}
        agentError={session.view.error}
        job={view.job}
        workProgress={workProgress}
        onSend={onSend}
        onStop={onStop}
        onRetry={onRetry}
        onDelete={onDelete}
        onCancelQueued={onCancelQueued}
        model={model}
        status={status}
        commands={commandList}
        onCommand={onCommand}
        onNewChat={onNewChat}
        onBuiltFrom={builtFrom}
        onChooseModel={chooseModel}
        onAttachDrag={config.attachments ? addAttachments : undefined}
        imagesSeen={imagesSeen}
        context={context}
        activityIcons={config.activityIcons}
        onShowImage={onShowImage}
        imageUrl={imageUrl}
        onOpenLink={config.onOpenLink}
        subagents={config.subagents}
        toolViews={config.toolViews}
        toolSummaries={config.toolSummaries}
        onStale={onStale}
        onSteer={onSteer}
        renderAttachments={renderAttachments}
        intro={config.intro}
        placeholder={config.placeholder}
        hint={config.hint}
        draft={draft}
        composerTop={composerTop}
        composerTools={composerTools}
      />
    </div>
    {/* mounted only while open: a closed picker or command dialog must not redraw with every live update */}
    {Picker && picking ? <Picker open={picking} onOpenChange={setPicking} max={max - attached.length}
      onPick={(items) => {
        try { addAttachments(items) } catch (cause) { setError(cause instanceof Error ? cause.message : 'This attachment could not be added.') }
      }} /> : null}
    {commands.map((item) => item.Dialog && command === item.name ? <item.Dialog key={item.name} profileId={config.profileId} open onOpenChange={(open) => setCommand(open ? item.name : null)} /> : null)}
  </div>
}
