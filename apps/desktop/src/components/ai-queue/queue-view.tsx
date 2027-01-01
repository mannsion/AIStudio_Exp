import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import { Link } from '@tanstack/react-router'
import { Check, ChevronDown, ListTodo, LoaderCircle, Square, X } from 'lucide-react'
import { type ReactNode, useState } from 'react'
import { RunProgress } from '~/components/image-runs/run-progress'
import { useNow } from '~/lib/hooks/use-now'
import { StatusBadge, type BadgeTone } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Tabs } from '~/components/ui/tabs'
import { Tooltip, TooltipContent, TooltipTrigger } from '~/components/ui/tooltip'
import type { QueueAction } from '~/lib/ai-queue/api'
import { stopAllCount, stopAllPlan } from '~/lib/ai-queue/stop-all'
import type { AgentSessionWork, ProxyAgentRun, ProxyLane, ProxyRequest, ProxySession, WorkQueue } from '~/lib/ai-queue/types'
import { cn } from '~/lib/utils'
import { usePolicies } from '~/lib/policies/context'
import {
  agentSessionIds, formatUsage, jobLaneLabel, workerDoing, workerOnGpu, groupRequestsByLane, isPendingAction, laneModeLabel, queueCounts, queueSummaryText,
  requestStateLabel, requestsForSession, requestTiming, turnActivityLabel, unassignedRequests,
  visibleAgents, visibleImages, visibleRequests, visibleRuns, type QueueFilter,
} from './queue-model'
import { ErrorLine } from '~/components/ui/alert'
import { duration } from '~/lib/format'

export type QueueViewProps = {
  data: WorkQueue
  onAction: (action: QueueAction) => void
  /** The action currently running on the server, if any; its button shows disabled/busy. */
  pending: QueueAction | null
}

/** Calm, distinct colors per request state; the same tones the rest of the app uses for status. */
const FILTERS = [{ id: 'active', label: 'Active' }, { id: 'all', label: 'All' }] as const satisfies readonly { id: QueueFilter; label: string }[]

const RUN_TONES: Record<string, BadgeTone> = { running: 'accent', failed: 'bad' }

const STATE_TONES: Record<ProxyRequest['state'], BadgeTone> = {
  queued: 'muted', running: 'accent', streaming: 'accent', done: 'good', failed: 'bad', cancelled: 'muted', dropped: 'warn',
}

function IconButton({ label, onClick, disabled, children, className }: { label: string; onClick: () => void; disabled?: boolean; children: ReactNode; className?: string }) {
  return <Tooltip>
    <TooltipTrigger asChild>
      <Button size="icon-sm" variant="ghost" aria-label={label} disabled={disabled} onClick={onClick} className={cn('size-6', className)}>{children}</Button>
    </TooltipTrigger>
    <TooltipContent>{label}</TooltipContent>
  </Tooltip>
}

/** One model request row: what issued it (its source) as the title, the provider and model beside it. */
function RequestRow({ request, onAction, pending, now }: {
  request: ProxyRequest
  onAction: (action: QueueAction) => void
  pending: QueueAction | null
  now: number
}) {
  const active = request.state === 'queued' || request.state === 'running' || request.state === 'streaming'
  const usage = formatUsage(request.usage)
  const timing = requestTiming(request, now, duration)
  const action: QueueAction = active ? { kind: 'cancel-request', requestId: request.id } : { kind: 'remove-request', requestId: request.id }
  // Narrow window: fields wrap onto their own lines. Once the window is wide enough, the row fits on one line (an error keeps its own line below).
  return <li className={cn('flex flex-wrap items-center gap-x-2 gap-y-1 rounded-md px-2 py-1.5 text-small odd:bg-muted/30', !request.error && '@sm:flex-nowrap')}>
    <StatusBadge state={request.state} tones={STATE_TONES} labels={{ [request.state]: requestStateLabel(request) }} className="shrink-0 tabular-nums" />
    <span className="min-w-0 truncate font-medium" title={request.source?.label ?? 'Unlabeled'}>{request.source?.label ?? 'Unlabeled'}</span>
    <span className="min-w-0 truncate text-muted-foreground">{request.provider}{request.model ? ` · ${request.model}` : ''}</span>
    <span className="ml-auto flex shrink-0 items-center gap-2 font-mono text-[10px] tabular-nums text-muted-foreground">
      {timing}
      {usage ? <span>{usage}</span> : null}
    </span>
    <IconButton
      label={active ? 'Cancel this request' : 'Forget this request'}
      disabled={isPendingAction(pending, action)}
      onClick={() => onAction(action)}
      className="shrink-0"
    >
      {active ? <Square className="size-3 fill-current" /> : <X className="size-3" />}
    </IconButton>
    {request.error ? <p className="w-full truncate text-[10px] text-destructive" title={request.error}>{request.error}</p> : null}
  </li>
}

function AgentCard({ agent, requests, sessions, onAction, pending }: {
  agent: AgentSessionWork
  requests: ProxyRequest[]
  sessions: ProxySession[]
  onAction: (action: QueueAction) => void
  pending: QueueAction | null
}) {
  const turn = agent.turn
  const now = useNow(Boolean(turn?.running))
  const canStop = Boolean(turn?.running) || agent.queued.length > 0
  const stopAction: QueueAction = { kind: 'stop-agent', sessionId: agent.sessionId }
  return <div className="rounded-lg border border-border bg-card p-2.5">
    <div className="flex items-center gap-2">
      <Link to={agent.href} className="min-w-0 flex-1 truncate text-small font-medium hover:text-primary">
        {agent.profileName} · {agent.subjectLabel}
      </Link>
      {canStop
        ? <Button size="xs" variant="outline" disabled={isPendingAction(pending, stopAction)} onClick={() => onAction(stopAction)}><Square className="size-3 fill-current" />Stop</Button>
        : null}
    </div>
    {turn
      ? <div className="mt-1.5 flex items-center gap-1.5 text-small">
          {turn.running ? <LoaderCircle className="size-3 shrink-0 animate-spin text-primary" /> : null}
          <span className="min-w-0 flex-1 truncate text-muted-foreground">{turnActivityLabel(turn)}</span>
          <span className="min-w-0 max-w-[45%] truncate font-mono text-[10px] text-muted-foreground" title={turn.model}>{turn.model}</span>
          <span className="shrink-0 font-mono text-[10px] tabular-nums text-muted-foreground">{duration((turn.finishedAt ?? now) - turn.startedAt)}</span>
        </div>
      : null}
    <ErrorLine variant="inline" message={turn?.error} className="mt-1" />
    {agent.queued.length
      ? <ul className="mt-1.5 space-y-1 border-t border-border/70 pt-1.5">
          {agent.queued.map((message) => {
            const cancelAction: QueueAction = { kind: 'cancel-queued', sessionId: agent.sessionId, messageId: message.messageId }
            return <li key={message.messageId} className="flex items-center gap-1.5 text-small text-muted-foreground">
              <span className="min-w-0 flex-1 truncate">Waiting: {message.text}</span>
              <IconButton label="Cancel this waiting message" disabled={isPendingAction(pending, cancelAction)} onClick={() => onAction(cancelAction)}><X className="size-3" /></IconButton>
            </li>
          })}
        </ul>
      : null}
    {requests.length
      ? <ul className="mt-1.5 space-y-0.5 border-t border-border/70 pt-1.5">
          {requests.map((request) => <RequestRow key={request.id} request={request} onAction={onAction} pending={pending} now={now} />)}
        </ul>
      : null}
  </div>
}

function ProxyRunRow({ run }: { run: ProxyAgentRun }) {
  const now = useNow(run.state === 'running')
  return <li className="px-2 py-1 text-small odd:bg-muted/30">
    <div className="flex items-center gap-2">
      <span className="min-w-0 flex-1 truncate">{run.agent}</span>
      <span className="min-w-0 max-w-[45%] truncate text-muted-foreground" title={run.model}>{run.model}</span>
      <StatusBadge state={run.state} tones={RUN_TONES} />
      <span className="shrink-0 font-mono text-[10px] tabular-nums text-muted-foreground">{duration((run.finishedAt ?? now) - run.startedAt)}</span>
    </div>
    {run.activity
      ? <p className="mt-0.5 flex items-center gap-1.5 text-[10px] text-muted-foreground"><LoaderCircle className="size-2.5 shrink-0 animate-spin" /><span className="min-w-0 truncate" title={run.activity}>{run.activity}</span></p>
      : null}
  </li>
}

function LaneChip({ lane }: { lane: ProxyLane }) {
  return <div className={cn('flex shrink-0 flex-col gap-0.5 rounded-md border border-border px-2.5 py-1.5 text-[10px]', !lane.enabled && 'opacity-50')}>
    <span className="font-medium">{lane.label}</span>
    <span className="text-muted-foreground">{laneModeLabel(lane)}</span>
    <span className="font-mono tabular-nums text-muted-foreground">{lane.running} running · {lane.queued} queued</span>
  </div>
}

function Empty() {
  return <EmptyState icon={ListTodo} title="Nothing running." className="m-4 flex-1 justify-center">Agent turns, model requests and image runs show up here.</EmptyState>
}

export function QueueView({ data, onAction, pending }: QueueViewProps) {
  const policies = usePolicies()
  const [filter, setFilter] = useState<QueueFilter>('active')
  const counts = queueCounts(data)
  const proxy = data.proxy
  const sessions = proxy.ok ? proxy.sessions : []
  const lanes = proxy.ok ? proxy.lanes : []
  const allRequests = proxy.ok ? proxy.requests : []
  const shownAgents = visibleAgents(data.agents, filter)
  const agentIds = agentSessionIds(data.agents)
  const flatRequests = visibleRequests(unassignedRequests(allRequests, agentIds), filter, policies.ui.queue.finishedRequests)
  const laneGroups = groupRequestsByLane(flatRequests, lanes)
  const images = visibleImages(data.images, filter, policies.ui.queue.finishedImages)
  const runs = visibleRuns(proxy.ok ? proxy.runs : [], filter)
  const now = useNow(images.some((image) => image.job.running))
  const isEmpty = shownAgents.length === 0 && flatRequests.length === 0 && images.length === 0 && runs.length === 0
  // everything a Stop everything would stop, whatever the filter shows
  const stopping = stopAllCount(stopAllPlan(data))

  return <div className="@container flex h-full min-h-0 flex-col">
    <div className="sticky top-0 z-10 shrink-0 space-y-2 border-b border-border bg-popover p-2.5">
      <div className="flex items-center gap-2">
        <p role="status" className="min-w-0 flex-1 truncate text-small font-medium">{queueSummaryText(counts)}</p>
        <Tabs ariaLabel="Show" variant="segmented" value={filter} onChange={setFilter} items={FILTERS} className="shrink-0" />
      </div>
      <div className="flex items-center gap-1.5">
        <DropdownMenu.Root>
          <DropdownMenu.Trigger asChild>
            <Button size="xs" variant="outline"><ChevronDown className="size-3" />Flush waiting</Button>
          </DropdownMenu.Trigger>
          <DropdownMenu.Portal>
            <DropdownMenu.Content align="start" sideOffset={4} className="z-50 min-w-44 rounded-md border border-border bg-popover p-1 text-ui shadow-lg">
              <DropdownMenu.Item className="flex cursor-default items-center gap-2 rounded px-2 py-1.5 text-small outline-none data-highlighted:bg-accent" onSelect={() => onAction({ kind: 'flush' })}>All providers</DropdownMenu.Item>
              {lanes.map((lane) => (
                <DropdownMenu.Item key={lane.provider} className="flex cursor-default items-center gap-2 rounded px-2 py-1.5 text-small outline-none data-highlighted:bg-accent" onSelect={() => onAction({ kind: 'flush', provider: lane.provider })}>
                  {lane.label} only
                </DropdownMenu.Item>
              ))}
            </DropdownMenu.Content>
          </DropdownMenu.Portal>
        </DropdownMenu.Root>
        <Button size="xs" variant="outline" disabled={isPendingAction(pending, { kind: 'clear-finished' })} onClick={() => onAction({ kind: 'clear-finished' })}>
          <Check className="size-3" />Clear finished
        </Button>
        <span className="min-w-0 flex-1" />
        <Tooltip>
          <TooltipTrigger asChild>
            {/* never `disabled` while idle: its tooltip says why there is nothing to stop */}
            <Button size="xs" variant={stopping > 0 ? 'destructive' : 'outline'} aria-disabled={stopping === 0} data-queue="stop-all"
              disabled={isPendingAction(pending, { kind: 'stop-all' })} onClick={() => { if (stopping > 0) onAction({ kind: 'stop-all' }) }}
              className={cn('shrink-0', stopping === 0 && 'cursor-default text-muted-foreground opacity-60 hover:bg-transparent')}>
              <Square className="size-3 fill-current" />Stop everything
            </Button>
          </TooltipTrigger>
          <TooltipContent side="bottom">
            {stopping > 0
              ? 'Stops every agent, every drawing, render and take, and every model request of this workspace. Nothing starts again by itself.'
              : 'Nothing is running or waiting.'}
          </TooltipContent>
        </Tooltip>
      </div>
      {!proxy.ok
        ? <ErrorLine variant="banner" message={`Proxy unreachable: ${proxy.error}`} />
        : lanes.length
          // Narrow window: lanes scroll sideways. Wide window: they wrap into a grid instead.
          ? <div className="flex gap-1.5 overflow-x-auto pb-0.5 @2xl:flex-wrap @2xl:overflow-visible">{lanes.map((lane) => <LaneChip key={lane.provider} lane={lane} />)}</div>
          : null}
    </div>

    <div className="min-h-0 flex-1 overflow-y-auto p-2.5">
      {isEmpty
        ? <Empty />
        : <div className="space-y-4">
            {shownAgents.length
              ? <section className="space-y-2">
                  <h3 className="text-[10px] font-medium tracking-wide text-muted-foreground uppercase">Agents</h3>
                  <div className="space-y-2">{shownAgents.map((agent) => (
                    <AgentCard key={agent.sessionId} agent={agent} requests={proxy.ok ? requestsForSession(allRequests, agent.sessionId) : []} sessions={sessions} onAction={onAction} pending={pending} />
                  ))}</div>
                </section>
              : null}

            {laneGroups.length
              ? <section className="space-y-2">
                  <h3 className="text-[10px] font-medium tracking-wide text-muted-foreground uppercase">Model requests</h3>
                  {/* Narrow window: one lane's requests per row. Wide window: two side by side. */}
                  <div className="grid grid-cols-1 gap-3 @2xl:grid-cols-2">
                    {laneGroups.map((group) => (
                      <div key={group.provider}>
                        <p className="px-2 text-[10px] text-muted-foreground">{group.label}</p>
                        <ul className="space-y-0.5">{group.requests.map((request) => <RequestRow key={request.id} request={request} onAction={onAction} pending={pending} now={now} />)}</ul>
                      </div>
                    ))}
                  </div>
                </section>
              : null}

            {runs.length
              ? <section className="space-y-2">
                  <h3 className="text-[10px] font-medium tracking-wide text-muted-foreground uppercase">Proxy agent runs</h3>
                  <ul className="space-y-0.5">{runs.map((run) => <ProxyRunRow key={run.id} run={run} />)}</ul>
                </section>
              : null}

            {data.engine.ok && (data.engine.workers.length > 0 || data.engine.lanes.some((lane) => lane.running || lane.queued))
              ? <section className="space-y-1">
                  <h3 className="text-[10px] font-medium tracking-wide text-muted-foreground uppercase">Engines</h3>
                  {data.engine.workers.length
                    ? <ul className="space-y-0.5">{data.engine.workers.map((view) => <li key={view.worker} className="text-small text-muted-foreground">
                        {workerOnGpu(view.worker, data.engine.ok ? data.engine.gpus : {})}: {workerDoing(view)}{view.video && data.engine.ok && data.engine.workers.length === 2 ? ' (video first)' : ''}
                      </li>)}</ul>
                    : null}
                  <ul className="space-y-0.5">{data.engine.lanes.filter((lane) => lane.running || lane.queued).map((lane) => <li key={lane.lane} className="flex justify-between text-small">
                    <span>{jobLaneLabel(lane.lane)}</span>
                    <span className="text-muted-foreground">{lane.running}/{lane.capacity} running · {lane.queued} queued</span>
                  </li>)}</ul>
                  {data.engine.jobs.filter((job) => job.state === 'queued').map((job) => {
                    const cancel: QueueAction = { kind: 'cancel-job', jobId: job.id }
                    return <div key={job.id} className="flex items-center justify-between text-small text-muted-foreground"><span>Queued image run</span><button type="button" className="underline" disabled={isPendingAction(pending, cancel)} onClick={() => onAction(cancel)}>Cancel</button></div>
                  })}
                </section>
              : null}

            {images.length
              ? <section className="space-y-2">
                  <h3 className="text-[10px] font-medium tracking-wide text-muted-foreground uppercase">Image runs</h3>
                  <div className="space-y-2">
                    {images.map((image) => {
                      const cancelAction: QueueAction = { kind: 'cancel-image', ownerKind: image.ownerKind, ownerId: image.job.ownerId }
                      // Conductor's job for this run (its id is the run's owner and output) says which container, so which GPU, runs it
                      const record = data.engine.ok ? data.engine.jobs.find((item) => item.id === `${image.job.ownerId}:${image.job.outputId}`) : undefined
                      return <div key={image.job.id}>
                        <div className="mb-1 flex items-baseline justify-between gap-2">
                          <Link to={image.href} className="truncate text-small font-medium hover:text-primary">{image.label}</Link>
                          {record?.worker ? <span className="shrink-0 text-[11px] text-muted-foreground">on {workerOnGpu(record.worker, data.engine.ok ? data.engine.gpus : {})}</span> : null}
                        </div>
                        <RunProgress job={image.job} compact cancelling={isPendingAction(pending, cancelAction)} onCancel={image.job.running ? () => onAction(cancelAction) : undefined} />
                      </div>
                    })}
                  </div>
                </section>
              : null}
          </div>}
    </div>
  </div>
}
