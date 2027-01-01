import { CircleAlert, LoaderCircle } from 'lucide-react'
import { useEffect, useRef } from 'react'
import { progressText } from '~/components/image-runs/run-progress'
import { Progress } from '~/components/ui/progress'
import { duration } from '~/lib/format'
import { useNow } from '~/lib/hooks/use-now'
import type { AgentActivity, AgentToolDraft, AgentTraceEntry, AgentTurn } from '~/lib/agents/types'
import type { ImageJob } from '~/lib/image-runs/types'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'

/**
 * What a running turn is doing right now, in one line: the image being made (its ComfyUI stage and steps), the action in
 * progress (a judge looking, a download with its bytes), a tool call still waiting, or the model thinking or writing; how
 * long it has taken, and when anything last changed. A turn with no visible change for `ui.stallNoticeMs` says what it is
 * waiting on and what that usually means, so a slow step never looks like a hang and a hang never looks like progress.
 */

export type NowStatus = {
  kind: 'image' | 'action' | 'tool' | 'thinking' | 'writing' | 'waiting'
  label: string
  detail: string | null
  since: number
  progress: { done: number; total: number | null } | null
  /** Who is doing it: the agent, or a subagent (`scout`). */
  agent: string | null
}

const lastRunning = (activity: AgentActivity[]) => [...activity].filter((item) => item.status === 'running').sort((a, b) => b.at - a.at)
const words = (text: string) => text.trim() ? text.trim().split(/\s+/).length : 0

/** The turn's model as a name: "meta · muse-spark-1.3-contributor" from the turn's "provider/model". */
const modelName = (model: string) => model.replace(/\s*\/\s*/, ' · ')
/** Which request of its lane a model entry is: the agent's own, or one task's. */
const requestNumber = (trace: AgentTraceEntry[], entry: AgentTraceEntry) => trace.filter((item) => item.kind === 'model' && item.at <= entry.at && (entry.task ? item.task === entry.task : !item.agent)).length
const tokens = (value: number) => value >= 1000 ? `${(value / 1000).toFixed(value >= 100000 ? 0 : 1)}k` : String(value)
/** A tool call being written, in words: "Writing write script · 4 scenes · 16 shots · 23.4k characters". */
const draftLabel = (draft: AgentToolDraft) => {
  const lists = Object.entries(draft.items).filter(([path]) => (path.match(/\[\]/g)?.length ?? 0) <= 1).slice(0, 3).map(([path, count]) => `${count} ${(path.split('.').at(-1) ?? path).replace(/_/g, ' ')}`)
  return [`Writing ${draft.name ? draft.name.replace(/_/g, ' ') : 'a tool call'}`, ...lists, `${tokens(draft.characters)} characters`].join(' · ')
}

/** What a running subagent task is doing right now ("Script writer · request 2 sent to meta · muse…, nothing back yet"), or null. */
export function subagentNow(trace: AgentTraceEntry[], subagents: Record<string, string> = {}, model = ''): { who: string; doing: string; text: string; usingModel: boolean; waiting: boolean } | null {
  const running = trace.filter((entry) => entry.kind === 'task' && entry.status === 'running').map((entry) => entry.task ?? entry.id)
  for (const task of running.reverse()) {
    const last = trace.findLast((entry) => entry.task === task && entry.kind !== 'task')
    if (!last) continue
    const who = last.agent ? subagents[last.agent] ?? last.agent : 'A subagent'
    const said = (doing: string, usingModel: boolean, waiting: boolean) => ({ who, doing, text: `${who} · ${doing}`, usingModel, waiting })
    if (last.kind === 'tool' && last.finishedAt === null) return said(`running ${last.name}`, false, false)
    if (last.kind === 'model') {
      const draft = last.drafts?.at(-1)
      if (draft) return said(draftLabel(draft).replace(/^Writing/, 'writing'), true, false)
      if (!last.answeringAt) return said(`request ${requestNumber(trace, last)} sent to ${model ? modelName(model) : 'the model'}, nothing back yet`, false, true)
      const count = words(last.reasoning ?? '')
      return said(last.text ? 'writing' : `thinking${count ? ` · ${count.toLocaleString()} words` : ''}`, true, false)
    }
  }
  return null
}

export function nowStatus(turn: AgentTurn, job: ImageJob | null | undefined, subagents: Record<string, string> = {}): NowStatus {
  if (turn.phase === 'queued') return { kind: 'waiting', label: 'Waiting for the agent runtime', detail: 'Another request of this session runs first, or Conductor is starting the turn.', since: turn.startedAt, progress: null, agent: null }
  if (turn.phase === 'compacting') return { kind: 'waiting', label: 'Summarizing the earlier conversation', detail: null, since: turn.startedAt, progress: null, agent: null }
  if (job?.running) {
    return {
      kind: 'image', label: `Image: ${job.stage}`, detail: job.progress ? progressText(job.progress) : null, since: job.startedAt,
      progress: job.progress ? { done: job.progress.value, total: job.progress.max } : null, agent: null,
    }
  }
  const running = lastRunning(turn.activity)[0]
  if (running) {
    const who = running.agent ? subagents[running.agent] ?? running.agent : null
    return { kind: 'action', label: running.label, detail: running.detail, since: running.at, progress: running.progress ?? null, agent: who }
  }
  const trace = turn.trace ?? []
  const model = modelName(turn.model)
  const helper = subagentNow(trace, subagents, turn.model)
  // the agent's own open tool call: a helper it waits for leads the line, with the call it waits in
  const waiting = trace.findLast((entry): entry is Extract<AgentTraceEntry, { kind: 'tool' }> => entry.kind === 'tool' && entry.finishedAt === null && !entry.agent)
  if (waiting) {
    return helper
      ? { kind: 'tool', label: helper.doing, detail: `The agent waits for the ${helper.who.toLowerCase()}'s report (${waiting.name}).`, since: waiting.at, progress: null, agent: helper.who }
      : { kind: 'tool', label: `Running ${waiting.name}`, detail: null, since: waiting.at, progress: null, agent: null }
  }
  const step = trace.findLast((entry) => entry.kind === 'model' && !entry.agent)
  const since = step?.at ?? turn.startedAt
  if (step?.kind === 'model' && !step.answeringAt && !step.text && turn.reasoningAt + turn.reasoning.length <= step.reasoningAt) {
    // the agent's request is out and nothing is back: the model reads it, or answers another request first
    const sent = `Request ${requestNumber(trace, step)} sent to ${model}, nothing back yet`
    const reads = `${model} reads the whole prompt (about ${tokens(turn.contextTokens)} tokens) before its first word, and a model that does not stream answers only when it is done.`
    return helper?.usingModel
      ? { kind: 'waiting', label: sent, detail: `${reads} Meanwhile the ${helper.who.toLowerCase()} is ${helper.doing}; a local model answers one request at a time.`, since, progress: null, agent: null }
      : helper?.waiting
        ? { kind: 'waiting', label: sent, detail: `${reads} The ${helper.who.toLowerCase()}'s ${helper.doing.replace(/, nothing back yet$/, '')} is out too.`, since, progress: null, agent: null }
        : { kind: 'waiting', label: sent, detail: reads, since, progress: null, agent: null }
  }
  const draft = step?.kind === 'model' ? step.drafts?.at(-1) : undefined
  if (draft) return { kind: 'writing', label: draftLabel(draft), detail: draft.last ? `Now writing ${draft.last.key.replace(/_/g, ' ')}: “${draft.last.text}”` : helper?.text ?? null, since, progress: null, agent: null }
  if (step?.kind === 'model' && step.text) return { kind: 'writing', label: `Writing · ${model}`, detail: helper?.text ?? null, since, progress: null, agent: null }
  return { kind: 'thinking', label: `Thinking · ${model}`, detail: helper?.text ?? null, since, progress: null, agent: null }
}

/** The thinking of the agent's newest model step: its own (a step keeps it), else the turn's (logs from before). */
function stepThinking(turn: AgentTurn): string {
  const step = turn.trace?.findLast((entry) => entry.kind === 'model' && !entry.agent)
  return step?.kind === 'model' && step.reasoning !== undefined ? step.reasoning : turn.reasoning
}

/** Everything a viewer would see move: when this changes the turn is alive. */
export function turnSignature(turn: AgentTurn, job: ImageJob | null | undefined): string {
  return [
    turn.phase, turn.reasoning.length, stepThinking(turn).length, turn.response.length, turn.trace?.length ?? 0,
    // a subagent's reasoning is kept clipped, so its tail (not its length) shows it still moving
    turn.trace?.map((entry) => entry.kind === 'tool' ? `${entry.finishedAt ?? ''}` : entry.kind === 'task' ? entry.status : entry.kind === 'model' ? `${entry.text.length}:${entry.answeringAt ?? ''}:${entry.reasoning?.slice(-24) ?? ''}:${entry.drafts?.map((one) => one.characters).join('/') ?? ''}` : entry.kind === 'ask' ? `${entry.finishedAt ?? ''}:${entry.reasoning.slice(-24)}` : '').join(','),
    turn.activity.map((item) => `${item.status}:${item.detail ?? ''}:${item.progress?.done ?? ''}`).join(','),
    job ? `${job.phase}:${job.stage}:${job.progress?.value ?? ''}` : '',
  ].join('|')
}

/**
 * When `signature` last changed (the time it was first seen as it is now). Kept in a ref, not state set from an effect:
 * that would add a second update after every live update's commit, which React 19 counts toward its nested-update limit.
 */
export function useLastChange(signature: string): number {
  const last = useRef<{ signature: string; at: number } | null>(null)
  if (last.current?.signature !== signature) last.current = { signature, at: Date.now() }
  return last.current.at
}

/** What a long silence usually means for what the turn is doing. */
function stallHint(status: NowStatus): string {
  if (status.kind === 'image') {
    if (/load/i.test(status.label)) return 'ComfyUI is loading a model. The first image after switching models can take several minutes; it continues on its own.'
    if (/queue/i.test(status.label)) return 'The image is waiting in ComfyUI\'s queue behind other work.'
    return 'ComfyUI has not reported progress. It may be busy or stuck: Stop ends this request (finished images stay).'
  }
  if (status.kind === 'action' && /download/i.test(status.label)) return 'The download has not moved. The scout gives up waiting after a few minutes; the download stays in Models › Downloads.'
  if (status.kind === 'action' && /judg/i.test(status.label)) return 'The judge (the agent\'s own model) is still looking at the image; a local model can take a while.'
  if (status.kind === 'thinking' || status.kind === 'writing') return 'The model has sent nothing more. A local model may be busy with another request or loading; Stop ends this request.'
  if (status.kind === 'waiting' && status.label.startsWith('Request ')) return 'Nothing has come back for this request. A model that does not stream sends its whole answer at once, a slow one takes minutes, and a dead one never answers; Stop ends this request.'
  if (status.kind === 'tool' && status.agent) return `The ${status.agent.toLowerCase()} has not moved. Its own steps show under the call above; Stop ends this request.`
  return 'Nothing has changed for a while. It may still be working; Stop ends this request (finished work stays).'
}

/**
 * The turn's current action: what, how far, how long, and a calm notice when nothing has moved for a while. Each time a
 * stall window passes with no change it asks `onStale` to read the turn again, so a lost live update can never leave the
 * view frozen on an old state. `shownElsewhere`: kinds the surrounding view already shows as they run (the chat's running image and
 * action rows), shown here only once they stall.
 */
export function NowLine({ turn, job, subagents, className, onStale, shownElsewhere, workProgress }: { turn: AgentTurn; job?: ImageJob | null; subagents?: Record<string, string>; className?: string; onStale?: () => void; shownElsewhere?: NowStatus['kind'][]; workProgress?: string }) {
  const policies = usePolicies()
  const now = useNow(turn.running)
  const status = nowStatus(turn, job, subagents)
  const changed = useLastChange(`${turnSignature(turn, job)}|${status.kind === 'tool' && status.label === 'Running wait' ? workProgress ?? '' : ''}`)
  const quiet = now - changed
  const stalled = turn.running && quiet > policies.ui.stallNoticeMs
  const window = stalled ? Math.floor(quiet / policies.ui.stallNoticeMs) : 0
  useEffect(() => { if (window > 0) onStale?.() }, [window]) // eslint-disable-line react-hooks/exhaustive-deps
  const fraction = status.progress?.total ? Math.min(1, status.progress.done / status.progress.total) : null
  if (!turn.running || (!stalled && shownElsewhere?.includes(status.kind))) return null
  return <div role="status" className={cn('rounded-md border px-2.5 py-2 text-small', stalled ? 'border-amber-500/40 bg-amber-500/5' : 'border-border bg-muted/30', className)}>
    <div className="flex items-center gap-2">
      {stalled ? <CircleAlert className="size-3.5 shrink-0 text-amber-600 dark:text-amber-400" /> : <LoaderCircle className="size-3.5 shrink-0 animate-spin text-primary" />}
      <span className="min-w-0 flex-1 break-words">
        {status.agent ? <span className="mr-1.5 rounded bg-emerald-500/10 px-1 text-[9px] font-medium tracking-wide text-emerald-700 uppercase dark:text-emerald-400">{status.agent}</span> : null}
        {status.label}{status.kind === 'thinking' && stepThinking(turn).trim() ? <span className="text-muted-foreground"> · {stepThinking(turn).trim().split(/\s+/).length} words of thinking</span> : null}
      </span>
      <span className="shrink-0 font-mono text-[10px] tabular-nums text-muted-foreground" title="How long this step has taken">{duration(now - status.since)}</span>
    </div>
    {status.detail ? <p className="mt-0.5 break-words pl-5.5 text-[11px] text-muted-foreground">{status.detail}</p> : null}
    {status.progress ? <Progress fraction={fraction} size="sm" className="mt-1.5 ml-5.5 w-auto" /> : null}
    {stalled ? <p className="mt-1.5 pl-5.5 text-[11px] text-amber-700 dark:text-amber-300">No change for {duration(quiet)}. {stallHint(status)}</p>
      : quiet > 15_000 ? <p className="mt-0.5 pl-5.5 text-[10px] text-muted-foreground">last change {duration(quiet)} ago</p> : null}
  </div>
}
