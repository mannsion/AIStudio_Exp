import {
  Brain, ChevronRight, CircleAlert, CircleSlash, Compass, ExternalLink, Gavel, ImageIcon, LoaderCircle, MessageSquareText, Repeat, Sparkles, Wrench, type LucideIcon,
} from 'lucide-react'
import { type ComponentType, memo, type ReactNode, useEffect, useMemo, useRef, useState } from 'react'
import { progressText } from '~/components/image-runs/run-progress'
import { Progress } from '~/components/ui/progress'
import { duration } from '~/lib/format'
import { useNow } from '~/lib/hooks/use-now'
import type { AgentActivity, AgentToolDraft, AgentTraceEntry, AgentTurn, AgentTurnRecord } from '~/lib/agents/types'
import type { ImageJob } from '~/lib/image-runs/types'
import { parseTraceJson } from '~/lib/agents/trace-json'
import { cn } from '~/lib/utils'
import { useOpen } from './open-state'
import { ReplyText } from './reply-text'

/**
 * One request's turn, inline in the chat, as a compact timeline that shows what matters and folds the rest: a header
 * ("Worked for 2m 10s · 6 actions · 4 images", the images as thumbnails), then one line per step — the model's thinking
 * ("Thought for 12s", its live tail while it thinks), each tool call in plain words with the images it made, the
 * one-off questions a tool asked (a rating with its score), a helper's task (a subagent) as one line under the call that
 * started it — what it does now while it works, the start of its report once done, its steps when opened —, and the user's
 * steering. Every line opens to the whole of it: the thinking, the tool's input and result. Loop images and learn
 * attempts gather in their own lines ("Image 3 of 8 · 7/10"). A running turn starts open with its current step live; a
 * finished one starts closed. Open and closed choices are remembered (open-state.tsx).
 */

/** How a feature shows one of its tools' results (a search's hits, a verdict); the raw result stays underneath. */
export type ToolResultView = ComponentType<{ output: Record<string, unknown>; input: Record<string, unknown>; onOpenLink?: (route: string) => void }>

/**
 * A feature's one-line account of a tool call ("Generated “fox in snow”", "Switched to Krea 2 · …"), from its input and
 * result (null while it runs); null falls back to the tool's name and main input.
 */
/**
 * `activity`: what the call has recorded so far (a download's label names the model it fetches). `draft`: the call while the model
 * is still writing it (its input is not there yet; its lists are counted as they stream), for a line such as "Writing the script ·
 * 4 scenes · 16 shots so far".
 */
export type ToolSummary = (call: { input: Record<string, unknown>; output: Record<string, unknown> | null; running: boolean; error: boolean; activity: readonly { label: string; status: string; detail?: string | null; progress?: { done: number; total: number | null } | null }[]; draft?: AgentToolDraft }) => string | null

export type TurnDetail = Pick<AgentTurn, 'phase' | 'model' | 'startedAt' | 'contextTokens' | 'activity'> & {
  running: boolean
  finishedAt: number | null
  reasoning: string
  reasoningAt: number
  trace: AgentTraceEntry[] | null
  response: string
  error: string | null
}

export function liveDetail(turn: AgentTurn): TurnDetail {
  return { ...turn, trace: turn.trace ?? [], reasoningAt: turn.reasoningAt ?? 0 }
}

export function savedDetail(record: AgentTurnRecord, response: string, error: string | null): TurnDetail {
  return {
    phase: record.phase, model: record.model, startedAt: record.startedAt, finishedAt: record.finishedAt, contextTokens: record.contextTokens, activity: record.activity,
    running: false, reasoning: record.reasoning ?? '', reasoningAt: record.reasoningAt ?? 0, trace: record.trace ?? null, response, error,
  }
}

export type TurnLogProps = {
  /** Names this log's remembered open/closed choices: the request's run id. */
  logId: string
  detail: TurnDetail
  job?: ImageJob | null
  activityIcons: Record<string, LucideIcon>
  onShowImage?: (imageId: string) => void
  imageUrl?: (imageId: string) => string | null
  /** Opens a model-store page an action is about (the Model Library at that page). */
  onOpenLink?: (route: string) => void
  /** How the agent's subagents are named (`scout` → "Model scout"). */
  subagents?: Record<string, string>
  /** How a feature shows its tools' results, by tool name. */
  toolViews?: Record<string, ToolResultView>
  /** A feature's one-line account of its tool calls, by tool name. */
  toolSummaries?: Record<string, ToolSummary>
}

type Model = Extract<AgentTraceEntry, { kind: 'model' }>
type Tool = Extract<AgentTraceEntry, { kind: 'tool' }>
type Ask = Extract<AgentTraceEntry, { kind: 'ask' }>
type Task = Extract<AgentTraceEntry, { kind: 'task' }>
type Steer = Extract<AgentTraceEntry, { kind: 'steer' }>

/** Which loop image or learn attempt a tool call's image was, and its score: from the tool's result (`step`), else its activity. */
type Marker = { loop?: { index: number; count: number | null }; attempt?: { index: number; best: number | null; target: number }; score?: number }

/** A helper's task (a subagent) with its own steps. */
type TaskStep = { type: 'task'; key: string; entry: Task; steps: Step[] }
/** A tool call; `task` is the helper's task it started, shown under it. */
type ToolStep = {
  type: 'tool'; key: string; entry: Tool; input: Record<string, unknown>; output: Record<string, unknown> | null; activity: AgentActivity[]; asks: Ask[]; images: string[]; marker: Marker | null
  task: TaskStep | null
}
type Step =
  | { type: 'think'; key: string; entry: Model; reasoning: string; clipped: boolean; text: string; live: boolean; until: number | null; request: number }
  | ToolStep
  | { type: 'ask'; key: string; entry: Ask }
  | { type: 'steer'; key: string; entry: Steer }
  | TaskStep
type Group = { type: 'group'; key: string; marker: Marker | null; steps: Step[]; done: boolean }
type Item = Step | Group

const record = (value: unknown): Record<string, unknown> | null => value && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : null
const parse = (text: string | null) => text === null ? null : record(parseTraceJson(text).value)
const words = (text: string) => text.trim() ? text.trim().split(/\s+/).length : 0
const short = (text: string, max = 90) => { const flat = text.replace(/\s+/g, ' ').trim(); return flat.length > max ? `${flat.slice(0, max - 1)}…` : flat }

/** The images a tool call made: its finished activities' images, else the ids its result names (a log whose activity list was trimmed). */
function imagesOf(activity: AgentActivity[], output: Record<string, unknown> | null): string[] {
  const made = activity.filter((item) => item.status === 'done' && item.imageId && !item.agent && item.kind !== 'loop' && item.kind !== 'attempt' && item.kind !== 'feedback' && item.kind !== 'rate' && item.kind !== 'select' && item.kind !== 'look').map((item) => item.imageId!)
  if (made.length || !output) return [...new Set(made)]
  const ids = [record(output.image), ...(Array.isArray(output.images) ? output.images.map(record) : [])].flatMap((item) => item && item.ok === true && typeof item.image === 'string' ? [item.image] : [])
  return [...new Set(ids)]
}

function markerOf(output: Record<string, unknown> | null, activity: AgentActivity[]): Marker | null {
  const step = record(output?.step)
  if (step && (record(step.loop) || record(step.attempt))) return step as Marker
  const item = activity.findLast((entry) => entry.loop || entry.attempt)
  return item ? { ...(item.loop ? { loop: item.loop } : {}), ...(item.attempt ? { attempt: item.attempt } : {}) } : null
}

function markerLabel(marker: Marker): string {
  const score = marker.score !== undefined ? ` · ${marker.score}/10` : ''
  if (marker.loop) return `${marker.loop.count === null ? `Image ${marker.loop.index}` : `Image ${marker.loop.index} of ${marker.loop.count}`}${score}`
  const attempt = marker.attempt!
  return `Attempt ${attempt.index}${score}${attempt.best !== null ? ` · best ${attempt.best}` : ''} · target ${attempt.target}`
}

/**
 * The turn as steps in order: the agent's own model steps, tool calls (each with the activity recorded while it ran, the
 * images it made and the questions it asked), subagent tasks holding their own steps, steering; loop images and learn
 * attempts gathered into groups closed by the marker their image carries.
 */
function timeline(detail: TurnDetail): { items: Item[]; unclaimed: AgentActivity[]; tools: number } {
  const trace = detail.trace ?? []
  // each lane (the agent's own steps, each subagent task's) in order, with every entry's place in it
  const lanes = new Map<string | null, AgentTraceEntry[]>()
  const place = new Map<AgentTraceEntry, number>()
  for (const entry of trace) {
    if (entry.kind === 'task') continue
    const key = entry.task ?? null
    const lane = lanes.get(key) ?? []
    if (!lanes.has(key)) lanes.set(key, lane)
    place.set(entry, lane.length)
    lane.push(entry)
  }
  const laneOf = (entry: AgentTraceEntry) => lanes.get(entry.task ?? null) ?? []
  // each tool call's activity: what its agent recorded while it ran, claimed in order so every action shows once
  const claimed = new Set<string>()
  const activityOf = new Map<AgentTraceEntry, AgentActivity[]>()
  const nextTool = new Map<AgentTraceEntry, AgentTraceEntry | null>()
  for (const lane of lanes.values()) {
    let later: AgentTraceEntry | null = null
    for (let index = lane.length - 1; index >= 0; index--) if (lane[index].kind === 'tool') { nextTool.set(lane[index], later); later = lane[index] }
  }
  const byTime = [...detail.activity].sort((a, b) => a.at - b.at)
  for (const entry of trace) {
    if (entry.kind !== 'tool') continue
    const next = nextTool.get(entry) ?? null
    const found = byTime.filter((item) => !claimed.has(item.id) && (item.agent ?? null) === (entry.agent ?? null) && item.at >= entry.at && (!next || item.at < next.at))
    for (const item of found) claimed.add(item.id)
    activityOf.set(entry, found)
  }
  const tools = new Set(trace.filter((entry): entry is Tool => entry.kind === 'tool').map((entry) => entry.id))
  const asks = new Map<string, Ask[]>()
  for (const entry of trace) if (entry.kind === 'ask' && entry.parent) asks.set(entry.parent, [...(asks.get(entry.parent) ?? []), entry])
  // the agent's own model steps in order, for logs that read a step's thinking from the turn's whole reasoning
  const ownModels = (lanes.get(null) ?? []).filter((item): item is Model => item.kind === 'model' && !item.agent)
  const modelPlace = new Map(ownModels.map((item, index) => [item, index] as const))
  // a helper's task belongs to the agent's own tool call that was running when it began (the call that started it): it shows
  // under that call, so the call and its helper's work are one line
  const starters = trace.filter((entry): entry is Tool => entry.kind === 'tool' && !entry.agent)
  const startedBy = new Map<AgentTraceEntry, Task>()
  const attached = new Set<string>()
  for (const entry of trace) {
    if (entry.kind !== 'task') continue
    const starter = starters.findLast((tool) => tool.at <= entry.at && (tool.finishedAt === null || tool.finishedAt >= entry.at) && !startedBy.has(tool))
    if (starter) { startedBy.set(starter, entry); attached.add(entry.id) }
  }

  const stepOf = (entry: AgentTraceEntry): Step | null => {
    const key = `${entry.kind}-${entry.id}-${entry.at}`
    if (entry.kind === 'model') {
      const lane = laneOf(entry)
      const at = place.get(entry) ?? 0
      const next = lane[at + 1] ?? null
      let movesOn = false
      for (let index = at + 1; index < lane.length && !movesOn; index++) movesOn = lane[index].kind === 'model' || lane[index].kind === 'tool'
      const live = detail.running && !movesOn
      // the final step's words are the reply, which the chat shows as the agent's message
      const reply = !detail.running && !movesOn
      let reasoning = (entry.reasoning ?? '').trim()
      let clipped = false
      if (entry.reasoning === undefined && !entry.agent) {
        // a log saved before steps kept their own thinking: the turn's reasoning from this step to the next
        const following = ownModels[(modelPlace.get(entry) ?? -1) + 1]
        const start = Math.max(0, entry.reasoningAt - detail.reasoningAt)
        const end = following ? Math.max(0, following.reasoningAt - detail.reasoningAt) : detail.reasoning.length
        reasoning = start < end ? detail.reasoning.slice(start, end).trim() : ''
        clipped = entry.reasoningAt < detail.reasoningAt && end > 0
      }
      const text = reply ? '' : entry.text.trim()
      if (!reasoning && !text && !live) return null
      // which request of its lane this is (the agent's own, or its helper's): "Request 3 sent to the model"
      const request = lane.slice(0, at + 1).filter((item) => item.kind === 'model').length
      return { type: 'think', key, entry, reasoning, clipped, text, live, until: next ? next.at : detail.finishedAt, request }
    }
    if (entry.kind === 'tool') {
      const activity = activityOf.get(entry) ?? []
      const output = parse(entry.output)
      const started = startedBy.get(entry)
      const task = started ? stepOf(started) : null
      return { type: 'tool', key, entry, input: parse(entry.input) ?? {}, output, activity, asks: asks.get(entry.id) ?? [], images: imagesOf(activity, output), marker: markerOf(output, activity), task: task?.type === 'task' ? task : null }
    }
    if (entry.kind === 'ask') return entry.parent && tools.has(entry.parent) ? null : { type: 'ask', key, entry }
    if (entry.kind === 'task') {
      const own = lanes.get(entry.id) ?? []
      return { type: 'task', key, entry, steps: own.flatMap((item) => { const step = stepOf(item); return step ? [step] : [] }) }
    }
    return { type: 'steer', key, entry }
  }

  const items: Item[] = []
  let open: Group | null = null
  for (const entry of trace) {
    if (entry.agent && entry.kind !== 'task') continue
    if (entry.kind === 'task' && attached.has(entry.id)) continue
    const step = stepOf(entry)
    if (!step) continue
    if (open) open.steps.push(step)
    else items.push(step)
    // a group closes when its image's tool call has finished (its result carries the score); the activity's marker
    // arrives earlier, while the rating and attribution still run, and a closed group is never drawn again
    const marker = step.type === 'tool' && step.entry.finishedAt !== null ? step.marker : null
    if (marker && open) {
      open.marker = marker
      open.done = true
      const more = marker.loop ? marker.loop.count === null || marker.loop.index < marker.loop.count : true
      open = more ? { type: 'group', key: `group-${step.key}`, marker: null, steps: [], done: false } : null
      if (open) items.push(open)
    }
    if (step.type === 'tool' && (step.entry.name === 'loop' || step.entry.name === 'learn') && !step.entry.error && step.output?.ok !== false && step.entry.output !== null && !open) {
      open = { type: 'group', key: `group-${step.key}`, marker: null, steps: [], done: false }
      items.push(open)
    }
  }
  return {
    items: items.filter((item) => item.type !== 'group' || item.steps.length),
    unclaimed: detail.activity.filter((item) => !claimed.has(item.id) && item.kind !== 'loop' && item.kind !== 'attempt'),
    tools: tools.size,
  }
}

type Context = Omit<TurnLogProps, 'detail' | 'logId'> & { detail: TurnDetail; now: number; id: (key: string) => string }

/** One line of the timeline: an icon, what happened in plain words, how long it took; it opens to `children` when there are any. */
function Line({ id, icon: Icon, tone = 'default', title, meta, inline, preview, children, defaultOpen = false, spin = false }: {
  id: string; icon: LucideIcon; tone?: 'default' | 'user' | 'error' | 'muted' | 'accent'; title: ReactNode; meta?: ReactNode; inline?: ReactNode; preview?: ReactNode; children?: ReactNode; defaultOpen?: boolean; spin?: boolean
}) {
  const [open, setOpen] = useOpen(id, defaultOpen)
  const expandable = Boolean(children)
  const head = <>
    <span className={cn('mt-px flex size-4 shrink-0 items-center justify-center', tone === 'error' ? 'text-destructive' : tone === 'user' || tone === 'accent' ? 'text-primary' : 'text-muted-foreground')}>
      {spin ? <LoaderCircle className="size-3.5 animate-spin text-primary" /> : <Icon className="size-3.5" />}
    </span>
    <span className={cn('min-w-0 flex-1 break-words', tone === 'error' && 'text-destructive', tone === 'muted' && 'text-muted-foreground')}>{title}</span>
    {meta ? <span className="shrink-0 font-mono text-[10px] tabular-nums text-muted-foreground">{meta}</span> : null}
    {expandable ? <ChevronRight className={cn('mt-0.5 size-3 shrink-0 text-muted-foreground transition-transform', open && 'rotate-90')} /> : <span className="size-3 shrink-0" />}
  </>
  return <li className="min-w-0">
    {expandable
      ? <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="flex w-full items-start gap-2 rounded px-1 py-0.5 text-left text-small hover:bg-muted/50">{head}</button>
      : <div className="flex items-start gap-2 px-1 py-0.5 text-small">{head}</div>}
    {!open && preview ? <div className="mt-1 mb-1 ml-7">{preview}</div> : null}
    {inline ? <div className="mt-1 mb-1 ml-7">{inline}</div> : null}
    {open && children ? <div className="mt-1 mb-2 ml-7 space-y-2 border-l border-border pl-3">{children}</div> : null}
  </li>
}

/** One image the turn made; one deleted since (yeeted in a gallery review) shows as an empty tile. */
function Thumb({ src, size, onShow }: { src: string; size: 'sm' | 'md'; onShow: () => void }) {
  const [gone, setGone] = useState(false)
  const box = cn('shrink-0 overflow-hidden rounded border border-border', size === 'sm' ? 'size-9' : 'size-16')
  if (gone) return <span className={cn(box, 'border-dashed bg-muted/40')} title="This image was deleted" />
  return <button type="button" onClick={(event) => { event.stopPropagation(); onShow() }} title="Show this image" className={cn(box, 'hover:border-primary')}>
    <img src={src} alt="" loading="lazy" onError={() => setGone(true)} className="size-full object-cover" />
  </button>
}

function Thumbs({ images, imageUrl, onShowImage, size = 'md' }: { images: string[]; imageUrl?: (id: string) => string | null; onShowImage?: (id: string) => void; size?: 'sm' | 'md' }) {
  if (!images.length || !imageUrl) return null
  const shown = images.slice(0, size === 'sm' ? 10 : 6)
  return <div className="flex flex-wrap items-center gap-1.5">
    {shown.map((image) => {
      const src = imageUrl(image)
      return src ? <Thumb key={image} src={src} size={size} onShow={() => onShowImage?.(image)} /> : null
    })}
    {images.length > shown.length ? <span className="text-[10px] text-muted-foreground">+{images.length - shown.length}</span> : null}
  </div>
}

function Score({ score }: { score: number }) {
  return <span className={cn('ml-1.5 inline-block rounded px-1 font-mono text-[10px] font-semibold tabular-nums', score >= 8 ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-400' : score >= 6 ? 'bg-primary/15 text-primary' : score >= 4 ? 'bg-amber-500/15 text-amber-700 dark:text-amber-400' : 'bg-destructive/15 text-destructive')}>{score}/10</span>
}

/** A model step's thinking: its live tail while it thinks, all of it when opened. */
function ThinkingText({ text, clipped, live }: { text: string; clipped: boolean; live: boolean }) {
  const box = useRef<HTMLParagraphElement>(null)
  useEffect(() => { if (live && box.current) box.current.scrollTop = box.current.scrollHeight }, [text, live])
  return <p ref={box} className="max-h-96 overflow-y-auto whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed text-muted-foreground">
    {clipped ? '… ' : ''}{text}{live ? <span className="ml-0.5 inline-block h-3 w-1 animate-pulse bg-primary align-middle" /> : null}
  </p>
}

/** The newest lines of a live thought, so a running step shows it is moving without opening it. */
function LiveTail({ text }: { text: string }) {
  const lines = text.trim().split('\n').filter((line) => line.trim())
  const tail = lines.slice(-3).join('\n')
  if (!tail) return null
  return <p className="line-clamp-3 whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed text-muted-foreground/80">{tail.length > 360 ? `…${tail.slice(-360)}` : tail}</p>
}

function ThinkLine({ step, context }: { step: Extract<Step, { type: 'think' }>; context: Context }) {
  const { entry, reasoning, live, text } = step
  const end = live ? context.now : step.until
  const thoughtEnd = !live && entry.answeringAt && end ? Math.min(entry.answeringAt, end) : end
  const took = thoughtEnd ? duration(Math.max(1000, thoughtEnd - entry.at)) : null
  // a request with nothing back yet says which request went to which model; the agent's own says how much it sent
  const sent = live && !reasoning && !entry.answeringAt
  // a tool call the model is writing: counted as it streams, so a long call (a whole script) never looks like a hang
  const draft = live ? entry.drafts?.findLast((one) => !one.done) ?? entry.drafts?.at(-1) ?? null : null
  const title = live
    ? draft ? draftLine(draft, context) : reasoning ? `Thinking · ${words(reasoning).toLocaleString()} words` : entry.answeringAt ? 'Writing' : sentWords(step, context)
    : reasoning ? `Thought${took ? ` for ${took}` : ''}` : 'Wrote'
  const prompt = !entry.agent && context.detail.contextTokens > 0 ? ` (about ${tokens(context.detail.contextTokens)} tokens)` : ''
  return <Line id={context.id(step.key)} icon={Brain} tone={live ? 'accent' : 'muted'} spin={live && (!reasoning || Boolean(draft))} title={title}
    meta={live ? duration(context.now - entry.at) : null}
    preview={!live && reasoning && !draft ? <LiveTail text={reasoning} /> : undefined}
    inline={<>
      {sent ? entry.live
        ? <p className="text-[11px] text-muted-foreground"><span className="text-foreground">{entry.live.text}</span> · {duration(Math.max(0, context.now - entry.live.at))} ago · prompt{prompt}</p>
        : <p className="text-[11px] text-muted-foreground">Nothing back yet: the model reads the whole prompt{prompt} before its first word, and one that does not stream answers only when it is done.</p> : null}
      {draft?.last ? <p className="line-clamp-2 break-words text-[11px] text-muted-foreground">Now writing {draft.last.key ? <span className="font-mono text-[10px]">{draft.last.key.replace(/_/g, ' ')}</span> : null} “{draft.last.text}”</p> : null}
      {live && reasoning && !draft ? <LiveTail text={reasoning} /> : null}{text ? <ReplyText text={text} className="text-small text-foreground" /> : null}
    </>}>
    {reasoning ? <ThinkingText text={reasoning} clipped={step.clipped} live={live} /> : null}
  </Line>
}

/** A token count as the header shows it: 15.9k. */
const tokens = (value: number) => value >= 1000 ? `${(value / 1000).toFixed(value >= 100000 ? 0 : 1)}k` : String(value)

/** A list's last name in the singular for one item: "1 scene", "1 entity". */
const singular = (word: string) => word.endsWith('ies') ? `${word.slice(0, -3)}y` : word.endsWith('ses') ? word.slice(0, -2) : word.endsWith('s') && !word.endsWith('ss') ? word.slice(0, -1) : word

/** A draft's lists in words, the top two levels in the order they began: "2 entities · 4 scenes · 16 shots". */
export function draftCounts(draft: AgentToolDraft): string[] {
  return Object.entries(draft.items).filter(([path]) => (path.match(/\[\]/g)?.length ?? 0) <= 1).slice(0, 4).map(([path, count]) => {
    const word = (path.split('.').at(-1) ?? path).replace(/\[\]$/, '').replace(/_/g, ' ')
    return `${count.toLocaleString()} ${count === 1 ? singular(word) : word}`
  })
}

/** The call a step is writing, in one line: the feature's words when it has them, else the tool's name with its lists counted, and its size so far. */
function draftLine(draft: AgentToolDraft, context: Pick<Context, 'toolSummaries'>): string {
  const own = context.toolSummaries?.[draft.name]?.({ input: {}, output: null, running: true, error: false, activity: [], draft })
  const lead = own ?? [`Writing ${draft.name ? draft.name.replace(/_/g, ' ') : 'a tool call'}`, ...draftCounts(draft)].join(' · ')
  return `${lead} · ${tokens(draft.characters)} characters`
}

/** A tool call's input: a prompt stands out, other fields as compact key/value chips. */
function ToolInput({ input, raw }: { input: Record<string, unknown>; raw: string }) {
  const entries = Object.entries(input)
  if (!entries.length) return raw.trim() && raw !== '{}' && !raw.trim().startsWith('{') ? <pre className="whitespace-pre-wrap break-words font-mono text-[11px] text-muted-foreground">{raw}</pre> : null
  const prompts = entries.filter(([key, item]) => typeof item === 'string' && /prompt|instruction|text|message|theme|goal|task/i.test(key) && item.length > 40)
  const rest = entries.filter(([key]) => !prompts.some(([name]) => name === key))
  const show = (value: unknown) => typeof value === 'string' ? value : JSON.stringify(value)
  return <div className="space-y-1.5">
    {prompts.map(([key, item]) => <div key={key}>
      <p className="text-[10px] font-medium tracking-wide text-muted-foreground uppercase">{key.replace(/_/g, ' ')}</p>
      <p className="mt-0.5 whitespace-pre-wrap break-words rounded border-l-2 border-primary/40 bg-muted/40 py-1 pr-2 pl-2.5 text-small leading-relaxed">{item as string}</p>
    </div>)}
    {rest.length ? <div className="flex flex-wrap gap-1">
      {rest.map(([key, item]) => <span key={key} className="max-w-full truncate rounded bg-muted px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground" title={show(item)}>{key}: {show(item)}</span>)}
    </div> : null}
  </div>
}

/** A part of a line's details that stays folded until asked for: the raw result, what a helper was asked. */
function Folded({ label, children }: { label: string; children: ReactNode }) {
  return <details className="group">
    <summary className="flex cursor-pointer list-none items-center gap-1 text-[10px] text-muted-foreground hover:text-foreground">
      <ChevronRight className="size-3 transition-transform group-open:rotate-90" />{label}
    </summary>
    <div className="mt-1">{children}</div>
  </details>
}

function RawResult({ text, value }: { text: string; value: unknown }) {
  return <Folded label="Raw result">
    <pre className="max-h-72 overflow-auto whitespace-pre-wrap break-words rounded bg-muted/40 p-2 font-mono text-[11px] text-muted-foreground">{value === undefined ? text : JSON.stringify(value, null, 2)}</pre>
  </Folded>
}

/** A tool's name as words, with its main input: "use model · krea2/redcraft". */
function fallbackSummary(name: string, input: Record<string, unknown>): string {
  const words = name.replace(/_/g, ' ')
  const main = Object.values(input).find((value): value is string => typeof value === 'string' && value.trim().length > 0)
  return main ? `${words[0].toUpperCase()}${words.slice(1)} · ${short(main, 60)}` : `${words[0].toUpperCase()}${words.slice(1)}`
}

/** What an ask answered, in a word or two: a rating's score, else nothing. */
const askScore = (entry: Ask) => { const value = parse(entry.text); return typeof value?.score === 'number' ? value.score : null }

function AskLine({ entry, context, nested = false }: { entry: Ask; context: Context; nested?: boolean }) {
  const running = entry.finishedAt === null && context.detail.running
  const score = askScore(entry)
  const value = parse(entry.text)
  return <Line id={context.id(`ask-${entry.id}`)} icon={Gavel} tone={entry.error ? 'error' : nested ? 'muted' : 'default'} spin={running}
    title={<>{entry.label}{running ? (entry.reasoning ? ` · thinking, ${words(entry.reasoning).toLocaleString()} words` : '…') : null}{score !== null ? <Score score={score} /> : null}</>}
    meta={running ? duration(context.now - entry.at) : entry.finishedAt ? duration(entry.finishedAt - entry.at) : null}
    inline={running && entry.reasoning ? <LiveTail text={entry.reasoning} /> : undefined}>
    {entry.reasoning ? <div><p className="text-[10px] font-medium tracking-wide text-muted-foreground uppercase">Thinking</p><ThinkingText text={entry.reasoning} clipped={false} live={running} /></div> : null}
    {entry.text ? <div><p className="text-[10px] font-medium tracking-wide text-muted-foreground uppercase">{entry.error ? 'Failed' : 'Answer'}</p>
      {value ? <pre className="mt-0.5 max-h-72 overflow-auto whitespace-pre-wrap break-words rounded bg-muted/40 p-2 font-mono text-[11px] text-muted-foreground">{JSON.stringify(value, null, 2)}</pre>
        : <p className={cn('mt-0.5 whitespace-pre-wrap break-words text-small', entry.error && 'text-destructive')}>{entry.text}</p>}</div> : null}
  </Line>
}

/** A tool call in plain words (the feature's summary, else its name and main input), whether it still runs and how it failed. */
function toolSummary(step: ToolStep, context: Context): { running: boolean; live: boolean; failure: string | null; summary: string } {
  const { entry, input, output, activity } = step
  const running = entry.finishedAt === null
  const live = running && context.detail.running
  const failure = entry.error ? entry.output ?? 'The tool failed.' : output?.ok === false && typeof output.error === 'string' ? output.error : null
  const summary = context.toolSummaries?.[entry.name]?.({ input, output: running ? null : output, running: live, error: Boolean(failure), activity }) ?? fallbackSummary(entry.name, input)
  return { running, live, failure, summary }
}

const helperName = (entry: Task, context: Context) => context.subagents?.[entry.agent ?? ''] ?? entry.agent ?? 'Helper'
/** The turn's model as a name: "meta · muse-spark-1.3-contributor" from the turn's "provider/model". */
export const modelName = (model: string) => model.replace(/\s*\/\s*/, ' · ')
/** A problem list a tool result carries (a script or a cut sent back): its sentences. */
const problemsOf = (output: Record<string, unknown> | null): string[] => Array.isArray(output?.problems) ? output.problems.filter((item): item is string => typeof item === 'string') : []

/** A live request with nothing back yet, in words: which request, to which model. */
const sentWords = (step: Extract<Step, { type: 'think' }>, context: Context) => `Request ${step.request} sent to ${modelName(context.detail.model)}`

/** One step in a few words: what a helper's line says it is doing. */
function stepWords(step: Step, context: Context): string {
  switch (step.type) {
    case 'think': {
      const draft = step.live ? step.entry.drafts?.at(-1) : undefined
      if (draft) return draftLine(draft, context)
      return step.live ? step.reasoning ? `Thinking · ${words(step.reasoning).toLocaleString()} words` : step.entry.answeringAt ? 'Writing' : `${sentWords(step, context)}, nothing back yet` : step.text ? short(step.text, 90) : 'Thought'
    }
    case 'tool': return toolSummary(step, context).summary
    case 'ask': return step.entry.label
    case 'task': return helperName(step.entry, context)
    case 'steer': return 'Your message'
  }
}

/**
 * A helper's task in one line: what it does now while it works (with its name and model under the call that started it: the
 * last thing it did, then what it is on now, "Script sent back · 4 problems · 2 tries left → thinking · 300 words"), else
 * the start of its report.
 */
function TaskGist({ step, context, named = false }: { step: TaskStep; context: Context; named?: boolean }) {
  const running = step.entry.status === 'running' && context.detail.running
  const last = step.steps.at(-1)
  if (running) {
    const lastTool = step.steps.findLast((item): item is ToolStep => item.type === 'tool' && item.entry.finishedAt !== null)
    const before = last && last.type === 'think' && lastTool ? toolSummary(lastTool, context).summary : null
    // what it does wraps (never cut off); its model is a second, smaller line
    return <div className="text-[11px] text-muted-foreground">
      <p className="line-clamp-3 break-words">
        {named ? <><span className="text-foreground/80">{helperName(step.entry, context)}</span> · </> : null}
        {before ? <>{before} <span className="text-muted-foreground/60">→</span> </> : null}{last ? stepWords(last, context) : 'Starting…'}
      </p>
      {named ? <p className="truncate text-[10px] text-muted-foreground/70">on {modelName(context.detail.model)}</p> : null}
    </div>
  }
  // the report is Markdown: its first lines read as plain words here
  return step.entry.report ? <p className="line-clamp-2 text-[11px] text-muted-foreground">{step.entry.report.replace(/\*\*|__|`/g, '').replace(/^#+\s*/gm, '')}</p> : null
}

/** A helper's task opened: its steps, its report, and what it was asked (folded: it repeats the request). */
function TaskBody({ step, context }: { step: TaskStep; context: Context }) {
  const { entry } = step
  const running = entry.status === 'running' && context.detail.running
  return <>
    {step.steps.length ? <ol className="space-y-0.5">{step.steps.map((child) => <StepLine key={child.key} step={child} context={context} />)}</ol> : running ? <p className="flex items-center gap-2 text-[11px] text-muted-foreground"><LoaderCircle className="size-3 animate-spin" />Starting…</p> : null}
    {entry.report ? <div className="rounded-md bg-muted/40 p-2"><p className="text-[10px] font-medium tracking-wide text-muted-foreground uppercase">{entry.status === 'done' ? 'Report' : 'Ended'}</p><p className="mt-0.5 whitespace-pre-wrap break-words text-small leading-relaxed">{entry.report}</p></div> : null}
    <Folded label={`What ${helperName(entry, context)} was asked`}><p className="whitespace-pre-wrap break-words text-[11px] text-muted-foreground">{entry.text}</p></Folded>
  </>
}

function ToolLine({ step, context }: { step: ToolStep; context: Context }) {
  const { entry, input, output, activity, asks, images, task } = step
  const { running, live, failure, summary } = toolSummary(step, context)
  // the helper this call started, still at work
  const helping = task !== null && task.entry.status === 'running' && context.detail.running
  const Icon = context.activityIcons[entry.name] ?? context.activityIcons[activity[0]?.kind ?? ''] ?? Wrench
  const job = live && context.job?.running && activity.some((item) => item.status === 'running' && item.imageId === context.job!.outputId) ? context.job : null
  // a long step's own progress (a download, a helper agent's current step): its words in full and, when it counts, a bar
  const working = activity.find((item) => item.status === 'running' && (item.progress || (live && item.detail))) ?? null
  const progress = working?.progress ?? null
  const View = context.toolViews?.[entry.name]
  const score = step.marker?.score ?? (typeof output?.score === 'number' ? output.score : null)
  const problems = problemsOf(output)
  // what the line shows without opening: the images it made, a running image's steps, its questions, a failure
  const inline = <>
    {task ? <TaskGist step={task} context={context} named /> : null}
    {/* the running image's whole stage, wrapped (never cut off), with its sizes or steps and a bar */}
    {job ? <div className="space-y-1">
      <p className="flex items-start gap-1.5 text-[11px] text-muted-foreground"><ImageIcon className="mt-0.5 size-3 shrink-0 text-primary" /><span className="min-w-0 break-words">{job.stage}{job.progress ? ` · ${progressText(job.progress)}` : ''}</span></p>
      {job.progress && job.progress.max > 0 ? <Progress fraction={job.progress.value / job.progress.max} size="sm" className="ml-4.5 w-40 max-w-full" /> : null}
    </div> : null}
    {working && (progress?.total || working.detail) ? <div className="space-y-1">
      {working.detail ? <p className="break-words text-[11px] text-muted-foreground">{working.detail}</p> : null}
      {progress?.total ? <Progress fraction={progress.done / progress.total} size="sm" className="w-40 max-w-full" /> : null}
    </div> : null}
    <Thumbs images={images} imageUrl={context.imageUrl} onShowImage={context.onShowImage} />
    {asks.length ? <ul className="mt-1 space-y-0.5">{asks.map((ask) => <AskLine key={ask.id} entry={ask} context={context} nested />)}</ul> : null}
    {failure ? <p className="mt-0.5 text-[11px] text-destructive">{short(failure, 300)}</p> : null}
    {/* what a result sent back (a script, a cut): each problem, so the fix is visible without opening the line */}
    {problems.length ? <ul className="mt-0.5 space-y-0.5 border-l-2 border-amber-500/40 pl-2 text-[11px] text-muted-foreground">
      {problems.slice(0, 6).map((problem, index) => <li key={index} className="break-words">{problem}</li>)}
      {problems.length > 6 ? <li className="text-muted-foreground/70">+{problems.length - 6} more (open the line)</li> : null}
    </ul> : null}
  </>
  const hasInline = Boolean(job || progress?.total || working?.detail || images.length || asks.length || failure || problems.length || (task && (helping || task.entry.report)))
  const others = activity.filter((item) => !item.imageId || item.kind === 'select' || item.kind === 'look')
  const { value } = parseTraceJson(entry.output ?? '')
  return <Line id={context.id(step.key)} icon={failure ? CircleAlert : Icon} tone={failure ? 'error' : 'default'} spin={live || helping} defaultOpen={helping}
    title={<>{summary}{score !== null ? <Score score={score} /> : null}</>}
    meta={live ? duration(context.now - entry.at) : running ? 'stopped' : duration(entry.finishedAt! - entry.at)}
    inline={hasInline ? inline : undefined}>
    {task ? <TaskBody step={task} context={context} /> : <ToolInput input={input} raw={entry.input} />}
    {others.map((item) => <p key={item.id} className={cn('text-[11px]', item.status === 'failed' ? 'text-destructive' : 'text-muted-foreground')}>
      {item.label}{item.detail ? ` — ${item.detail}` : ''}
      {item.link && context.onOpenLink ? <button type="button" onClick={() => context.onOpenLink!(item.link!)} className="ml-1.5 inline-flex items-center gap-0.5 text-primary underline-offset-2 hover:underline"><ExternalLink className="size-3" />Model Library</button> : null}
    </p>)}
    {View && output && !failure ? <View output={output} input={input} onOpenLink={context.onOpenLink} /> : null}
    {entry.output !== null && parseTraceJson(entry.output).clipped ? <p className="text-[10px] text-muted-foreground">The log keeps the first part of this result; the agent read all of it.</p> : null}
    {entry.output !== null ? <RawResult text={entry.output} value={value} /> : null}
  </Line>
}

/** A helper's task no call of the agent's own started: its name and task, what it does now or its report, its steps when opened. */
function TaskLine({ step, context }: { step: TaskStep; context: Context }) {
  const { entry } = step
  const running = entry.status === 'running' && context.detail.running
  const state = running || entry.status === 'done' ? null : entry.status === 'running' ? 'stopped' : entry.status
  return <Line id={context.id(step.key)} icon={Compass} tone={entry.status === 'failed' ? 'error' : 'accent'} spin={running}
    title={<><span className="font-medium">{helperName(entry, context)}</span><span className="text-muted-foreground/70"> on {modelName(context.detail.model)}</span><span className="text-muted-foreground"> · {short(entry.text, 60)}</span>{state ? <span className="ml-1.5 text-[10px] text-muted-foreground">{state}</span> : null}</>}
    meta={running ? duration(context.now - entry.at) : entry.finishedAt ? duration(entry.finishedAt - entry.at) : null}
    inline={running || entry.report ? <TaskGist step={step} context={context} /> : undefined}>
    <TaskBody step={step} context={context} />
  </Line>
}

function StepLine({ step, context }: { step: Step; context: Context }) {
  switch (step.type) {
    case 'think': return <ThinkLine step={step} context={context} />
    case 'tool': return <ToolLine step={step} context={context} />
    case 'ask': return <AskLine entry={step.entry} context={context} />
    case 'task': return <TaskLine step={step} context={context} />
    case 'steer': return <li className="flex items-start gap-2 px-1 py-0.5 text-small">
      <MessageSquareText className="mt-px size-3.5 shrink-0 text-primary" />
      <span className="min-w-0 flex-1 whitespace-pre-wrap break-words rounded bg-muted/60 px-2 py-0.5">{step.entry.text}</span>
      <span className="shrink-0 text-[10px] text-muted-foreground">{step.entry.delivered ? 'read' : 'waiting'}</span>
    </li>
  }
}

/**
 * A loop image or learn attempt: its label, score and picture on one line; open while it is the one being made. A
 * finished one never changes, so it is not drawn again while the turn goes on (a long loop stays light).
 */
const GroupLine = memo(function GroupLine({ group, context, current }: { group: Group; context: Context; current: boolean }) {
  const images = group.steps.flatMap((step) => step.type === 'tool' ? step.images : [])
  const label = group.marker ? markerLabel(group.marker) : context.detail.running ? 'Next image' : 'Unfinished'
  const failed = group.steps.some((step) => step.type === 'tool' && (step.entry.error || step.output?.ok === false))
  return <Line id={context.id(group.key)} icon={Repeat} tone={failed && !group.marker ? 'error' : 'accent'} spin={current && context.detail.running} defaultOpen={current && context.detail.running}
    title={<span className="font-medium">{label}</span>}
    inline={images.length ? <Thumbs images={images} imageUrl={context.imageUrl} onShowImage={context.onShowImage} size="sm" /> : undefined}>
    <ol className="space-y-0.5">{group.steps.map((step) => <StepLine key={step.key} step={step} context={context} />)}</ol>
  </Line>
}, (prev, next) => prev.current === next.current && prev.group.key === next.group.key && prev.group.done && next.group.done
  && prev.group.steps.length === next.group.steps.length && prev.context.id === next.context.id && prev.context.imageUrl === next.context.imageUrl
  && prev.context.onShowImage === next.context.onShowImage && prev.context.toolViews === next.context.toolViews && prev.context.toolSummaries === next.context.toolSummaries)

/** Every image the turn made, in order (for the closed header). */
function turnImages(items: Item[]): string[] {
  const out: string[] = []
  const walk = (steps: readonly Item[]) => {
    for (const step of steps) {
      if (step.type === 'group') walk(step.steps)
      else if (step.type === 'tool') out.push(...step.images)
    }
  }
  walk(items)
  return [...new Set(out)]
}

const NONE = {}

export function TurnLog({ logId, detail, job, activityIcons, onShowImage, imageUrl, onOpenLink, subagents = NONE, toolViews = NONE, toolSummaries = NONE }: TurnLogProps) {
  const now = useNow(detail.running)
  // built once per state of the turn (a live update, a saved record), never on an unrelated render
  const { items, unclaimed, tools } = useMemo(() => timeline(detail), [detail])
  const id = useMemo(() => (key: string) => `${logId}:${key}`, [logId])
  const context: Context = useMemo(() => ({ detail, now, job, activityIcons, onShowImage, imageUrl, onOpenLink, subagents, toolViews, toolSummaries, id }),
    [detail, now, job, activityIcons, onShowImage, imageUrl, onOpenLink, subagents, toolViews, toolSummaries, id])
  const [open, setOpen] = useOpen(logId, detail.running)
  const images = useMemo(() => turnImages(items), [items])
  const legacy = detail.trace === null
  const elapsed = duration((detail.running ? now : detail.finishedAt ?? now) - detail.startedAt)
  const verb = detail.running ? (detail.phase === 'queued' ? 'Waiting to start' : detail.phase === 'compacting' ? 'Summarizing the earlier conversation' : 'Working') : detail.phase === 'complete' ? 'Worked' : detail.phase === 'cancelled' ? 'Stopped' : 'Failed'
  const counts = [tools ? `${tools} ${tools === 1 ? 'action' : 'actions'}` : '', images.length ? `${images.length} ${images.length === 1 ? 'image' : 'images'}` : ''].filter(Boolean).join(' · ')
  const lastGroup = [...items].reverse().find((item): item is Group => item.type === 'group')
  const unclaimedLines = unclaimed.map((item) => <li key={item.id} className="flex items-start gap-2 px-1 py-0.5 text-small">
    <span className="mt-px flex size-4 shrink-0 items-center justify-center text-muted-foreground">{item.status === 'running' ? <LoaderCircle className="size-3.5 animate-spin text-primary" /> : item.status === 'failed' ? <CircleAlert className="size-3.5 text-destructive" /> : item.status === 'cancelled' ? <CircleSlash className="size-3.5" /> : (() => { const Icon = activityIcons[item.kind] ?? Sparkles; return <Icon className="size-3.5" /> })()}</span>
    <span className={cn('min-w-0 flex-1 break-words', item.status === 'failed' && 'text-destructive')}>{item.label}{item.detail ? <span className="text-muted-foreground"> — {short(item.detail, 200)}</span> : null}</span>
    {item.imageId && item.status === 'done' && imageUrl?.(item.imageId) ? <Thumbs images={[item.imageId]} imageUrl={imageUrl} onShowImage={onShowImage} size="sm" /> : null}
  </li>)
  return <div className="min-w-0">
    <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} title={`${detail.model}${detail.contextTokens ? ` · ≈ ${detail.contextTokens.toLocaleString()} tokens of context` : ''}`}
      className="flex w-full items-center gap-2 rounded px-1 py-0.5 text-left text-small text-muted-foreground hover:bg-muted/50 hover:text-foreground">
      {detail.running ? <LoaderCircle className="size-3.5 shrink-0 animate-spin text-primary" /> : detail.phase === 'error' ? <CircleAlert className="size-3.5 shrink-0 text-destructive" /> : <Sparkles className="size-3.5 shrink-0" />}
      <span className="min-w-0 flex-1 truncate">{verb} {detail.running ? '' : detail.phase === 'complete' ? 'for ' : 'after '}{elapsed}{counts ? ` · ${counts}` : ''}</span>
      <ChevronRight className={cn('size-3 shrink-0 transition-transform', open && 'rotate-90')} />
    </button>
    {!open && images.length ? <div className="mt-1 ml-7"><Thumbs images={images} imageUrl={imageUrl} onShowImage={onShowImage} size="sm" /></div> : null}
    {open ? <ol className="mt-1 space-y-0.5">
      {legacy ? <li className="px-1 text-[11px] text-muted-foreground">This request ran before turns kept a detailed log; only its actions were saved.</li> : null}
      {items.map((item) => item.type === 'group'
        ? <GroupLine key={item.key} group={item} context={context} current={item === lastGroup && !item.done} />
        : <StepLine key={item.key} step={item} context={context} />)}
      {legacy && detail.reasoning.trim() ? <Line id={context.id('legacy-reasoning')} icon={Brain} tone="muted" title="Thinking"><ThinkingText text={detail.reasoning.trim()} clipped={false} live={false} /></Line> : null}
      {unclaimedLines}
      {detail.running && !items.length && !unclaimed.length ? <li className="flex items-center gap-2 px-1 text-small text-muted-foreground"><LoaderCircle className="size-3.5 animate-spin text-primary" />{detail.phase === 'queued' ? 'Waiting for the agent runtime…' : detail.phase === 'compacting' ? 'Summarizing the earlier conversation…' : 'Starting…'}</li> : null}
    </ol> : null}
  </div>
}
