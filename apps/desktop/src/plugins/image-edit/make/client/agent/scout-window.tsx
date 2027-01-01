import { useQuery } from '@tanstack/react-query'
import { Boxes, Compass, Download, ExternalLink, FileText, LibraryBig, ListChecks, LoaderCircle, NotebookPen, NotebookText, Pin, Search, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Button } from '~/components/ui/button'
import { Progress } from '~/components/ui/progress'
import { duration } from '~/lib/format'
import { useNow } from '~/lib/hooks/use-now'
import { agentLiveStateQuery } from '~/lib/agents/api'
import type { AgentActivity, AgentTraceEntry } from '~/lib/agents/types'
import { modelLibraryNavigation } from '~/lib/plugins/capabilities/model-library'
import type { PluginHost } from '~/lib/plugins/host/contracts'
import { usePluginHost, usePluginHostState } from '~/lib/plugins/host/context'
import type { AppPolicies } from '~/lib/policies/schema'
import { cn } from '~/lib/utils'
import { imageSessionQuery } from '~/plugins/image-edit/make/client/api'
import { IMAGE_TOOL_VIEWS } from './tool-views'
import { parseTraceJson } from '~/lib/agents/trace-json'

/**
 * The model scout, watched live in a window beside the app: what the image agent asked it to find, every search, survey,
 * page, note and download as it happens, its report, and the Model Library itself following it to each page it reads (a click on a
 * step pins that page; Follow goes back to following). It reads the image agent's running turn, and its last finished
 * one once the turn is over. It opens only on /scout: the scout's steps show as lines in the agent's chat.
 */

export const SCOUT_WINDOW = 'image-scratchpad-scout'
const KIND_ICONS: Record<string, typeof Search> = {
  search: Search, catalog: LibraryBig, survey: ListChecks, 'store-page': FileText, library: Boxes, notes: NotebookText, note: NotebookPen, download: Download,
}

export function openScoutWindow(sessionId: string, policies: AppPolicies, host: PluginHost) {
  const size = policies.ui.windows.scout ?? { width: 1180, height: 760, minWidth: 640, minHeight: 400 }
  host.windows.open({
    id: SCOUT_WINDOW,
    title: 'Model scout',
    icon: Compass,
    group: SCOUT_WINDOW,
    size: { width: size.width, height: size.height },
    minSize: { width: size.minWidth, height: size.minHeight },
    content: <ScoutView sessionId={sessionId} />,
  })
}

type ScoutTurn = { running: boolean; trace: AgentTraceEntry[]; activity: AgentActivity[] }

/** The running turn while there is one, else the newest finished turn that used the scout. */
function useScoutTurn(sessionId: string): ScoutTurn | null {
  const live = useQuery(agentLiveStateQuery('image-scratchpad', sessionId)).data?.turn ?? null
  const session = useQuery(imageSessionQuery(sessionId)).data ?? null
  return useMemo(() => {
    if (live?.trace?.some((entry) => entry.agent === 'scout')) return { running: live.running, trace: live.trace, activity: live.activity }
    const saved = [...(session?.messages ?? [])].reverse().find((message) => message.turn?.trace?.some((entry) => entry.agent === 'scout'))?.turn
    return saved?.trace ? { running: false, trace: saved.trace, activity: saved.activity } : null
  }, [live, session])
}

function ScoutView({ sessionId }: { sessionId: string }) {
  const host = usePluginHost()
  usePluginHostState()
  const turn = useScoutTurn(sessionId)
  const now = useNow(Boolean(turn?.running))
  const library = host.capabilities.get(modelLibraryNavigation)
  const tasks = (turn?.trace ?? []).filter((entry): entry is Extract<AgentTraceEntry, { kind: 'task' }> => entry.kind === 'task' && entry.agent === 'scout')
  const steps = (turn?.activity ?? []).filter((item) => item.agent === 'scout').sort((a, b) => a.at - b.at)
  const calls = (turn?.trace ?? []).filter((entry): entry is Extract<AgentTraceEntry, { kind: 'tool' }> => entry.kind === 'tool' && entry.agent === 'scout')
  const following = [...steps].reverse().find((item) => item.link)?.link ?? null
  const [pinned, setPinned] = useState<string | null>(null)
  const route = pinned ?? following
  const feed = useRef<HTMLOListElement>(null)
  useEffect(() => { feed.current?.lastElementChild?.scrollIntoView({ block: 'nearest' }) }, [calls.length, steps.length])

  if (!turn) return <div className="flex h-full flex-col items-center justify-center gap-2 p-6 text-center text-ui text-muted-foreground">
    <Compass className="size-6" />
    <p>The scout has not worked in this session yet. Ask the image agent to look for better models or LoRAs, or let it decide when what is installed keeps failing.</p>
  </div>

  return <div className="grid h-full min-h-0 grid-cols-[minmax(18rem,24rem)_1fr]">
    <div className="flex min-h-0 flex-col border-r border-border">
      <div className="max-h-[45%] shrink-0 space-y-2 overflow-y-auto border-b border-border p-3">
        {tasks.map((task) => {
          const running = task.status === 'running' && turn.running
          return <div key={task.id} className="rounded-md border border-border p-2.5">
            <div className="flex items-center gap-2 text-[10px] tracking-wide uppercase">
              <span className={cn('rounded px-1.5 py-0.5 font-medium', running ? 'bg-primary/10 text-primary' : task.status === 'done' ? 'bg-emerald-500/10 text-emerald-700 dark:text-emerald-400' : task.status === 'failed' ? 'bg-destructive/10 text-destructive' : 'bg-muted text-muted-foreground')}>{running ? 'working' : task.status === 'running' ? 'stopped' : task.status}</span>
              <span className="ml-auto font-mono tabular-nums text-muted-foreground">{running ? duration(now - task.at) : task.finishedAt ? duration(task.finishedAt - task.at) : ''}</span>
            </div>
            <p className="mt-1.5 whitespace-pre-wrap break-words text-small">{task.text}</p>
            {task.report ? <p className="mt-2 whitespace-pre-wrap break-words rounded bg-muted/50 p-2 text-small leading-relaxed">{task.report}</p> : null}
          </div>
        })}
      </div>
      <ol ref={feed} className="min-h-0 flex-1 space-y-2 overflow-y-auto p-2" aria-label="What the scout did">
        {calls.map((call) => {
          // the step's own activity (recorded while the call ran) says what it did and where; its result shows what it found
          const step = steps.find((item) => item.at >= call.at && (call.finishedAt === null || item.at <= call.finishedAt))
          const Icon = KIND_ICONS[step?.kind ?? ''] ?? Compass
          const running = call.finishedAt === null && turn.running
          const View = IMAGE_TOOL_VIEWS[call.name]
          const parsed = call.output ? parseTraceJson(call.output).value : null
          const output = parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed as Record<string, unknown> : null
          const failed = call.error || output?.ok === false
          const shown = step?.link && step.link === route
          return <li key={`${call.id}-${call.at}`} className={cn('rounded-md border p-2', shown ? 'border-primary/40 bg-primary/5' : 'border-border')}>
            <button type="button" disabled={!step?.link} onClick={() => step?.link && setPinned(step.link)} className={cn('flex w-full items-start gap-2 text-left text-small', step?.link && 'hover:text-primary')}>
              {running ? <LoaderCircle className="mt-0.5 size-3.5 shrink-0 animate-spin text-primary" /> : <Icon className={cn('mt-0.5 size-3.5 shrink-0', failed ? 'text-destructive' : 'text-muted-foreground')} />}
              <span className="min-w-0 flex-1">
                <span className="block break-words">{step?.label ?? call.name}</span>
                {running && step?.detail ? <span className="block break-words text-[11px] text-muted-foreground">{step.detail}</span> : null}
              </span>
              <span className="shrink-0 font-mono text-[10px] tabular-nums text-muted-foreground">{running ? duration(now - call.at) : call.finishedAt ? duration(call.finishedAt - call.at) : ''}</span>
            </button>
            {running && step?.progress?.total ? <Progress fraction={step.progress.done / step.progress.total} size="sm" label={step.label} className="mt-1.5" /> : null}
            {failed ? <p className="mt-1.5 text-[11px] text-destructive">{String(output?.error ?? call.output ?? 'It failed.')}</p>
              : View && output ? <div className="mt-2"><View output={output} input={(() => { try { return JSON.parse(call.input) as Record<string, unknown> } catch { return {} } })()} onOpenLink={(link) => setPinned(link)} /></div> : null}
          </li>
        })}
        {!calls.length ? <li className="flex items-center gap-2 p-2 text-small text-muted-foreground">{turn.running ? <><LoaderCircle className="size-3.5 animate-spin" />Starting…</> : 'No steps.'}</li> : null}
      </ol>
    </div>
    <div className="flex min-h-0 flex-col">
      <div className="flex h-9 shrink-0 items-center gap-2 border-b border-border px-3 text-small">
        <span className="min-w-0 flex-1 truncate font-mono text-[11px] text-muted-foreground">{route ?? 'The library opens on the first page the scout looks at'}</span>
        {pinned ? <Button size="xs" variant="ghost" onClick={() => setPinned(null)}><X className="size-3" />Follow the scout</Button> : route ? <span className="flex items-center gap-1 text-[11px] text-primary"><Pin className="size-3" />following</span> : null}
        {route && library ? <Button size="xs" variant="ghost" onClick={() => void library.openRoute(route)}><ExternalLink className="size-3" />Open in Models</Button> : null}
      </div>
      <div className="min-h-0 flex-1">
        {library ? <library.Frame route={route} /> : <p className="p-4 text-small text-muted-foreground">The Model Library is not available; its pages open here once it is set up.</p>}
      </div>
    </div>
  </div>
}
