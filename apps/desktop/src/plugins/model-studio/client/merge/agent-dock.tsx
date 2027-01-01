import { useQuery } from '@tanstack/react-query'
import {
  Binoculars, Bot, Boxes, Eye, GitMerge, ImagePlus, ListChecks, Palette, PenLine, Scale, SlidersHorizontal, Star, Trash2, X,
} from 'lucide-react'
import { AgentPanel, useAgentSession, type AgentPanelConfig } from '~/components/agent-chat/agent-panel'
import { useMemo } from 'react'
import type { ToolSummary } from '~/components/agent-chat/turn-log'
import { standardAgentCommands } from '~/components/agent-config'
import { Button } from '~/components/ui/button'
import { plural } from '~/lib/format'
import { usePluginHost, usePluginHostSelector } from '~/lib/plugins/host/context'
import { StatusCard } from '../agent/status-card'
import { mergeExperimentQuery, mergeLibraryQuery } from './api'

/** The merge agent's profile: the agent of a Merge Exp experiment (its subject is the experiment id). */
export const MERGE_PROFILE = 'merge-exp'

/** The experiment the route shows (/studio/merge/$experimentId). */
const MERGE_EXPERIMENT_ROUTE = /^\/studio\/merge\/([^/]+)\/?$/

const str = (value: unknown) => typeof value === 'string' ? value : typeof value === 'number' ? String(value) : ''
const quoted = (value: unknown, max = 60) => { const text = str(value).replace(/\s+/g, ' ').trim(); return `“${text.length > max ? `${text.slice(0, max - 1)}…` : text}”` }
const count = (value: unknown) => Array.isArray(value) ? value.length : 0
const pretty = (value: unknown) => str(value).replace(/_/g, ' ')
/** "Doing x" while it runs, "Did x" once it has: one line per tool call in the turn log. */
const tense = (doing: string, did: string): ToolSummary => ({ running }) => running ? doing : did

/** The merge agent's tool calls in plain words (names are the toolset's, defaultSettings/agents/toolsets/model-merge.md). */
const MERGE_TOOL_SUMMARIES: Record<string, ToolSummary> = {
  models: ({ input, output }) => `Looked through the ${pretty(input.feeds) || 'model'} files${input.query ? ` for ${quoted(input.query, 30)}` : ''}${typeof output?.total === 'number' ? ` · ${plural(output.total, 'file')}` : ''}`,
  read_model: ({ input }) => `Read the page of ${quoted(input.model, 40)}`,
  add_source: ({ input, output }) => `Added ${quoted(input.model, 40)}${output?.source ? ` as ${str(output.source)}` : ''}`,
  remove_source: ({ input }) => `Removed source ${str(input.source)}`,
  set_inputs: ({ input }) => `Set the inputs${count(input.inputs) ? ` · ${plural(count(input.inputs), 'source')}` : ''}${input.base ? ` · base ${str(input.base)}` : ''}`,
  set_method: ({ input }) => input.method ? `Chose the method ${pretty(input.method)}` : 'Changed the method settings',
  set_weights: ({ input }) => `Shaped the weights${input.preset ? ` · ${pretty(input.preset)}` : ''}${count(input.set) ? ` · ${plural(count(input.set), 'change')}` : ''}${input.curve ? ' · a curve' : ''}`,
  set_component: ({ input }) => `Set the ${pretty(input.component)} to ${str(input.mode)}`,
  bake_lora: ({ input }) => input.remove ? `Took out the LoRA ${str(input.lora)}` : `Baked the LoRA ${str(input.lora)}${typeof input.strength === 'number' ? ` at ${input.strength}` : ''}`,
  set_output: () => 'Changed the output',
  merge: ({ output, running }) => `${running ? 'Merging' : 'Merged'} a candidate${output?.candidate ? ` · ${str(output.candidate)}` : ''}${typeof output?.seconds === 'number' ? ` · ${output.seconds} s` : ''}`,
  sweep: ({ input, output, running }) => `${running ? 'Sweeping' : 'Swept'} the ${pretty(input.dimension)}${count(output?.candidates) ? ` · ${plural(count(output?.candidates), 'candidate')}` : ''}`,
  drop: ({ input }) => input.all ? 'Dropped every candidate from RAM' : `Dropped ${plural(count(input.candidates), 'candidate')} from RAM`,
  set_prompts: ({ input }) => `Set the test prompts${count(input.prompts) ? ` · ${plural(count(input.prompts), 'prompt')}` : ''}`,
  render: ({ output, running }) => `${running ? 'Rendering' : 'Rendered'} test pictures${typeof output?.rendered === 'number' ? ` · ${output.rendered}` : ''}`,
  look: () => 'Looked at a test picture',
  compare: ({ input }) => `Compared ${plural(count(input.columns), 'column')}`,
  rate: ({ output }) => `Rated ${typeof output?.rated === 'number' && output.rated > 1 ? `${output.rated} pictures · mean ${str(output.mean)}` : `a picture${typeof output?.mean === 'number' ? ` · ${output.mean}` : ''}`}`,
  fill_save_form: tense('Filling in the Save form…', 'Filled in the Save form'),
  scout_models: () => 'Scouted for models',
  scout_report: () => 'Reported the scout’s findings',
  status: ({ input }) => input.goal ? `Set the goal: ${str(input.goal)}` : 'Updated the checklist',
}

/** The experiment this dock works: the one the route shows, else the library's current one. */
function useMergeExperimentId(): string {
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const fromPath = MERGE_EXPERIMENT_ROUTE.exec(pathname.split('?')[0]!)?.[1]
  const library = useQuery({ ...mergeLibraryQuery, enabled: !fromPath })
  return fromPath ? decodeURIComponent(fromPath) : library.data?.current ?? ''
}

/** The top of the dock: the experiment's status card with the merge and render progress. */
function MergeBanner({ subjectId }: { subjectId: string }) {
  const view = useQuery({ ...mergeExperimentQuery(subjectId), select: (data) => ({ status: data.experiment.status, candidates: data.experiment.candidates, renders: data.renders }) })
  const candidates = view.data?.candidates ?? []
  const renders = view.data?.renders ?? []
  const progress: string[] = []
  const merging = candidates.find((item) => item.status === 'merging' || item.status === 'queued')
  if (merging) progress.push(`merging ${merging.name}${merging.progress && merging.progress.max ? ` · ${Math.round(merging.progress.value / merging.progress.max * 100)}%` : ''}`)
  const ready = candidates.filter((item) => item.status === 'ready').length
  if (ready) progress.push(plural(ready, 'candidate'))
  const waiting = renders.filter((item) => item.status === 'queued' || item.status === 'running').length
  const done = renders.filter((item) => item.status === 'complete').length
  if (waiting) progress.push(`${done} of ${done + waiting} renders`)
  else if (done) progress.push(plural(done, 'render'))
  // a checklist set before the latest request belongs to an earlier request: it is not shown for this one
  const agent = useAgentSession(MERGE_PROFILE, subjectId).view.data
  const request = agent?.messages.findLast((message) => message.role === 'user' && message.status !== 'queued')
  const status = view.data?.status
  const asked = Boolean(request) || Boolean(agent?.turn)
  const card = status && asked ? { goal: status.goal, steps: status.steps.map((step) => ({ text: step.text, state: step.done ? 'done' as const : 'todo' as const })), at: 0 } : null
  return <StatusCard status={card} progress={merging || waiting ? progress : []} running={Boolean(merging || waiting)} />
}

const MERGE_AGENT: AgentPanelConfig = {
  profileId: MERGE_PROFILE,
  activityIcons: {
    models: Boxes, read: Eye, add: ImagePlus, remove: Trash2, set: SlidersHorizontal, bake: SlidersHorizontal, merge: GitMerge, sweep: Scale, drop: Trash2,
    prompts: PenLine, render: Palette, look: Eye, compare: Eye, rate: Star, scout: Binoculars, fill: ListChecks, status: ListChecks,
  },
  toolSummaries: MERGE_TOOL_SUMMARIES,
  banner: MergeBanner,
  intro: {
    icon: GitMerge,
    title: 'Merge models and find out if the merge is better.',
    text: 'I pick the ingredients, shape the weights block by block, merge candidates, write test prompts, render them on every candidate and on the sources, and tell you what each merge kept and lost. I fill in the Save form; Save is yours.',
    suggestions: ['Merge these two models and compare the result with both', 'Sweep the late-block weights and show me the range that works', 'Take the composition from A and the style from B', 'Write four test prompts that would break a bad merge'],
  },
  placeholder: 'e.g. "Merge A and B, keep the faces of A, test it"',
  hint: 'Enter sends · Shift+Enter new line',
}

/** Right dock of Merge Exp: the merge agent of the open experiment; with none open it says how to start. */
export function MergeAgentDock() {
  const host = usePluginHost()
  const experimentId = useMergeExperimentId()
  const config = useMemo<AgentPanelConfig>(() => ({ ...MERGE_AGENT, commands: standardAgentCommands({ profileId: MERGE_PROFILE, subjectId: experimentId }) }), [experimentId])
  return <aside aria-label="Merge agent" className="flex h-full min-h-0 flex-col border-l border-border bg-card">
    <div className="flex h-10 shrink-0 items-center gap-2 border-b border-border px-3">
      <Bot className="size-3.5 text-primary" />
      <span className="flex-1 text-small font-medium">Merge agent</span>
      <Button variant="ghost" size="icon-sm" aria-label="Close the merge agent" onClick={() => host.docks.toggle('right')}><X className="size-3.5" /></Button>
    </div>
    <div className="min-h-0 flex-1">
      {experimentId
        ? <AgentPanel key={experimentId} config={config} subjectId={experimentId} />
        : <div className="p-5 text-ui text-muted-foreground">Open or start a Merge Exp experiment to work with the merge agent. It adds the models, merges, tests and rates for the open experiment.</div>}
    </div>
  </aside>
}
