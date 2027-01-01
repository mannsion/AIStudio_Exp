import { useQuery } from '@tanstack/react-query'
import {
  Binoculars, Bot, Boxes, FlaskConical, Gauge, Hammer, Layers, ListChecks, Microscope, Palette, PenLine, Scissors, SlidersHorizontal, Sparkles, Star, Target, Trash2, X,
} from 'lucide-react'
import { useCallback, useMemo } from 'react'
import { AgentPanel, useAgentSession, type AgentPanelCommand, type AgentPanelConfig, type AttachedItem } from '~/components/agent-chat/agent-panel'
import type { ToolSummary } from '~/components/agent-chat/turn-log'
import { standardAgentCommands } from '~/components/agent-config'
import { ASK, lineFor, useToolEntries } from '~/components/bit'
import { ImageInferenceDialog, type ImageConfigSource } from '~/components/image-inference/image-inference-dialog'
import { PickDialog, type PickItem } from '~/components/pictures/pick-dialog'
import { Button } from '~/components/ui/button'
import { plural } from '~/lib/format'
import type { SetupLevel, SetupLevelRef } from '~/lib/picture-setup'
import { useWorkspacePictureLevels } from '~/lib/picture-setup/use-workspace'
import { FORGE_SETUP_HIDDEN, forgeSetupLevels, forgeSetupOf } from '~/plugins/model-studio/domain/forge-setup'
import type { AgentAttachment } from '~/lib/agents/types'
import { lineById, lineTitle } from '~/lib/image-inference/lines'
import { usePluginHost } from '~/lib/plugins/host/context'
import type { ForgeRenderSummary, ForgeSession } from '~/plugins/model-studio/contracts/types'
import { parseForgeLoraAttachment, parseForgeRenderAttachment } from '~/plugins/model-studio/contracts/attachments'
import { agentAttachmentKey } from '~/plugins/registry/attachments'
import { forgeRenderUrl, forgeSessionQuery, updateForgeSession } from '../api'
import { FORGE_BIT } from '../bit/adapter'
import { useForgeLines } from '../library/hooks'
import { StatusCard } from './status-card'
import { useCurrentForgeSessionId } from '../state/current-session'
import { FORGE_PROFILE } from './profile'

const str = (value: unknown) => typeof value === 'string' ? value : typeof value === 'number' ? String(value) : ''
const quoted = (value: unknown, max = 60) => { const text = str(value).replace(/\s+/g, ' ').trim(); return `“${text.length > max ? `${text.slice(0, max - 1)}…` : text}”` }
const count = (value: unknown) => Array.isArray(value) ? value.length : 0
const name = (value: unknown) => str(value).split(/[\\/]/).pop()!.replace(/\.safetensors$/i, '') || 'a LoRA'
/** "Doing x" while it runs, "Did x" once it has: one line per tool call in the turn log. */
const tense = (doing: string, did: string): ToolSummary => ({ running }) => running ? doing : did

/** The forge agent's tool calls in plain words (names are the toolset's, defaultSettings/agents/toolsets/lora-forge.md). */
const FORGE_TOOL_SUMMARIES: Record<string, ToolSummary> = {
  shelf: ({ input, output }) => `Looked through the shelf${input.query ? ` for ${quoted(input.query, 30)}` : ''}${count(output?.results) ? ` · ${plural(count(output?.results), 'LoRA')}` : ''}`,
  rack_add: ({ input }) => `Put ${name(input.lora)} on the rack${typeof input.strength === 'number' ? ` at ${input.strength}` : ''}`,
  rack_set: ({ input }) => `Changed ${name(input.lora)}${typeof input.strength === 'number' ? ` to ${input.strength}` : ''}${Array.isArray(input.blocks) ? ' · per-block strengths' : ''}`,
  rack_remove: ({ input }) => `Took ${name(input.lora)} off the rack`,
  rack_clear: () => 'Emptied the rack',
  setup: ({ input }) => `Changed the setup${[input.model && 'model', input.steps && `${input.steps} steps`, input.size && str(input.size), input.sampler && str(input.sampler)].filter(Boolean).map((part) => ` · ${part}`).join('')}`,
  concept: ({ input }) => `Set the concept ${quoted(input.prompt)}`,
  render: ({ input, output, running }) => `${running ? 'Queueing' : 'Queued'} ${plural(count(output?.renders) || (typeof input.count === 'number' ? input.count : count(input.seeds) || 1), 'render')}`,
  look: () => 'Looked at a render',
  rate: ({ output }) => `Rated a render${typeof output?.score === 'number' ? ` · ${output.score}` : ''}`,
  explore: ({ input, output, running }) => `${running ? 'Trying' : 'Tried'} a rack${typeof output?.trial === 'number' ? ` · trial ${output.trial}` : ''}${typeof input.budget === 'number' ? ` of ${input.budget}` : ''}`,
  stop_task: () => 'Stopped the task',
  dissect: tense('Dissecting a render into features…', 'Dissected a render into features'),
  trace: tense('Tracing a render…', 'Traced a render'),
  attribute: ({ input }) => `Ranked the components behind ${quoted(input.feature, 30)}`,
  ablate: ({ input, running }) => `${running ? 'Rendering' : 'Rendered'} an ablation · ${input.drop ? 'without' : 'only'} the chosen components`,
  signature: ({ input }) => `Made the signature ${quoted(input.name, 30)}`,
  hunt: ({ input, running }) => `${running ? 'Hunting' : 'Hunted'} ${quoted(input.trait, 40)}`,
  forge: tense('Building a forge draft…', 'Built a forge draft'),
  forge_test: tense('Testing the draft…', 'Tested the draft'),
  fill_save_form: () => 'Filled in the Save LoRA form',
  scout_models: () => 'Scouted for LoRAs',
  scout_report: () => 'Reported the scout’s findings',
  status: ({ input }) => input.goal ? `Set the goal: ${str(input.goal)}` : 'Updated the checklist',
}

/** A render or a LoRA attached to a request. */
function AttachedForgeItems({ items, onRemove }: { items: (AgentAttachment & { label?: string })[]; onRemove?: (key: string) => void }) {
  return <ul className="flex flex-wrap gap-1.5" aria-label="Attached">
    {items.map((item) => {
      const key = agentAttachmentKey(item)
      const render = item.kind === 'forge-render' ? safe(() => parseForgeRenderAttachment(item)) : null
      const lora = item.kind === 'forge-lora' ? safe(() => parseForgeLoraAttachment(item)) : null
      return <li key={key} className="relative flex items-center gap-1.5 rounded border border-border bg-muted px-1.5 py-1 text-small">
        {render ? <img src={forgeRenderUrl(render.sessionId, render.renderId, 64)} alt="" className="size-6 rounded object-cover" /> : <Layers className="size-3 text-muted-foreground" />}
        <span className="max-w-28 truncate">{item.label ?? (lora ? name(lora.name) : 'Render')}</span>
        {onRemove ? <button type="button" aria-label={`Remove ${item.label ?? 'attachment'}`} onClick={() => onRemove(key)} className="text-muted-foreground hover:text-foreground"><X className="size-3" /></button> : null}
      </li>
    })}
  </ul>
}
function safe<T>(read: () => T): T | null { try { return read() } catch { return null } }

/** The paperclip's picker: this session's finished renders. */
function RenderPicker({ open, onOpenChange, max, onPick }: { open: boolean; onOpenChange: (open: boolean) => void; max: number; onPick: (items: AttachedItem[]) => void }) {
  const sessionId = useCurrentForgeSessionId()
  const view = useQuery({ ...forgeSessionQuery(sessionId), enabled: Boolean(sessionId) && open })
  const renders = useMemo((): ForgeRenderSummary[] => (view.data?.renders ?? []).filter((item) => item.status === 'complete').reverse(), [view.data])
  const items = useMemo((): PickItem[] => renders.map((item) => ({ key: item.id, src: forgeRenderUrl(sessionId, item.id, 256), label: item.label })), [renders, sessionId])
  const pick = useCallback((keys: readonly string[]) => {
    onPick(keys.map((renderId) => ({ kind: 'forge-render', sessionId, renderId, label: renders.find((item) => item.id === renderId)?.label ?? 'Render' }) as AttachedItem))
  }, [onPick, renders, sessionId])
  return <PickDialog open={open} onOpenChange={onOpenChange} title="Attach renders of this session" description="Choose renders; the agent gets each one’s recipe and picture."
    confirmLabel="Attach" max={max} items={items} loading={view.isPending} empty="This session has no finished renders yet." onPick={pick} />
}

/**
 * /config of a forge session: the line's model, steps and size, and how its agent reads the model's card, under the workspace's
 * picture levels for the engine (domain/forge-setup.ts). The rack owns the LoRAs and edits are not run here, so neither is shown.
 * The sampler is not part of this form (the agent's `setup` tool sets it).
 */
export function forgeConfigSource(session: Pick<ForgeSession, 'id' | 'name' | 'setup' | 'line'>, line: { engine: string; preset: string; title: string }, workspace: readonly SetupLevel[], refresh: () => void): ImageConfigSource {
  const here: SetupLevelRef = { kind: 'session', id: session.id, label: session.name }
  return {
    id: `forge:${session.id}`,
    title: `Setup · ${session.name}`,
    description: 'The model, steps and size this session renders with, and how its agent reads the model’s card. The rack holds the LoRAs.',
    pinned: line,
    levels: forgeSetupLevels(session.setup, workspace, here),
    here,
    hide: FORGE_SETUP_HIDDEN,
    saveSetup: async (next) => {
      const setup = forgeSetupOf(next, session.setup)
      // a patch merges into the stored setup, so agent fields taken off go as an empty set
      await updateForgeSession({ data: { sessionId: session.id, patch: { setup: { ...setup, agent: setup.agent ?? {} } } } })
      refresh()
    },
  }
}

/** The /config dialog of the open session (also opened from the header's setup chip). */
export function ForgeConfigDialog({ sessionId, open, onOpenChange }: { sessionId: string; open: boolean; onOpenChange: (open: boolean) => void }) {
  const view = useQuery({ ...forgeSessionQuery(sessionId), enabled: Boolean(sessionId) && open })
  const { lines } = useForgeLines()
  const session = view.data?.session
  const line = session ? lineById(lines, session.line) : null
  const workspace = useWorkspacePictureLevels(line?.engine ?? null)
  const source = useMemo(() => session && line
    ? forgeConfigSource(session, { engine: line.engine, preset: line.preset, title: lineTitle(lines, line.id) }, workspace, () => void view.refetch())
    : null, [session, line, lines, workspace, view.refetch])
  return source ? <ImageInferenceDialog source={source} open={open} onOpenChange={onOpenChange} /> : null
}

function CommandDialog({ open, onOpenChange }: { profileId: string; open: boolean; onOpenChange: (open: boolean) => void }) {
  return <ForgeConfigDialog sessionId={useCurrentForgeSessionId()} open={open} onOpenChange={onOpenChange} />
}
const CONFIG_COMMAND: AgentPanelCommand = { name: 'config', description: 'Model, steps and size of this session', Dialog: CommandDialog }

/** The top of the dock: the session's status card with its task progress and Bit's current line. */
function ForgeBanner({ subjectId }: { subjectId: string }) {
  const view = useQuery({ ...forgeSessionQuery(subjectId), select: (data) => ({ status: data.session.status, task: data.session.task ?? data.session.lastTask, renders: data.renders }) })
  const running = useToolEntries(FORGE_PROFILE, subjectId)?.find((entry) => entry.running && entry.name !== ASK)
  const line = running ? lineFor(FORGE_BIT, running) : null
  const progress: string[] = []
  const task = view.data?.task
  if (task?.kind === 'explore') {
    progress.push(task.mine ? `trial ${task.trials.length} · pool ${task.pool.length}` : `trial ${task.trials.length} of ${task.budget}`)
    if (task.best) progress.push(`best ${task.best.score.toFixed(1)}/10`)
  }
  if (task?.kind === 'hunt') progress.push('hunting a trait')
  const renders = view.data?.renders ?? []
  const traced = renders.filter((item) => item.traced).length
  if (renders.length) progress.push(`${renders.length} renders${traced ? ` · traced ${traced}` : ''}`)
  // a checklist set before the latest request belongs to an earlier request: it is not shown for this one
  const agent = useAgentSession(FORGE_PROFILE, subjectId).view.data
  const request = agent?.messages.findLast((message) => message.role === 'user' && message.status !== 'queued')
  const startedAt = agent?.turn?.startedAt ?? request?.turn?.startedAt ?? request?.createdAt ?? 0
  const status = view.data?.status && view.data.status.at >= startedAt ? view.data.status : null
  return <StatusCard status={status} progress={task ? progress : []} line={line} running={Boolean(running)} />
}

const FORGE_AGENT: AgentPanelConfig = {
  profileId: FORGE_PROFILE,
  activityIcons: {
    shelf: Boxes, rack: SlidersHorizontal, setup: SlidersHorizontal, concept: PenLine, render: Palette, look: Microscope, rate: Star, explore: Binoculars, dissect: Scissors,
    trace: Gauge, attribute: Target, ablate: FlaskConical, signature: ListChecks, hunt: Target, forge: Hammer, 'forge-test': Hammer, scout: Binoculars, status: ListChecks, remove: Trash2, generate: Sparkles,
  },
  toolSummaries: FORGE_TOOL_SUMMARIES,
  banner: ForgeBanner,
  commands: [CONFIG_COMMAND],
  attachments: { Picker: RenderPicker, Chips: AttachedForgeItems },
  intro: {
    icon: FlaskConical,
    title: 'Find the weights behind the look you want.',
    text: 'Bit renders your concept with LoRAs from the shelf, dissects renders into features, traces which components made them and forges the ones that matter into a new LoRA. You watch it work; Save is yours.',
    suggestions: ['Try the shelf’s LoRAs on this concept and rank them', 'Dissect the selected render and trace its eyes', 'Hunt for the weights behind good hands', 'Forge the winning signature into a draft'],
  },
  placeholder: 'e.g. "Find out which LoRA gives the glossy eyes"',
  hint: 'Enter sends · Shift+Enter new line · drag a render or a shelf LoRA here to refer to it',
}

/** Right dock of Model Studio: the forge agent of the open session; elsewhere it says how to start. */
export function ForgeAgentDock() {
  const host = usePluginHost()
  const sessionId = useCurrentForgeSessionId()
  const config = useMemo<AgentPanelConfig>(() => ({
    ...FORGE_AGENT,
    commands: [...FORGE_AGENT.commands ?? [], ...standardAgentCommands({ profileId: FORGE_PROFILE, subjectId: sessionId })],
  }), [sessionId])
  return <aside aria-label="Forge agent" className="flex h-full min-h-0 flex-col border-l border-border bg-card">
    <div className="flex h-10 shrink-0 items-center gap-2 border-b border-border px-3">
      <Bot className="size-3.5 text-primary" />
      <span className="flex-1 text-small font-medium">Bit · forge agent</span>
      <Button variant="ghost" size="icon-sm" aria-label="Close the forge agent" onClick={() => host.docks.toggle('right')}><X className="size-3.5" /></Button>
    </div>
    <div className="min-h-0 flex-1">
      {sessionId
        ? <AgentPanel key={sessionId} config={config} subjectId={sessionId} />
        : <div className="p-5 text-ui text-muted-foreground">Open a LoRA Forge session to work with Bit. It renders, dissects, traces and forges for the open session.</div>}
    </div>
  </aside>
}
