import { Bone, Bot, Eye, Hourglass, List, PenLine, Play, Square, Star, Trash2, UserPlus, UserRound } from 'lucide-react'
import { useMemo, type ReactNode } from 'react'
import { AgentPanel, useAgentBusy, type AgentPanelConfig } from '~/components/agent-chat/agent-panel'
import type { ToolResultView, ToolSummary } from '~/components/agent-chat/turn-log'
import { standardAgentCommands } from '~/components/agent-config'
import { Tabs } from '~/components/ui/tabs'
import { PluginLink, usePluginHostSelector, usePluginRemembered } from '~/lib/plugins/host/context'
import { CHARACTERS_PROFILE } from '../../contracts/targets'
import { STAGE_LABELS, STAGES, type StageId } from '../../contracts/types'

/** The dock tab shown (plugin-remembered, one choice for every character). */
const DOCK_TAB = 'studio.dock.tab'
type DockTab = 'stage' | 'bit'

const str = (value: unknown) => typeof value === 'string' ? value : typeof value === 'number' ? String(value) : ''
const stage = (value: unknown) => {
  const text = str(value).trim().toLowerCase()
  const id = STAGES.find((item) => item === text || STAGE_LABELS[item].toLowerCase() === text)
  return id ? STAGE_LABELS[id as StageId] : str(value) || 'a stage'
}
const run = (value: unknown) => value === undefined || value === null ? '' : ` run ${str(value)}`

/** Bit's tool calls in plain words (names are the toolset's, defaultSettings/agents/toolsets/characters.md). */
const TOOL_SUMMARIES: Record<string, ToolSummary> = {
  make_character: ({ input, output, running, error }) => {
    const name = str(input.name) || 'a character'
    return running ? `Making ${name}…` : error || output?.ok === false ? `Could not make ${name}` : `Made ${name}${Array.isArray(output?.started) && output.started.length ? ' and started its stages' : ''}`
  },
  read_character: () => 'Read the character',
  set_brief: ({ input }) => `Changed the brief${['description', 'style', 'height_cm', 'engine'].filter((key) => input[key] !== undefined).map((key) => ` · ${key.replace('_cm', '')}`).join('')}`,
  run_stage: ({ input, running }) => `${running ? 'Starting' : 'Started'} ${stage(input.stage)}${input.through ? ` through ${stage(input.through)}` : ''}`,
  wait: ({ running }) => running ? 'Watching the work…' : 'Watched the work',
  stop: ({ input }) => input.stage ? `Stopped ${stage(input.stage)}${run(input.run)}` : 'Stopped all the work',
  pick_run: ({ input }) => `Picked ${stage(input.stage)}${run(input.run)}`,
  look: ({ input }) => `Looked at ${stage(input.stage)}${input.view ? ` · ${str(input.view)}` : ''}${run(input.run)}`,
  runs: ({ input }) => `Read the runs of ${stage(input.stage)}`,
  delete_run: ({ input }) => `Deleted ${stage(input.stage)}${run(input.run)}`,
}

/** The made character's studio, one click away from the turn log. */
const MadeCharacter: ToolResultView = ({ output }) => {
  const studio = str(output.studio)
  const stages = Array.isArray(output.started) ? output.started.map(str).filter(Boolean) : []
  const motions = Array.isArray(output.motions) ? output.motions.map((item) => {
    const motion = (item ?? {}) as Record<string, unknown>
    return `Motion: ${str(motion.words)}${typeof motion.seconds === 'number' ? ` · ${motion.seconds} s` : ''}${motion.from === 'video-model' ? ` · video model (${motion.mocap === 'flowhmr' ? 'FlowHMR' : 'GEM-X'})` : motion.physicsPolish === true ? ' · Kimodo + ProtoMotions 3' : ''}`
  }) : []
  const queued = [...stages, ...motions]
  return <div className="flex flex-col gap-1">
    {queued.length > 0 && <ol className="list-decimal pl-5 text-small text-muted-foreground">{queued.map((line, index) => <li key={index}>{line}</li>)}</ol>}
    {studio && <PluginLink href={studio} className="text-small font-medium underline-offset-2 hover:text-primary hover:underline">Open {str(output.character) || 'the character'}'s studio</PluginLink>}
  </div>
}

const AGENT: AgentPanelConfig = {
  profileId: CHARACTERS_PROFILE,
  activityIcons: { 'make-character': UserPlus, 'set-brief': PenLine, 'run-stage': Play, wait: Hourglass, stop: Square, 'pick-run': Star, look: Eye, runs: List, 'delete-run': Trash2 },
  toolSummaries: TOOL_SUMMARIES,
  toolViews: { make_character: MadeCharacter },
  intro: {
    icon: UserRound,
    title: 'Describe a character; Bit makes it.',
    text: 'Bit names it, writes the brief from your words, starts every stage and follows them one by one, saying what each made and its numbers. The same Bit and the same chat are on this page and in every studio; in a studio, "this one" is that character.',
    suggestions: ['Make Sukki: a tall adult woman with long silver hair, anime-styled CGI, 170 cm', 'Make a stocky dwarf blacksmith, realistic, 140 cm', 'Which checks missed, and by how much?', 'Show me how the skin looks'],
  },
  placeholder: 'e.g. "Make Sukki: a tall adult woman, long silver hair, anime-styled CGI"',
  hint: 'Enter sends · Shift+Enter new line',
}

/** Bit: one conversation per workspace, the same panel on the Characters page and in every studio. */
export function CharactersBit() {
  const workspaceId = usePluginHostSelector((state) => state.workspace?.storeId ?? null)
  const config = useMemo<AgentPanelConfig>(() => ({ ...AGENT, commands: workspaceId ? standardAgentCommands({ profileId: CHARACTERS_PROFILE, subjectId: workspaceId }) : [] }), [workspaceId])
  return workspaceId ? <AgentPanel key={workspaceId} config={config} subjectId={workspaceId} /> : null
}

/** The studio's right dock: the stage inspector and Bit, side by side as tabs. */
export function CharacterDock({ inspector }: { inspector: ReactNode }) {
  const [stored, remember] = usePluginRemembered(DOCK_TAB, 'stage')
  const tab: DockTab = stored === 'bit' ? 'bit' : 'stage'
  const workspaceId = usePluginHostSelector((state) => state.workspace?.storeId ?? null)
  const busy = useAgentBusy(CHARACTERS_PROFILE, workspaceId ?? '')
  return <div className="flex h-full min-h-0 flex-col">
    <Tabs ariaLabel="Right panel" variant="underline" value={tab} onChange={remember} className="gap-3"
      items={[
        { id: 'stage', label: 'Stage', icon: Bone },
        { id: 'bit', label: 'Bit', icon: Bot, badge: busy ? 'Working' : null },
      ]} />
    <div className="min-h-0 flex-1">{tab === 'bit' ? <CharactersBit /> : inspector}</div>
  </div>
}
