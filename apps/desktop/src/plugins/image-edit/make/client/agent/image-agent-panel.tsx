import { Boxes, Brain, CircleStop, Compass, Download, Eye, FileText, FlaskConical, Folder, FolderInput, FolderOpen, FolderPlus, Gavel, GraduationCap, Images, LibraryBig, ListChecks, NotebookPen, NotebookText, Repeat, RotateCw, Search, SlidersHorizontal, Sparkles, Star, Trash2, WandSparkles, X } from 'lucide-react'
import { useQueryClient } from '@tanstack/react-query'
import { AgentPanel, type AgentPanelConfig } from '~/components/agent-chat/agent-panel'
import { standardAgentCommands } from '~/components/agent-config'
import { ImageInferenceStatusView, useResolvedImageInference } from '~/components/image-inference'
import { Button } from '~/components/ui/button'
import { LoadingLine } from '~/components/ui/empty-state'
import { useEngines } from '~/lib/catalog/context'
import { usePluginHost, usePluginHostSelector } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'
import { inferenceConfigOf } from '~/plugins/image-edit/make/domain/scopes'
import { useScopeView } from '~/plugins/image-edit/make/client/library/hooks'
import { ScopeSetupDialog } from '~/plugins/image-edit/make/client/library/scope-setup-dialog'
import { useImageSession } from '~/plugins/image-edit/make/client/state/session-context'
import { openImageViewer } from '~/plugins/image-edit/make/client/viewer/image-windows'
import { AttachedImages } from '~/plugins/image-edit/make/client/picker/attached-images'
import { ScratchImagePicker } from '~/plugins/image-edit/make/client/picker/scratch-image-picker'
import { scratchImageUrl } from '~/plugins/image-edit/make/client/api'
import { createMemoryCommand } from '~/plugins/image-edit/make/client/agent/knowledge-dialog'
import { createRuleCommand, createRulesCommand } from '~/plugins/image-edit/make/client/agent/rules-dialog'
import { useImageOverrides } from '~/plugins/image-edit/make/client/agent/session-config'
import { learnCommand } from '~/plugins/image-edit/make/client/agent/learn-command'
import { LearnFeedbackCard } from '~/plugins/image-edit/make/client/agent/feedback-card'
import { IMAGE_TOOL_SUMMARIES, IMAGE_TOOL_VIEWS } from '~/plugins/image-edit/make/client/agent/tool-views'
import { openScoutWindow } from '~/plugins/image-edit/make/client/agent/scout-window'
import { modelLibraryNavigation } from '~/lib/plugins/capabilities/model-library'
import { useMemo } from 'react'

/**
 * /config in a session: the picture setup of the session's own scope on the shared editor (ScopeSetupDialog). The levels above
 * it (the workspace's for its engine, its folders) come from that dialog itself.
 */
function SessionConfigDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const { session } = useImageSession()
  if (!session) return null
  return <ScopeSetupDialog scope={{ kind: 'session', id: session.id }} label={session.name} open={open} onOpenChange={onOpenChange} />
}

/** The session's engine, model and LoRA under the model chip: its effective setup, resolved as a run resolves it; opens /config. */
function SessionConfigStatus({ onOpen }: { profileId: string; onOpen: () => void }) {
  const { session } = useImageSession()
  const engines = useEngines()
  const view = useScopeView(session ? { kind: 'session', id: session.id } : null)
  const config = view.data ? inferenceConfigOf(view.data.setup.effective) : undefined
  const resolved = useResolvedImageInference(config)
  const error = view.error ?? resolved.prompting.error ?? null
  const title = view.data ? engines.image.find((engine) => engine.id === view.data.setup.engine)?.label : undefined
  return <ImageInferenceStatusView active={resolved.active} loading={!resolved.active && !error} error={error} pinnedTitle={title} onOpen={onOpen} />
}

/** The image agent in the shared agent panel: attaches other Make images, or imports an OS file as a new session image. */
const IMAGE_AGENT: Omit<AgentPanelConfig, 'onShowImage'> = {
  profileId: 'image-scratchpad',
  imageUrl: (imageId, sessionId) => scratchImageUrl(sessionId, imageId),
  activityIcons: {
    generate: Sparkles, edit: WandSparkles, select: Star, look: Eye, find: Search, use_model: Repeat, models: Boxes, rate: Gavel, loop: RotateCw, learn: GraduationCap, stop_task: CircleStop, try_loras: FlaskConical, loras: FlaskConical,
    add_base_lora: SlidersHorizontal, add_lora_group: SlidersHorizontal, set_lora_step: SlidersHorizontal, remove_lora: SlidersHorizontal, clear_loras: SlidersHorizontal, lora: SlidersHorizontal,
    scout_models: Compass, scout_report: Compass, search_store: Search, read_store_page: FileText, search: Search, 'store-page': FileText, download: Download, download_model: Download,
    catalog_search: LibraryBig, catalog: LibraryBig, survey_models: ListChecks, survey: ListChecks, library_models: Boxes, library: Boxes,
    research_notes: NotebookText, notes: NotebookText, note_model: NotebookPen, note: NotebookPen,
    use_engine: Repeat, knowledge: Brain, task: RotateCw, feedback: Gavel, configure: Repeat,
  },
  subagents: { scout: 'Model scout' },
  toolViews: IMAGE_TOOL_VIEWS,
  toolSummaries: IMAGE_TOOL_SUMMARIES,
  intro: {
    icon: Images,
    title: 'Make any image, then keep shaping it.',
    text: 'Describe what you want. The agent writes the prompt, generates, edits the current image, or regenerates when you say so. Every image is saved with its metadata. It keeps working when you leave; new requests wait their turn.',
    suggestions: ['A rainy neon alley at night, wide', 'Four options for a cozy fantasy tavern interior', 'Keep generating cyberpunk samurai portraits and learn from each one', 'Make it golden hour instead'],
  },
  placeholder: 'e.g. "A lighthouse in a storm, painterly, wide"',
  hint: 'Enter sends · Shift+Enter new line · "keep going and learn" runs a learning loop · /learn <skill>',
  // /config (the session's picture setup) and the shared commands come from standardAgentCommands in the dock
  commands: [learnCommand],
  attachments: {
    Picker: ({ open, onOpenChange, max, onPick }) => <ScratchImagePicker open={open} onOpenChange={onOpenChange} max={max} title="Attach Make images" confirmLabel="Attach"
      onPick={(images) => onPick(images.map((image) => ({ kind: 'scratch-image', sessionId: image.sessionId, imageId: image.imageId, label: image.label })))} />,
    Chips: AttachedImages,
  },
}

/** The sessions agent on the sessions page: organizes the workspace's sessions by folder and engine, with their rules and setups. */
const SESSIONS_AGENT: AgentPanelConfig = {
  profileId: 'image-sessions',
  activityIcons: { create: FolderPlus, delete: Trash2, move: FolderInput, folder: Folder, rules: ListChecks, setup: SlidersHorizontal, research: Boxes },
  intro: {
    icon: FolderOpen,
    title: 'Organize your image sessions.',
    text: 'Ask for a session for a concept on the engine that fits, folders with shared rules or setups, or to move and delete things. Open a session to make images with the image agent.',
    suggestions: ['Start a session for elf ranger concepts on SDXL', 'Make a Gundam folder and put the mech sessions in it', 'Move the dragon sessions into a Dragons folder'],
  },
  placeholder: 'e.g. "Start a session for elf ranger concepts on SDXL"',
  hint: 'Enter sends · Shift+Enter new line',
}

/** Above the composer: the inline feedback card while a manual `learn` task waits on the user's score for its latest attempt. */
function LearnBanner({ subjectId }: { subjectId: string }) {
  const { session } = useImageSession()
  const queryClient = useQueryClient()
  if (!session || session.id !== subjectId || session.task?.kind !== 'learn' || !session.task.awaiting) return null
  return <LearnFeedbackCard sessionId={session.id} task={session.task} onSubmitted={() => void queryClient.invalidateQueries({ queryKey: ['agent-live', 'image-scratchpad', subjectId] })} />
}

/** Right dock of Image › Make: the image agent in a session, the sessions agent on the sessions page. */
export function ImageSessionDock() {
  const host = usePluginHost()
  const policies = usePolicies()
  const workspace = useImageSession()
  const queryClient = useQueryClient()
  const engines = useEngines()
  const sessionId = workspace.session?.id ?? null
  // the image agent's intro says what the session started with and which engine it makes images on
  const sessionView = useScopeView(workspace.session ? { kind: 'session', id: workspace.session.id } : null)
  const engineLabel = sessionView.data ? engines.image.find((engine) => engine.id === sessionView.data.setup.engine)?.label : undefined
  const concept = workspace.session?.concept?.trim() ?? ''
  const introText = [
    concept ? `This session started with “${concept}”.` : null,
    engineLabel ? `Its images are made on ${engineLabel} now.` : null,
    IMAGE_AGENT.intro.text,
  ].filter(Boolean).join(' ')
  // the session's overrides and how they save: the shared /agent, /inspect, /tools and /sysprompt
  const shared = useImageOverrides(IMAGE_AGENT.profileId)
  const sharedOverrides = shared.overrides
  const saveOverrides = shared.saveOverrides
  const config = useMemo<AgentPanelConfig>(() => ({
      ...IMAGE_AGENT,
      intro: { ...IMAGE_AGENT.intro, text: introText },
      onShowImage: (imageId, sessionId) => openImageViewer({ sessionId, imageId }, policies, host),
      onOpenLink: (route) => { void host.capabilities.get(modelLibraryNavigation)?.openRoute(route) },
      ComposerBanner: LearnBanner,
      commands: [
        ...(sessionId ? standardAgentCommands({
          profileId: IMAGE_AGENT.profileId, subjectId: sessionId, overrides: sharedOverrides, saveOverrides,
          configDialog: { description: 'The picture setup of this session: model, LoRAs, size and passes', Dialog: SessionConfigDialog, Status: SessionConfigStatus },
        }) : []),
        ...IMAGE_AGENT.commands!,
        ...(sessionId ? [
          createMemoryCommand(sessionId, queryClient), createRulesCommand(sessionId, queryClient), createRuleCommand(sessionId, queryClient),
          { name: 'scout', description: 'Watch the model scout: its searches, the pages it reads and its downloads, live', aliases: ['models'], run: () => openScoutWindow(sessionId, policies, host) },
        ] : []),
      ],
  }), [introText, policies, host, sessionId, queryClient, sharedOverrides, saveOverrides])
  const inSession = Boolean(workspace.sessionId)
  // The sessions agent talks about the workspace itself: one conversation per workspace.
  const workspaceId = usePluginHostSelector((state) => state.workspace?.storeId ?? null)
  const sessionsConfig = useMemo<AgentPanelConfig>(() => ({
    ...SESSIONS_AGENT,
    commands: workspaceId ? standardAgentCommands({ profileId: SESSIONS_AGENT.profileId, subjectId: workspaceId }) : [],
  }), [workspaceId])
  const title = inSession ? 'Image agent' : 'Sessions agent'
  return <aside aria-label={title} className="flex h-full min-h-0 flex-col border-l border-border bg-card">
    <div className="flex h-10 shrink-0 items-center gap-2 border-b border-border px-3">
      {inSession ? <Sparkles className="size-3.5 text-primary" /> : <FolderOpen className="size-3.5 text-primary" />}
      <span className="flex-1 text-small font-medium">{title}{inSession && workspace.agentRunning ? <span className="ml-1.5 inline-block size-1.5 animate-pulse rounded-full bg-primary align-middle" /> : null}</span>
      <Button variant="ghost" size="icon-sm" aria-label={`Close the ${title.toLowerCase()}`} onClick={() => host.docks.toggle('right')}><X className="size-3.5" /></Button>
    </div>
    <div className="min-h-0 flex-1">
      {!inSession
        ? workspaceId ? <AgentPanel key={workspaceId} config={sessionsConfig} subjectId={workspaceId} /> : null
        : workspace.session
          ? <AgentPanel config={config} subjectId={workspace.session.id} draft={workspace.draft} />
          : <LoadingLine what="the session" className="p-5" />}
    </div>
  </aside>
}
