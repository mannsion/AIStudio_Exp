import { useQuery } from '@tanstack/react-query'
import { Boxes, Camera, Eye, FilePen, Layers, ListChecks, Maximize2, Move, PersonStanding, Redo2, ScanSearch, ScreenShare, Shirt, SlidersHorizontal, Sparkles, Star, Sun, Trash2, Undo2, Unlink, WandSparkles, X } from 'lucide-react'
import { useCallback, useMemo } from 'react'
import { AgentPanel, type AgentPanelCommand, type AgentPanelConfig, type AttachedItem } from '~/components/agent-chat/agent-panel'
import { pictureAttachment } from '~/components/agent-chat/drag-payload'
import type { ToolSummary } from '~/components/agent-chat/turn-log'
import { standardAgentCommands } from '~/components/agent-config'
import { ImageInferenceDialog, type ImageConfigSource } from '~/components/image-inference'
import { PicturePicker, type PicturePlace } from '~/components/pictures/picture-picker'
import { Button } from '~/components/ui/button'
import { plural } from '~/lib/format'
import type { DraggedPicture } from '~/lib/pictures/types'
import { ImageLibraryAttachments as AttachedImages } from '~/lib/plugins/capabilities/image-library-ui'
import { withTabSession } from '~/lib/session/tab-session'
import { usePluginHost, usePluginHostSelector } from '~/lib/plugins/host/context'
import { detailSessionQuery, setDetailSetup } from '~/plugins/image-edit/client/detail-api'
import { imagePlace } from '~/plugins/image-edit/contracts/paths'
import { detailVersionDrag } from '~/plugins/image-edit/contracts/picture'
import { detailVersionUrl } from '~/plugins/image-edit/contracts/detail'
import type { DetailSession } from '~/plugins/image-edit/contracts/detail'
import { EDIT_ENGINE, EDIT_SETUP_HIDDEN, editSetupLevels, editSetupOf } from '~/plugins/image-edit/domain/edit-setup'
import { useEngines } from '~/lib/catalog/context'
import type { SetupLevel, SetupLevelRef } from '~/lib/picture-setup'
import { useWorkspacePictureLevels } from '~/lib/picture-setup/use-workspace'

const str = (value: unknown) => typeof value === 'string' ? value : typeof value === 'number' ? String(value) : ''
const quoted = (value: unknown, max = 70) => { const text = str(value).replace(/\s+/g, ' ').trim(); return `“${text.length > max ? `${text.slice(0, max - 1)}…` : text}”` }
const count = (value: unknown) => Array.isArray(value) ? value.length : 0
/** How many versions a queueing call made: what it reports, else what it asked for. */
const queued = (input: Record<string, unknown>, output: Record<string, unknown> | null) =>
  typeof output?.queued === 'number' ? output.queued : typeof input.count === 'number' ? input.count : 1
const tag = (value: unknown) => `{{${str(value).replace(/^\{\{|\}\}$/g, '')}}}`
const making = (running: boolean | undefined) => running ? 'Queueing' : 'Queued'

/** The Detail agent's tool calls in plain words, one line each in the chat's timeline. */
const DETAIL_TOOL_SUMMARIES: Record<string, ToolSummary> = {
  session: () => 'Read the session',
  look: ({ input }) => `Looked at ${input.picture ? (/^[0-9a-f-]{36}$/i.test(str(input.picture)) ? 'a version' : tag(input.picture)) : 'the main picture'}`,
  add_reference: ({ input }) => `Added the reference ${tag(input.name)}`,
  rename_reference: ({ input }) => `Renamed ${tag(input.reference)} to ${tag(input.name)}`,
  note_reference: ({ input }) => `Noted ${tag(input.reference)}: ${quoted(input.note, 50)}`,
  remove_reference: ({ input }) => `Removed the reference ${tag(input.reference)}`,
  edit: ({ input, output, running }) => `${making(running)} ${plural(queued(input, output), 'edit')}${typeof input.instruction === 'string' ? `: ${quoted(input.instruction)}` : ''}`,
  turn_camera: ({ input, running }) => `${making(running)} a camera turn: ${str(input.view)}${input.elevation ? `, ${str(input.elevation)}` : ''}`,
  pose: ({ input, running }) => `${making(running)} a pose from ${tag(input.reference)}`,
  restage: ({ input, running }) => `${making(running)} a restage on ${tag(input.reference)} (${str(input.guide)})`,
  dress: ({ input, running }) => `${making(running)} an outfit from ${tag(input.reference)}: ${quoted(input.what, 40)}`,
  relight: ({ input, running }) => `${making(running)} a relight: ${quoted(input.light, 50)}`,
  extend: ({ input, running }) => `${making(running)} an extension to ${str(input.size || input.aspect)}`,
  next_scene: ({ input, running }) => `${making(running)} the next scene: ${quoted(input.words, 50)}`,
  enhance: ({ input, running }) => `${making(running)} an enhancement to ${str(input.size)}`,
  resize: ({ input, running }) => `${making(running)} a resize to ${str(input.size)}`,
  make_main: () => 'Made a version the main picture',
  undo: () => 'Undid the last change of the main picture',
  discard: ({ input }) => `Threw out ${plural(count(input.versions), 'version')}`,
  queue: ({ input, output, running }) => input.stop === true ? 'Stopped the session’s queue' : running && input.wait ? 'Waiting for the queue…' : `Checked the queue${typeof output?.waiting === 'number' ? ` · ${output.waiting} waiting` : ''}`,
  models: () => 'Listed the installed models and LoRAs',
  setup: () => 'Changed the session’s model and LoRAs',
}

/**
 * /config of a Detail session: the model and LoRAs it edits with and how its agent reads their cards, under the workspace's picture
 * levels for the engine (domain/edit-setup.ts). The session owns them, not the agent profile.
 */
export function detailConfigSource(session: Pick<DetailSession, 'id' | 'name' | 'setup'>, workspace: readonly SetupLevel[], engineLabel: string, refresh: () => void): ImageConfigSource {
  const here: SetupLevelRef = { kind: 'session', id: session.id, label: session.name }
  return {
    id: `detail:${session.id}`,
    title: `Setup · ${session.name}`,
    description: `The ${engineLabel} model and LoRAs this session edits with, and how its agent reads their cards. Applies from its next edit; finished versions keep what they were made with.`,
    pinned: { engine: EDIT_ENGINE, preset: EDIT_ENGINE, title: engineLabel },
    levels: editSetupLevels(session.setup, workspace, here),
    here,
    hide: EDIT_SETUP_HIDDEN,
    saveSetup: async (next) => {
      await setDetailSetup({ data: { sessionId: session.id, setup: editSetupOf(next) } })
      refresh()
    },
  }
}

/** The session the dock belongs to: the one in the route. */
function useCurrentSessionId(): string {
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const place = imagePlace(pathname)
  return place.part === 'detail' ? place.id : ''
}

function SessionConfigDialog({ open, onOpenChange }: { profileId: string; open: boolean; onOpenChange: (open: boolean) => void }) {
  const sessionId = useCurrentSessionId()
  const view = useQuery({ ...detailSessionQuery(sessionId), enabled: Boolean(sessionId) && open })
  const session = view.data?.session
  const { refetch } = view
  const workspace = useWorkspacePictureLevels(EDIT_ENGINE)
  const engineLabel = useEngines().imageEngine(EDIT_ENGINE).label
  const source = useMemo(() => session ? detailConfigSource(session, workspace, engineLabel, () => void refetch()) : null, [session, workspace, engineLabel, refetch])
  return source ? <ImageInferenceDialog source={source} open={open} onOpenChange={onOpenChange} /> : null
}

const CONFIG_COMMAND: AgentPanelCommand = { name: 'config', description: 'Model and LoRAs of this session', Dialog: SessionConfigDialog }

/**
 * The paperclip's picker: this session's finished versions (attached as the session's own pictures), the Scratchpad (kept as its
 * own attachment: `add_reference` reads Scratchpad ids) and the imports.
 */
function SessionPicker({ open, onOpenChange, max, onPick }: { open: boolean; onOpenChange: (open: boolean) => void; max: number; onPick: (items: AttachedItem[]) => void }) {
  const sessionId = useCurrentSessionId()
  const view = useQuery({ ...detailSessionQuery(sessionId), enabled: Boolean(sessionId) && open })
  const versions = view.data?.session.versions
  const places = useMemo<PicturePlace[]>(() => [{
    key: 'session', label: 'This session',
    pictures: (versions ?? []).flatMap((version) => {
      if (version.status !== 'complete' || !version.image) return []
      const drag = detailVersionDrag({ sessionId, versionId: version.id, label: version.label, thumbnailUrl: withTabSession(detailVersionUrl(sessionId, version.id, 256)) })
      return [{ ref: drag.ref, label: version.label, src: drag.thumbnailUrl, attachment: drag.attachment }]
    }),
  }], [versions, sessionId])
  const attach = useCallback((pictures: DraggedPicture[]) => onPick(pictures.map((picture) => pictureAttachment(picture) as AttachedItem)), [onPick])
  return <PicturePicker open={open} onOpenChange={onOpenChange} max={max} places={places} loading={view.isPending && open} scratchpad="own" onPick={attach} />
}

const DETAIL_AGENT: AgentPanelConfig = {
  profileId: 'image-detail',
  activityIcons: {
    session: Layers, look: Eye, add_reference: ScanSearch, rename_reference: FilePen, note_reference: FilePen, remove_reference: Unlink, edit: WandSparkles,
    turn_camera: Camera, pose: PersonStanding, restage: ScreenShare, dress: Shirt, relight: Sun, extend: Move, next_scene: Redo2, enhance: Sparkles, resize: Maximize2,
    make_main: Star, undo: Undo2, discard: Trash2, queue: ListChecks, models: Boxes, setup: SlidersHorizontal,
  },
  toolSummaries: DETAIL_TOOL_SUMMARIES,
  attachments: {
    Picker: SessionPicker,
    Chips: AttachedImages,
  },
  intro: {
    icon: WandSparkles,
    title: 'Work one picture in detail.',
    text: 'Name the pictures on the shelf and tell the agent where they go: it puts references onto the main picture, turns the camera, changes the pose or outfit, relights, extends and enhances. Every result is a new version and nothing is overwritten.',
    suggestions: ['Put {{hat}} on the man', 'Park {{car}} in front of the house', 'Turn the camera to the back-left view', 'Make this person take the pose of {{pose}}'],
  },
  placeholder: 'e.g. "Put {{hat}} on the man on the left"',
  hint: 'Enter sends · Shift+Enter new line · /config sets the model and LoRAs · attach Make pictures to use them as references',
}

/** Right dock of Image › Edit › Detail: the Detail agent of the open session; without one it says how to start. */
export function DetailAgentDock() {
  const host = usePluginHost()
  const sessionId = useCurrentSessionId()
  const view = useQuery({ ...detailSessionQuery(sessionId), enabled: Boolean(sessionId) })
  const name = view.data?.session.name
  const config = useMemo<AgentPanelConfig>(() => ({
    ...DETAIL_AGENT,
    intro: { ...DETAIL_AGENT.intro, text: name ? `Session “${name}”. ${DETAIL_AGENT.intro.text}` : DETAIL_AGENT.intro.text },
    commands: [CONFIG_COMMAND, ...standardAgentCommands({ profileId: DETAIL_AGENT.profileId, subjectId: sessionId })],
  }), [name, sessionId])
  return <aside aria-label="Detail agent" className="flex h-full min-h-0 flex-col border-l border-border bg-card">
    <div className="flex h-10 shrink-0 items-center gap-2 border-b border-border px-3">
      <WandSparkles className="size-3.5 text-primary" />
      <span className="flex-1 text-small font-medium">Detail agent</span>
      <Button variant="ghost" size="icon-sm" aria-label="Close the detail agent" onClick={() => host.docks.toggle('right')}><X className="size-3.5" /></Button>
    </div>
    <div className="min-h-0 flex-1">
      {sessionId
        ? <AgentPanel key={sessionId} config={config} subjectId={sessionId} />
        : <div className="p-5 text-ui text-muted-foreground">Open a session to work with the Detail agent. It puts references onto the main picture, moves the camera, changes pose and outfit, relights, extends and enhances it.</div>}
    </div>
  </aside>
}
