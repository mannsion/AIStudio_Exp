import { useQuery } from '@tanstack/react-query'
import { ArrowUpFromLine, Boxes, Eraser, Eye, FilePen, History, ImagePlus, Images, ListChecks, Maximize2, Scissors, SlidersHorizontal, Sparkles, Star, Tag, Trash2, WandSparkles, X } from 'lucide-react'
import { useCallback, useMemo } from 'react'
import { AgentPanel, type AgentPanelConfig, type AttachedItem } from '~/components/agent-chat/agent-panel'
import type { ToolSummary } from '~/components/agent-chat/turn-log'
import { pictureAttachment } from '~/components/agent-chat/drag-payload'
import { standardAgentCommands } from '~/components/agent-config'
import { PicturePicker, type PicturePlace } from '~/components/pictures/picture-picker'
import { Button } from '~/components/ui/button'
import { plural } from '~/lib/format'
import type { AgentAttachment } from '~/lib/agents/types'
import type { DraggedPicture } from '~/lib/pictures/types'
import { usePluginHost } from '~/lib/plugins/host/context'
import { agentAttachmentKey } from '~/plugins/registry/attachments'
import { editBoardQuery, editBoardsQuery, editImageUrl } from '~/plugins/image-edit/client/api'
import { useCurrentBoardId } from '~/plugins/image-edit/client/state/board-state'
import { editImageAttachmentContract, parseEditImageAttachment } from '~/plugins/image-edit/contracts/attachments'
import { editVersionDrag } from '~/plugins/image-edit/contracts/picture'

const str = (value: unknown) => typeof value === 'string' ? value : typeof value === 'number' ? String(value) : ''
const quoted = (value: unknown, max = 70) => { const text = str(value).replace(/\s+/g, ' ').trim(); return `“${text.length > max ? `${text.slice(0, max - 1)}…` : text}”` }
const count = (value: unknown) => Array.isArray(value) ? value.length : 0
/** How many versions a queueing call made: what it reports, else stacks × instructions × variations. */
const queued = (input: Record<string, unknown>, output: Record<string, unknown> | null) =>
  count(output?.queued) || Math.max(1, count(input.stacks)) * Math.max(1, count(input.instructions)) * (typeof input.count === 'number' ? input.count : 1)
const onStacks = (input: Record<string, unknown>) => count(input.stacks) > 1 ? ` on ${count(input.stacks)} pictures` : ''

/** The edit agent's tool calls in plain words, one line each in the chat's timeline. */
const EDIT_TOOL_SUMMARIES: Record<string, ToolSummary> = {
  images: ({ input, output }) => `Looked through the pictures${input.query ? ` for ${quoted(input.query, 40)}` : ''}${typeof output?.total === 'number' ? ` · ${output.total} found` : ''}`,
  history: () => 'Read a picture’s history',
  look: () => 'Looked at a picture',
  edit: ({ input, output, running }) => `${running ? 'Queueing' : 'Queued'} ${plural(queued(input, output), 'edit')}${onStacks(input)}${typeof input.instruction === 'string' ? `: ${quoted(input.instruction)}` : ''}`,
  fill: ({ input, output, running }) => `${running ? 'Queueing' : 'Queued'} ${plural(queued(input, output), 'fill')} to ${str(input.size)}${onStacks(input)}`,
  resize: ({ input, output, running }) => `${running ? 'Queueing' : 'Queued'} ${plural(queued(input, output), 'resize')} to ${str(input.size)}${onStacks(input)}`,
  enhance: ({ input, output, running }) => `${running ? 'Queueing' : 'Queued'} ${plural(queued(input, output), 'enhancement')} to ${str(input.size)}${onStacks(input)}`,
  pick: () => 'Picked a version as the picture',
  make_original: ({ input }) => input.replace === true ? 'Made a version the original and deleted the old one' : 'Made a version the original',
  discard: ({ input }) => `Threw out ${plural(count(input.versions), 'version')}`,
  prune: ({ input, output }) => `Kept only the ${input.keep === 'pick' ? 'originals and picks' : 'originals'}${typeof output?.removed === 'number' ? ` · ${plural(output.removed, 'version')} thrown out` : ''}`,
  split: () => 'Split a version out into its own picture',
  delete_images: ({ input }) => `Deleted ${plural(count(input.stacks), 'picture')}`,
  rename: ({ input }) => `Renamed a picture to ${quoted(input.name, 40)}`,
  queue: ({ input, output, running }) => input.stop === true ? 'Stopped the board’s queue' : running && input.wait ? 'Waiting for the queue…' : `Checked the queue${typeof output?.queued === 'number' ? ` · ${output.queued} waiting` : ''}`,
  models: () => 'Listed the installed models and LoRAs',
  setup: () => 'Changed the board’s model and LoRAs',
}

const EDIT_AGENT: AgentPanelConfig = {
  profileId: 'image-edit',
  activityIcons: {
    images: Images, history: History, look: Eye, edit: WandSparkles, fill: Maximize2, resize: Maximize2, enhance: Sparkles, pick: Star, make_original: ArrowUpFromLine,
    discard: Trash2, prune: Eraser, split: Scissors, delete_images: Trash2, rename: FilePen, queue: ListChecks, models: Boxes, setup: SlidersHorizontal,
  },
  toolSummaries: EDIT_TOOL_SUMMARIES,
  intro: {
    icon: WandSparkles,
    title: 'Edit, fill, resize and enhance your pictures.',
    text: 'Tell the agent what to do with one picture or many. Every result is a new version and nothing is overwritten. Work runs in a queue, so it keeps going when you leave.',
    suggestions: ['Enhance the dropped images to 2048x2048 and make them the original', 'Make 16 shots of this with the camera rotating around her', 'Fill this out to 16:9 with a forest', 'Remove the background from the picked version'],
  },
  placeholder: 'e.g. "Enhance every dropped image to 2048x2048"',
  hint: 'Enter sends · Shift+Enter new line · drag a version here to refer to it',
}

/** A picture attached to a request: its thumbnail with an eye when the model sees it, else a compact tag. */
function AttachedEditImages({ items, onRemove, imagesSeen = false }: { items: (AgentAttachment & { label?: string })[]; onRemove?: (key: string) => void; imagesSeen?: boolean }) {
  return <ul className="flex flex-wrap gap-1.5" aria-label="Attached pictures">
    {items.map((item) => {
      const key = agentAttachmentKey(item)
      let reference
      try { reference = parseEditImageAttachment(editImageAttachmentContract.payload(item)) } catch {
        return <li key={key} className="rounded border border-border px-2 py-1 text-small text-muted-foreground">{item.label ?? 'Attachment unavailable'}{onRemove ? <button className="ml-2 underline" onClick={() => onRemove(key)}>Remove</button> : null}</li>
      }
      const remove = onRemove ? <button type="button" aria-label={`Remove ${item.label ?? 'picture'}`} onClick={() => onRemove(key)} className="absolute -top-1.5 -right-1.5 grid size-4 place-items-center rounded-full border border-border bg-popover text-muted-foreground hover:text-foreground"><X className="size-2.5" /></button> : null
      if (!imagesSeen) {
        return <li key={key} className="relative">
          <span title="This model can't see pictures; the agent gets the version's details" className="flex items-center gap-1.5 rounded border border-border bg-muted px-2 py-1 text-small">
            <Tag className="size-3 shrink-0 text-muted-foreground" /><span className="max-w-24 truncate">{item.label ?? 'Attached picture'}</span>
          </span>
          {remove}
        </li>
      }
      return <li key={key} className="relative">
        <span title="The agent sees this picture and its details" className="block size-14 overflow-hidden rounded border border-border bg-muted">
          <img src={editImageUrl(reference.boardId, reference.stackId, reference.versionId, 128)} alt="" loading="lazy" className="size-full object-contain" />
        </span>
        <Eye className="pointer-events-none absolute bottom-0.5 left-0.5 size-3 text-white drop-shadow" />
        {remove}
      </li>
    })}
  </ul>
}

/** The paperclip's picker: the open board's pictures (each one's face, attached as the board picture the agent's tools know), the Scratchpad and the imports. */
function BoardImagePicker({ open, onOpenChange, max, onPick }: { open: boolean; onOpenChange: (open: boolean) => void; max: number; onPick: (items: AttachedItem[]) => void }) {
  const boardId = useCurrentBoardId()
  const board = useQuery({ ...editBoardQuery(boardId), enabled: open && Boolean(boardId) })
  const places = useMemo<PicturePlace[]>(() => [{
    key: 'board', label: 'This board',
    pictures: (board.data?.stacks ?? []).flatMap((stack) => {
      if (!stack.face) return []
      const drag = editVersionDrag({ boardId, stackId: stack.id, versionId: stack.face.versionId, label: stack.name, thumbnailUrl: editImageUrl(boardId, stack.id, stack.face.versionId, 256) })
      return [{ ref: drag.ref, label: stack.name, src: drag.thumbnailUrl, attachment: drag.attachment }]
    }),
  }], [board.data, boardId])
  const attach = useCallback((pictures: DraggedPicture[]) => onPick(pictures.map((picture) => pictureAttachment(picture) as AttachedItem)), [onPick])
  return <PicturePicker open={open} onOpenChange={onOpenChange} max={max} places={places} loading={board.isPending && open} scratchpad="picture" onPick={attach} />
}

const CONFIG: AgentPanelConfig = {
  ...EDIT_AGENT,
  attachments: { Picker: BoardImagePicker, Chips: AttachedEditImages },
}

/** Right dock of Image Edit: the edit agent of the open board; without one it says how to start. */
export function EditAgentDock() {
  const host = usePluginHost()
  const boardId = useCurrentBoardId()
  const boards = useQuery(editBoardsQuery)
  const name = boards.data?.find((board) => board.id === boardId)?.name
  const config = useMemo<AgentPanelConfig>(() => ({
    ...CONFIG,
    intro: { ...CONFIG.intro, text: name ? `Board “${name}”. ${CONFIG.intro.text}` : CONFIG.intro.text },
    commands: standardAgentCommands({ profileId: CONFIG.profileId, subjectId: boardId }),
  }), [name, boardId])
  return <aside aria-label="Edit agent" className="flex h-full min-h-0 flex-col border-l border-border bg-card">
    <div className="flex h-10 shrink-0 items-center gap-2 border-b border-border px-3">
      <ImagePlus className="size-3.5 text-primary" />
      <span className="flex-1 text-small font-medium">Edit agent</span>
      <Button variant="ghost" size="icon-sm" aria-label="Close the edit agent" onClick={() => host.docks.toggle('right')}><X className="size-3.5" /></Button>
    </div>
    <div className="min-h-0 flex-1">
      {boardId
        ? <AgentPanel key={boardId} config={config} subjectId={boardId} />
        : <div className="p-5 text-ui text-muted-foreground">Open a board to work with the edit agent. It edits, fills, resizes and enhances its pictures, one or many at a time.</div>}
    </div>
  </aside>
}
